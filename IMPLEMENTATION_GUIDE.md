# Implementation Guide — Support Queue Simulation

Step-by-step instructions for building this project from scratch, structured so each phase produces a working, testable artifact before moving on.

---

## Prerequisites

```bash
python3 --version   # 3.10+
pip install simpy numpy pandas scipy matplotlib
```

No other dependencies. No database, no web framework, no ML libraries.

---

## Phase 1: The Erlang-C Ground Truth

**Goal:** a pure-math module that returns exact answers for M/M/c queues. This is the thing you validate against — if you can't get this right, nothing else matters.

**File:** `src/analytic.py`

Implement these functions, all taking `(lam, mu, c)` where `lam` is arrival rate, `mu` is per-server service rate, and `c` is server count:

| Function | Formula | What it answers |
|---|---|---|
| `offered_load` | a = λ/μ | Total work arriving per unit time |
| `utilisation` | ρ = λ/(cμ) | Fraction of capacity consumed |
| `erlang_c` | C(c,a) — see below | Probability a ticket has to wait |
| `mean_wait_in_queue` | Wq = C(c,a) / (cμ − λ) | Average queue wait (excluding service) |
| `mean_time_in_system` | W = Wq + 1/μ | Average total time |
| `mean_queue_length` | Lq = λ × Wq | Average tickets waiting (Little's Law) |
| `prob_wait_exceeds(t)` | C(c,a) × e^(−(cμ−λ)t) | Fraction breaching a wait target |
| `service_level(t)` | 1 − P(Wq > t) | SLA attainment |
| `min_servers_for_sla(t, target)` | smallest c meeting target | The staffing question |

**Erlang-C formula:**

```
C(c, a) = [a^c / c! × 1/(1−ρ)] / [Σ(k=0 to c−1) a^k/k!  +  a^c/c! × 1/(1−ρ)]
```

Use `math.factorial`. Guard against ρ ≥ 1 (unstable system — raise an error).

**Test it:** run the sanity check at the bottom of `analytic.py` with λ=10, μ=2, c=6 and verify the numbers look reasonable (Wq should be a fraction of an hour, not zero and not huge).

---

## Phase 2: The SimPy Engine

**Goal:** a discrete-event simulation that models the same M/M/c system. Deliberately simple — no severities, no priorities, no realism. That comes later.

**File:** `src/sim.py`

**Core components:**

1. **`QueueConfig` dataclass** — holds λ, μ, c, sim_hours, warmup_hours. Add a `rho` property and a `validate()` method that rejects ρ ≥ 1.

2. **`Ticket` dataclass** — fields: tid, arrival, start_service, end_service. Properties: `wait` (start_service − arrival), `time_in_system` (end_service − arrival).

3. **`_ticket_process(env, ticket, engineers, rng, cfg, completed)`** — the lifecycle of one ticket:
   ```python
   with engineers.request() as req:
       yield req                              # wait for free engineer
       ticket.start_service = env.now
       service_time = rng.exponential(1.0 / cfg.mu)
       yield env.timeout(service_time)
       ticket.end_service = env.now
   completed.append(ticket)
   ```

4. **`_arrival_process(env, engineers, rng, cfg, completed)`** — Poisson arrivals:
   ```python
   while env.now < cfg.sim_hours:
       gap = rng.exponential(1.0 / cfg.lam)
       yield env.timeout(gap)
       if env.now >= cfg.sim_hours:
           break
       ticket = Ticket(tid=..., arrival=env.now)
       env.process(_ticket_process(...))
   ```

5. **`run_once(cfg, seed) -> RunResult`** — one replication:
   ```python
   rng = np.random.default_rng(seed)
   env = simpy.Environment()
   engineers = simpy.Resource(env, capacity=cfg.c)
   completed = []
   env.process(_arrival_process(...))
   env.run()          # NO 'until' — let the queue drain
   kept = [t for t in completed if t.arrival >= cfg.warmup_hours]
   # compute metrics from kept
   ```

6. **`run_replications(cfg, n_reps, base_seed)`** — run `n_reps` independent replications with seeds `base_seed`, `base_seed+1`, etc.

7. **`summarise(results, metric, ci=0.95)`** — mean + confidence interval across replications using `scipy.stats.sem` and `stats.t.ppf`.

**Three things to get right or the validation will fail:**

- **Warm-up:** drop tickets arriving before `warmup_hours` from statistics, but they still occupy servers.
- **Drain:** do NOT pass `until=sim_hours` to `env.run()`. The arrival process self-terminates; the sim continues until all queued tickets complete. Hard-stopping discards the longest waits (right-truncation bias).
- **Replications:** build the CI across replications, not across individual tickets within a run. Tickets within a run are autocorrelated.

---

## Phase 3: Validation

**Goal:** prove the engine reproduces Erlang-C before building anything on top of it.

**File:** `src/validate.py`

**Scenarios:** pick 4–6 covering the range ρ = 0.50 → 0.90 and c = 2 → 20. Example:

```python
SCENARIOS = [
    ("light",    6.0, 2.0,  6),   # ρ=0.50
    ("moderate", 8.0, 2.0,  6),   # ρ=0.67
    ("busy",    10.0, 2.0,  6),   # ρ=0.83
    ("heavy",   10.8, 2.0,  6),   # ρ=0.90
    ("small c",  3.0, 2.0,  2),   # ρ=0.75
    ("large c", 32.0, 2.0, 20),   # ρ=0.80
]
```

**Metrics per scenario:** Wq, P(wait), Lq, SLA(≤1h) — 4 checks × 6 scenarios = 24 total.

**Pass criterion:** confidence-interval containment. For each check, does the analytic value fall inside the simulation's 95% CI? Gate on the **count** of misses: fail only if ≥ 4 miss. At 95% confidence with 24 checks, ~1.2 will miss by chance (binomial n=24, p=0.05). Gating each check individually would fail a correct engine most of the time.

**Precision self-check:** report the mean CI half-width. If it's ~2%, you cannot certify a 2% accuracy bound — say so.

**Run parameters:** 25 replications, 6,000 simulated hours, 600h warm-up. Adjust if your CIs are too wide.

```bash
cd src && python3 validate.py
# exit 0 = PASSED
```

**Do not proceed to Phase 4 until this passes.** Everything downstream is unfalsifiable if the engine is wrong.

---

## Phase 4: Severity Tiers and Realism

**Goal:** replace the toy M/M/c with a realistic support queue.

**File:** `src/sim_week2.py`

**Changes from Phase 2:**

1. **Severity tiers.** Define a `SeverityTier` dataclass:
   ```
   S1: 5% of arrivals, 0.25h SLA, 95% target, priority 1, mean svc 0.75h
   S2: 15%, 1.0h SLA, 90% target, priority 2, mean svc 0.50h
   S3: 40%, 4.0h SLA, 85% target, priority 3, mean svc 0.50h
   S4: 40%, 8.0h SLA, 80% target, priority 4, mean svc 0.40h
   ```
   Assign severity at arrival time by sampling against cumulative shares.

2. **Lognormal service times.** Replace `rng.exponential(1/μ)` with `rng.lognormal(m, s)` where `m = ln(μ) − s²/2` (so the mean is still μ). Use σ = 0.6–1.0 for the heavy right tail.

3. **Priority queuing.** Use `simpy.PriorityResource` instead of `simpy.Resource`. Pass `priority=ticket.priority` in the request. **Gotcha:** `simpy.Resource.request()` does not accept a `priority` kwarg — you need `PriorityResource` for that. When running FIFO comparison, use plain `simpy.Resource`.

4. **Non-stationary arrivals.** Use thinning: generate candidates at the peak rate, accept each with probability `rate(t)/peak_rate`. The rate function multiplies the base rate by hour-of-day (business hours = 1.0, overnight = 0.2, linear ramps between) and day-of-week (Monday = 1.3, weekend = 0.3).

5. **Per-tier SLA reporting.** Track per-tier: n, mean wait, p95 wait, SLA attainment %. Report with confidence intervals across replications.

**Test:** run 4 scenarios (priority/FIFO × stationary/non-stationary) and verify S1 SLA improves under priority while S4 degrades.

---

## Phase 5: Experiment 1 — The Utilisation Cliff

**File:** `src/exp1_cliff.py`

**Method:** fix c, sweep ρ from 0.50 to 0.95 by varying λ. Use priority queuing + non-stationary arrivals. 15 replications per point.

**Calculate λ from ρ:** `lam = ρ × c / weighted_mean_service_time`, where the weighted mean service time comes from the tier definitions (Σ share_i × svc_mean_i).

**Output:** two-panel chart. Left: per-tier SLA % vs ρ (with CI bands and target lines). Right: mean wait by tier vs ρ.

**What to look for:** the right panel will show S4 wait exploding nonlinearly above ρ ≈ 0.80 while S1 barely moves. The left panel may not show a dramatic cliff if SLA windows are generous — that is itself the finding.

---

## Phase 6: Experiment 2 — Policy Comparison

**File:** `src/exp2_policy.py`

**Policies to implement** (each is a function returning a priority value):

| Policy | Priority value |
|---|---|
| FIFO | `ticket.arrival` (earlier = higher priority) |
| Strict Priority | `(ticket.severity_priority, ticket.arrival)` |
| Earliest Deadline First | `ticket.arrival + ticket.sla_target_hrs` |
| Anti-starvation Hybrid | severity priority, but boost by 1 level per 50% of SLA window consumed |

All four use `PriorityResource` — FIFO just uses arrival time as the priority.

**Run at two ρ levels:** moderate (~0.75) and high (~0.90). Report per-tier SLA for each policy.

**What to look for:** FIFO destroys S1. Strict priority saves S1 but punishes S4. EDF should match S1 protection while being fairer to S4.

---

## Phase 7: Experiment 3 — Escalation Feedback Loop

**File:** `src/exp3_escalation.py`

**Mechanism:** when a ticket's queue wait exceeds its SLA target, it spawns an escalation task upon completion. The escalation task occupies an engineer for `escalation_cost_hrs` at the highest priority (priority 0).

**Sweep:** ρ from 0.70 to 0.95, with escalation costs of 0h (baseline), 0.25h, and 0.50h.

**Safety:** add `env.run(until=sim_hours * 3)` to prevent infinite hangs if the system truly collapses.

**What to look for:** the gap between the escalation curves and the baseline widening at high ρ. The death spiral requires breach rates high enough that stolen capacity generates more breaches than it resolves.

---

## Phase 8: Experiment 4 — Sensitivity Analysis

**File:** `src/exp4_sensitivity.py`

**Method:** one-at-a-time variation of each parameter at factors [0.70, 0.85, 1.00, 1.15, 1.30] from a baseline of ρ ≈ 0.85.

**Parameters to vary:**
- `lam_base` (arrival rate)
- `c` (engineer count — round to integer)
- S1 service time mean
- S4 service time mean
- S1 SLA window
- Lognormal σ (all tiers)
- S1 arrival share (redistribute remainder proportionally)

**Output:** tornado chart showing Δ SLA from baseline for each parameter at −30% and +30%.

**What to look for:** arrival rate and headcount should dominate. If a finding (e.g. "priority queuing transfers pain to S4") survives the full ±30% range, it's structural.

---

## Phase 9: Write-up and Packaging

1. **Write-up** (~1,500 words). Lead with the finding, not the method. Structure: headline → what the model is → why validation comes first → one section per experiment → limitations.

2. **README.md** with: what it does, how to run it, key findings, model description, file structure, limitations.

3. **Four charts:** utilisation cliff, policy comparison, escalation loop, sensitivity tornado.

4. **Clean the repo:** no notebooks, no scratch files, no `__pycache__`. One `requirements.txt`:
   ```
   simpy
   numpy
   pandas
   scipy
   matplotlib
   ```

5. Push to GitHub. Add the project to the portfolio.

---

## Common mistakes

**Right-truncation bias.** Hard-stopping the sim at `sim_hours` discards tickets still in the queue — exactly the longest waits. Every metric comes out biased low. Fix: let arrivals stop, then `env.run()` with no `until`.

**Treating tickets as iid samples.** Waits within a single run are autocorrelated (a long queue makes the next wait long). You cannot build a CI from individual tickets. Each replication is one sample; CIs are computed across replications.

**Gating each validation check at 95%.** With 24 checks, ~1.2 will miss by chance even with a perfect engine. Gate on the count (fail if ≥ 4 miss), not on each check individually.

**Reading noise as bias.** If your CI half-width is 2%, you cannot distinguish a 1.5% error from zero. Check precision before interpreting point errors.

**Passing `priority=` to `simpy.Resource`.** Only `PriorityResource` accepts it. `Resource.request(priority=...)` throws `TypeError`.

**Lognormal parameterisation.** `numpy.random.lognormal(m, s)` takes the mean and std of the *underlying normal*, not the desired output mean. Convert: `m = ln(desired_mean) − s²/2`.

---

## File checklist

```
queue-sim/
├── README.md
├── WRITEUP.md
├── requirements.txt
├── src/
│   ├── analytic.py
│   ├── sim.py
│   ├── validate.py
│   ├── sim_week2.py
│   ├── run_week2.py
│   ├── exp1_cliff.py
│   ├── exp2_policy.py
│   ├── exp3_escalation.py
│   └── exp4_sensitivity.py
└── results/
    ├── validation.csv
    ├── exp1_utilisation_cliff.csv
    ├── exp1_utilisation_cliff.png
    ├── exp2_policy_comparison.csv
    ├── exp2_policy_comparison.png
    ├── exp3_escalation_loop.csv
    ├── exp3_escalation_loop.png
    ├── exp4_sensitivity.csv
    └── exp4_sensitivity.png
```
