# Support Queue Simulation

**▶ [Run the interactive simulator](https://koushik2302.github.io/queue-sim/)** — move the sliders, watch the queue fill, and re-run every experiment (including the Erlang-C validation suite) yourself.


**Staffing, SLA Policy, and the Utilisation Cliff**

A discrete-event simulation of an enterprise L1/L2 support ticket queue. Answers three questions a support manager actually has to decide:

1. At what utilisation does SLA compliance collapse — and how sharply?
2. Does strict severity-priority beat FIFO, and what does it quietly cost?
3. How many engineers do I need to hold a 95% SLA target?

## On data

Every parameter is synthetic. I previously worked as a storage engineer handling L1/L2 enterprise queues, and that experience informs the model's structure — but no proprietary data appears anywhere. This is a parameterised model: conclusions are stress-tested across ±30% sensitivity ranges, so what matters is which findings survive the range.

## Key findings

- **Priority queuing hides degradation.** At ρ=0.95, S1 waits 2 minutes while S4 waits 75 minutes (p95 = 6.3h). The overall SLA dashboard reads 99%. The system is failing for 40% of tickets and nobody sees it.
- **EDF beats strict priority.** Earliest-deadline-first matches S1 protection while improving S4 fairness. It requires no tuning — the SLA targets themselves *are* the policy.
- **Arrival rate and headcount dominate everything.** ±30% sensitivity analysis: a 30% arrival spike drops SLA from 99.8% to 95.6%. Service time variation, arrival mix, and tail heaviness matter far less.
- **Escalation feedback is measurable but not catastrophic** at breach rates below ~2.5%. Tighter SLA windows would amplify it.

## Structure

```
src/
  analytic.py         Erlang-C closed form (ground truth)
  sim.py              SimPy DES engine (M/M/c, FIFO) — Week 1
  validate.py         Sim vs Erlang-C gate (23/24 inside 95% CI)
  sim_week2.py        Realistic engine: severity tiers, lognormal, non-stationary
  run_week2.py        Week 2 scenario runner
  exp1_cliff.py       Experiment 1: utilisation cliff sweep
  exp2_policy.py      Experiment 2: FIFO vs Priority vs EDF vs Hybrid
  exp3_escalation.py  Experiment 3: escalation feedback loop
  exp4_sensitivity.py Experiment 4: ±30% parameter sensitivity
results/
  validation.csv
  exp1_utilisation_cliff.csv + .png
  exp2_policy_comparison.csv + .png
  exp3_escalation_loop.csv + .png
  exp4_sensitivity.csv + .png
```

## Run it

```bash
pip install simpy numpy pandas scipy matplotlib
cd src

# Validate engine against Erlang-C (exit 0 = pass)
python3 validate.py

# Week 2 scenarios
python3 run_week2.py

# Experiments
python3 exp1_cliff.py
python3 exp2_policy.py
python3 exp3_escalation.py
python3 exp4_sensitivity.py
```

## Model

- **Arrivals:** Poisson with non-stationary thinning (business-hours peak, Monday 1.3×, weekend 0.3×)
- **Service:** Lognormal (σ = 0.6–1.0; heavy right tail — a few tickets eat a whole day)
- **Tiers:** S1 (5%, 15min SLA), S2 (15%, 1h), S3 (40%, 4h), S4 (40%, 8h)
- **Policies:** FIFO, strict priority, earliest-deadline-first, anti-starvation hybrid
- **Escalation:** breached tickets spawn extra work at highest priority
- **Warm-up:** discard early arrivals; drain queue at end (no right-truncation bias)
- **Replications:** 12–25 independent runs per scenario; CI across runs

## Validation

Engine tested against Erlang-C: 23/24 checks inside 95% CI (1.2 expected to miss by chance). Mean CI half-width ±2.07%. Worst point error 3.16% — within noise, not bias.

## Limitations

- All parameters synthetic (no proprietary data)
- Engineers modelled as identical and interchangeable
- No shift patterns
- Simplified escalation model (fixed cost)
- Lognormal service times (real distributions may differ)

## Stack

Python · SimPy · NumPy · pandas · SciPy · matplotlib
