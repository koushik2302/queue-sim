# Your Support Queue Is Fine — Until It Isn't

**A discrete-event simulation of enterprise L1/L2 ticket queues, built to find the utilisation threshold where SLA compliance collapses.**

---

## The headline

Priority queuing protects your critical tickets by quietly destroying your low-severity ones. At 85% utilisation, S1 tickets wait 2 minutes on average while S4 tickets wait 38 minutes. At 95%, S1 still waits 2 minutes. S4 waits 75 minutes, with a p95 of 6.3 hours — and nobody notices because the SLA dashboard is green.

That's the finding. Not that priority queuing is bad — it does exactly what it's designed to do — but that it hides the cost. A support manager watching overall SLA attainment sees 99% and thinks the system is healthy. The system is healthy *for S1*. For S4, it's been degrading for months, and the 8-hour SLA window is wide enough that the degradation never trips an alert.

---

## What this project is

A parameterised simulation of a multi-tier support ticket queue, built in Python with SimPy. It models Poisson arrivals (with business-hours and day-of-week variation), lognormal service times (the heavy right tail that real support exhibits), four severity tiers with independent SLA targets, and four queueing policies.

Every parameter is synthetic. I previously worked as a storage engineer handling L1/L2 enterprise queues, and that experience informs the model's structure and plausible ranges — but no proprietary data appears anywhere. That's deliberate: this is a parameterised model, not a data dump. Conclusions are stress-tested across a ±30% sensitivity range, so what matters is which findings survive the range, not whether any single number is real.

---

## Why validation comes first

The interesting results — staffing cliffs, policy trade-offs, escalation feedback loops — are all cases where no closed-form answer exists. That's why simulation is the right tool, and exactly why the results are unfalsifiable if the engine is wrong.

So before adding any realism, I tested the engine on the one configuration where an exact answer *does* exist: M/M/c queues, solved by the Erlang-C formula. Six scenarios, four metrics each, 25 independent replications per scenario. Result: 23 of 24 checks fell inside the 95% confidence interval (1.2 expected to miss by chance). The engine reproduces Erlang-C.

One thing I caught during validation: the simulation was originally hard-stopped at the end of the run window, discarding tickets still in the queue. Those are precisely the longest-waiting tickets, so every metric was biased low. The fix — letting the queue drain after arrivals stop — is a standard DES technique, but the error is easy to make and hard to notice because the results *look reasonable*, just slightly optimistic.

A second pattern — all errors pointing negative even after the fix — turned out to be noise. Re-running with different seeds moved the same metric from −2.56% to +1.53%. The CI half-width was itself ~2%, so the experiment couldn't resolve errors that small. I was reading noise as signal, with a threshold too brittle to tell the difference. Both findings go in the write-up because they're more revealing than a clean result would be.

---

## Experiment 1: The utilisation cliff

I swept utilisation from 0.50 to 0.95 with 8 engineers, priority queuing, and non-stationary arrivals. The question: at what ρ does SLA compliance collapse?

The answer depends on which tier you're watching. S1 through S3 never formally breach their SLA targets across the entire range — priority queuing shields them effectively. S4 tells the real story: mean wait grows from 0.04h at ρ=0.50 to 1.26h at ρ=0.95, and p95 reaches 6.3 hours. The growth is nonlinear and accelerates sharply above ρ=0.80.

The SLA percentage stays above 97% even at ρ=0.95 — because the 8-hour target window is generous. This is the dangerous version of the cliff: the system is degrading rapidly, but the metric designed to catch it doesn't fire until it's too late. A manager watching SLA% sees green. A manager watching p95 wait for S4 sees a system approaching failure.

**Staffing implication:** if your dashboard only shows SLA attainment percentage, you will not see the cliff coming. Track p95 wait by tier, not just pass/fail rates.

---

## Experiment 2: Policy comparison

Four policies tested at moderate (ρ≈0.75) and high (ρ≈0.90) utilisation:

**FIFO** treats every ticket equally. At ρ=0.90, S1 SLA collapses to 67.6% (target: 95%). S4 gets its best result: mean wait 0.36h. FIFO is fair but operationally unacceptable — the tickets that matter most get no protection.

**Strict Priority** rescues S1 (99.4%) by pushing all queueing delay onto S4 (mean wait 0.84h, p95 = 4.6h). The overall SLA looks healthy. The cost is invisible unless you check per-tier.

**Earliest Deadline First (EDF)** matches S1 performance (99.2%) while slightly improving S4 outcomes (p95 = 4.5h, SLA 99.9% vs 99.4%). EDF naturally accounts for the different SLA windows — a 15-minute-old S1 ticket with a 15-minute target is more urgent than a 15-minute-old S4 ticket with an 8-hour target.

**Anti-starvation hybrid** (priority with boost after 50% of SLA window consumed) performed identically to strict priority at these parameters. The boost threshold needs tuning — 50% is too conservative when S4's 8-hour window means the boost doesn't fire until 4 hours of waiting.

**Finding:** EDF is the quiet winner. It achieves the same S1 protection as strict priority while being fairer to S4, and it requires no tuning — the SLA targets themselves are the policy.

---

## Experiment 3: Escalation feedback loop

When a ticket breaches SLA, it escalates — conference calls, management attention, root-cause reports. That consumes engineer time, stealing capacity from the queue, making the next breach more likely. At what point does this become a death spiral?

I modelled escalation as a task spawned by each breached ticket, consuming 0.25h or 0.50h of engineer time at the highest priority. At ρ=0.95 with 0.50h escalation cost, overall SLA drops an additional 1.3 percentage points versus the no-escalation baseline (97.5% vs 98.9%). The feedback loop is measurable but does not produce a dramatic collapse at the utilisation levels tested.

This is partly because the breach rate itself stays low (1–2.5%) — the generous SLA windows absorb most of the queueing delay before it triggers escalation. Tighter SLA targets or higher escalation costs would amplify the effect. The death spiral requires a breach rate high enough that the stolen capacity generates more breaches than it resolves — a threshold this parameter set doesn't reach, but one that could be crossed with a 15-minute S1 window and a 1-hour escalation cost.

---

## Experiment 4: Sensitivity analysis

Each key parameter varied ±30% from a baseline of ρ≈0.85. The question: which conclusions survive realistic uncertainty in the inputs?

**What matters:** arrival rate and engineer count dominate everything else. A 30% increase in arrivals (ρ → 1.1) drops overall SLA from 99.8% to 95.6%. Losing 2 engineers (8 → 6) drops it to 94.2%. These are the levers a manager controls.

**What doesn't matter much:** S1 service time (±30% → 0.2pp swing), S1 arrival share (0.1pp), SLA window width (0.1pp). The lognormal tail parameter σ has a modest effect (0.4pp) — heavier tails degrade performance but not catastrophically at this utilisation.

**Robust conclusion:** the finding that priority queuing transfers pain to S4 while keeping S1 protected survives the full ±30% range. It's structural, not parameter-dependent.

---

## Limitations

Parameters are synthetic. Exponential service times were used only for the Erlang-C validation; all experiments use lognormal. Engineers are modelled as identical — real teams have skill tiers. No shift patterns. The escalation model is simplified (fixed cost, immediate spawn). Non-stationary arrivals use a stylised profile, not measured data.

These are known simplifications, not hidden ones. The model is parameterised so that anyone with real data can plug in their own numbers and re-run.

---

## Stack

Python, SimPy, NumPy, pandas, SciPy, matplotlib. No ML, no dashboard, no web app.

**Code:** [github.com/koushikc/queue-sim](https://github.com/koushikc/queue-sim)
