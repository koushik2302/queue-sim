"""
Week 4 — Experiment 3: Escalation Feedback Loop

When a ticket breaches SLA, it doesn't just disappear — it escalates.
The escalation consumes EXTRA engineer capacity (calls, management attention,
root-cause meetings). That stolen capacity makes the next breach more likely,
which triggers more escalations. At some utilisation, this becomes a
self-reinforcing death spiral.

Model:
  - If a ticket's queue wait exceeds its SLA target, it is "breached".
  - A breached ticket, upon completion, spawns an escalation task that
    consumes escalation_cost_hrs of engineer time.
  - The escalation task uses the same resource pool (engineers).

The experiment: sweep rho with and without the escalation feedback, and find
the instability threshold — the rho where the feedback loop tips the system
from "degraded" to "collapsed".
"""

import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_week2 import (Week2Config, SeverityTier, DEFAULT_TIERS,
                        _lognormal_mean_and_sigma, arrival_rate_multiplier,
                        Ticket2, Week2Result)
import simpy


def _ticket_process_esc(env, ticket, engineers, rng, tier, completed,
                        escalation_cost_hrs, cfg):
    """Ticket lifecycle with escalation feedback on SLA breach."""
    if isinstance(engineers, simpy.PriorityResource):
        req = engineers.request(priority=ticket.priority)
    else:
        req = engineers.request()
    with req:
        yield req
        ticket.start_service = env.now
        m, s = _lognormal_mean_and_sigma(tier.service_mu_hrs, tier.service_sigma)
        service_time = rng.lognormal(m, s)
        yield env.timeout(service_time)
        ticket.end_service = env.now

    # Escalation feedback: breached tickets spawn extra work
    if ticket.wait > ticket.sla_target_hrs and escalation_cost_hrs > 0:
        # Escalation task occupies an engineer (high priority — management wants it NOW)
        esc_req = engineers.request(priority=0) if isinstance(engineers, simpy.PriorityResource) else engineers.request()
        with esc_req:
            yield esc_req
            yield env.timeout(escalation_cost_hrs)


def _arrival_process_esc(env, engineers, rng, cfg, completed,
                         escalation_cost_hrs):
    peak_mult = 1.3
    peak_rate = cfg.lam_base * peak_mult if cfg.nonstationary else cfg.lam_base
    tier_cum = np.cumsum([t.arrival_share for t in cfg.tiers])
    tid = 0

    while env.now < cfg.sim_hours:
        gap = rng.exponential(1.0 / peak_rate)
        yield env.timeout(gap)
        if env.now >= cfg.sim_hours:
            break

        if cfg.nonstationary:
            hour_of_day = env.now % 24.0
            day_of_week = int((env.now // 24.0) % 7)
            mult = arrival_rate_multiplier(hour_of_day, day_of_week)
            accept_prob = (cfg.lam_base * mult) / peak_rate
            if rng.random() > accept_prob:
                continue

        u = rng.random()
        tier_idx = int(np.searchsorted(tier_cum, u))
        tier_idx = min(tier_idx, len(cfg.tiers) - 1)
        tier = cfg.tiers[tier_idx]

        tid += 1
        t = Ticket2(tid=tid, severity=tier.name, priority=tier.priority,
                    sla_target_hrs=tier.sla_target_hrs, arrival=env.now)
        env.process(_ticket_process_esc(env, t, engineers, rng, tier,
                                        completed, escalation_cost_hrs, cfg))
        completed.append(t)


def run_once_escalation(cfg, seed, escalation_cost_hrs):
    cfg.validate()
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    engineers = simpy.PriorityResource(env, capacity=cfg.c)
    completed = []
    env.process(_arrival_process_esc(env, engineers, rng, cfg, completed,
                                     escalation_cost_hrs))
    # Time-limit the run to prevent death-spiral hangs
    env.run(until=cfg.sim_hours * 3)

    kept = [t for t in completed
            if t.arrival >= cfg.warmup_hours and t.end_service is not None]
    if not kept:
        return None

    waits = np.array([t.wait for t in kept])
    sla_met = np.array([t.sla_met for t in kept])
    n_breached = int((~np.array([t.sla_met for t in kept])).sum())

    return {
        "n_tickets": len(kept),
        "overall_sla": float(sla_met.mean()),
        "mean_wait": float(waits.mean()),
        "p95_wait": float(np.percentile(waits, 95)),
        "n_breached": n_breached,
        "breach_rate": float(1 - sla_met.mean()),
    }


N_REPS = 12
SIM_HOURS = 2_000.0
WARMUP_HOURS = 300.0
C = 8
WEIGHTED_SVC = 0.4725
RHO_POINTS = np.arange(0.70, 0.96, 0.025)
ESCALATION_COSTS = [0.0, 0.25, 0.50]  # hours per breach


def main():
    rows = []
    t0 = time.time()

    for esc_cost in ESCALATION_COSTS:
        for rho_target in RHO_POINTS:
            lam = rho_target * C / WEIGHTED_SVC
            cfg = Week2Config(
                lam_base=lam, c=C,
                sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
                use_priority=True, nonstationary=True,
            )
            label = f"esc={esc_cost:.2f}h"
            print(f"  {label}  rho={rho_target:.3f} ...", end="", flush=True)

            rep_results = []
            for i in range(N_REPS):
                r = run_once_escalation(cfg, seed=42+i, escalation_cost_hrs=esc_cost)
                if r:
                    rep_results.append(r)

            if not rep_results:
                print("  COLLAPSED (no completions)")
                rows.append({
                    "esc_cost_hrs": esc_cost, "rho": round(rho_target, 3),
                    "sla_pct": 0, "mean_wait": float("inf"),
                    "p95_wait": float("inf"), "breach_rate": 1.0,
                })
                continue

            from scipy import stats
            sla_vals = [r["overall_sla"] for r in rep_results]
            wait_vals = [r["mean_wait"] for r in rep_results]
            p95_vals = [r["p95_wait"] for r in rep_results]
            breach_vals = [r["breach_rate"] for r in rep_results]

            m = np.mean(sla_vals)
            sem = stats.sem(sla_vals) if len(sla_vals) > 1 else 0
            half = sem * stats.t.ppf(0.975, max(len(sla_vals)-1, 1))

            rows.append({
                "esc_cost_hrs": esc_cost,
                "rho": round(rho_target, 3),
                "sla_pct": round(m * 100, 2),
                "sla_ci_lo": round((m - half) * 100, 2),
                "sla_ci_hi": round((m + half) * 100, 2),
                "mean_wait": round(np.mean(wait_vals), 4),
                "p95_wait": round(np.mean(p95_vals), 4),
                "breach_rate": round(np.mean(breach_vals) * 100, 2),
            })
            print(f"  SLA={m*100:.1f}%  breach={np.mean(breach_vals)*100:.1f}%")

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)
    out_csv = "../results/exp3_escalation_loop.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  Wrote {out_csv}  ({elapsed:.0f}s)")

    # -- Chart --
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = {0.0: "#2ca02c", 0.25: "#ff7f0e", 0.50: "#d62728"}

    for esc_cost in ESCALATION_COSTS:
        sub = df[df["esc_cost_hrs"] == esc_cost]
        label = f"No escalation" if esc_cost == 0 else f"Esc cost = {esc_cost}h"
        ax1.plot(sub["rho"], sub["sla_pct"], "o-", color=colors[esc_cost],
                 label=label, linewidth=2, markersize=5)
        if "sla_ci_lo" in sub.columns:
            ax1.fill_between(sub["rho"], sub["sla_ci_lo"], sub["sla_ci_hi"],
                             alpha=0.12, color=colors[esc_cost])

        ax2.plot(sub["rho"], sub["mean_wait"], "o-", color=colors[esc_cost],
                 label=label, linewidth=2, markersize=5)

    ax1.set_xlabel("Utilisation (rho)", fontsize=12)
    ax1.set_ylabel("Overall SLA Attainment (%)", fontsize=12)
    ax1.set_title("Escalation Feedback Loop: SLA Collapse", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=max(0, df["sla_pct"].min() - 5))

    ax2.set_xlabel("Utilisation (rho)", fontsize=12)
    ax2.set_ylabel("Mean Queue Wait (hours)", fontsize=12)
    ax2.set_title("Escalation Amplifies Wait Times", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    chart_path = "../results/exp3_escalation_loop.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    print(f"  Wrote {chart_path}")

    # -- Find the death spiral threshold --
    print("\n" + "=" * 70)
    print("  ESCALATION DEATH SPIRAL ANALYSIS")
    print("=" * 70)
    baseline = df[df["esc_cost_hrs"] == 0.0]
    for esc_cost in [0.25, 0.50]:
        esc = df[df["esc_cost_hrs"] == esc_cost]
        merged = pd.merge(baseline[["rho", "sla_pct"]], esc[["rho", "sla_pct"]],
                          on="rho", suffixes=("_base", "_esc"))
        merged["sla_drop"] = merged["sla_pct_base"] - merged["sla_pct_esc"]
        worst = merged.loc[merged["sla_drop"].idxmax()]
        print(f"\n  Escalation cost = {esc_cost}h:")
        print(f"    Worst SLA drop vs baseline: {worst['sla_drop']:.2f} pp at rho={worst['rho']:.3f}")
        print(f"    (baseline {worst['sla_pct_base']:.1f}% -> {worst['sla_pct_esc']:.1f}%)")
        # Find where SLA drops below 95%
        below_95 = esc[esc["sla_pct"] < 95]
        if len(below_95) > 0:
            print(f"    SLA drops below 95% at rho={below_95.iloc[0]['rho']:.3f}")
        else:
            print(f"    SLA stays above 95% across tested range")

    return 0


if __name__ == "__main__":
    sys.exit(main())
