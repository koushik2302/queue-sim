"""
Week 3 — Experiment 1: The Utilisation Cliff

Sweep rho from 0.50 to 0.95 and plot per-tier SLA attainment.
The question: at what utilisation does SLA compliance collapse, and how sharply?

This is the staffing decision chart. A support manager who sees "rho=0.82 is fine,
rho=0.88 is catastrophe" can translate that directly into headcount.

Methodology:
  - We hold c=8 fixed and vary lam_base to move rho.
  - Priority queuing ON, non-stationary arrivals ON (realistic config).
  - 15 replications per point (balances runtime vs CI width).
  - Per-tier SLA targets are the gate: which tiers fail first?
"""

import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_week2 import Week2Config, run_replications_week2, summarise_week2

N_REPS = 15
SIM_HOURS = 3_000.0
WARMUP_HOURS = 400.0
C = 8  # fixed engineer count

# rho_approx = lam_base * weighted_mean_service / c
# weighted_mean_service ~ 0.4725 (from default tiers)
# So lam_base ~ rho * c / 0.4725
WEIGHTED_SVC = 0.05*0.75 + 0.15*0.50 + 0.40*0.50 + 0.40*0.40  # = 0.4725

RHO_POINTS = np.arange(0.50, 0.96, 0.03)


def main():
    rows = []
    t0 = time.time()

    for rho_target in RHO_POINTS:
        lam = rho_target * C / WEIGHTED_SVC

        cfg = Week2Config(
            lam_base=lam, c=C,
            sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
            use_priority=True, nonstationary=True,
        )
        rho_actual = cfg.rho_approx
        print(f"  rho_target={rho_target:.2f}  lam={lam:.2f}  rho_approx={rho_actual:.3f} ...",
              end="", flush=True)

        results = run_replications_week2(cfg, n_reps=N_REPS)
        summary = summarise_week2(results)

        for key in ["overall", "S1", "S2", "S3", "S4"]:
            s = summary[key]
            ci_lo, ci_hi = s["sla_ci"]
            rows.append({
                "rho": round(rho_actual, 3),
                "tier": key,
                "sla_pct": round(s["sla_pct"] * 100, 2),
                "sla_ci_lo": round(ci_lo * 100, 2),
                "sla_ci_hi": round(ci_hi * 100, 2),
                "mean_wait_hr": round(s["mean_wait"], 4),
                "p95_wait_hr": round(s["p95_wait"], 4),
                "n_tickets": s["n_tickets"],
            })
        print(f"  overall SLA={summary['overall']['sla_pct']*100:.1f}%")

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)

    # Save data
    out_csv = "../results/exp1_utilisation_cliff.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  Wrote {out_csv}  ({elapsed:.0f}s total)")

    # -- Chart --
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    tier_colors = {"S1": "#d62728", "S2": "#ff7f0e", "S3": "#2ca02c", "S4": "#1f77b4"}
    tier_targets = {"S1": 95, "S2": 90, "S3": 85, "S4": 80}

    # Left panel: per-tier SLA vs rho
    for tier in ["S1", "S2", "S3", "S4"]:
        td = df[df["tier"] == tier]
        ax1.plot(td["rho"], td["sla_pct"], "o-", color=tier_colors[tier],
                 label=f"{tier} (target {tier_targets[tier]}%)", linewidth=2, markersize=4)
        ax1.fill_between(td["rho"], td["sla_ci_lo"], td["sla_ci_hi"],
                         alpha=0.15, color=tier_colors[tier])
        ax1.axhline(tier_targets[tier], color=tier_colors[tier],
                    linestyle=":", alpha=0.4, linewidth=1)

    ax1.set_xlabel("Utilisation (rho)", fontsize=12)
    ax1.set_ylabel("SLA Attainment (%)", fontsize=12)
    ax1.set_title("The Utilisation Cliff: Per-Tier SLA vs rho", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9, loc="lower left")
    ax1.set_ylim(0, 102)
    ax1.set_xlim(0.48, 0.97)
    ax1.grid(True, alpha=0.3)

    # Right panel: mean wait by tier
    for tier in ["S1", "S2", "S3", "S4"]:
        td = df[df["tier"] == tier]
        ax2.plot(td["rho"], td["mean_wait_hr"], "o-", color=tier_colors[tier],
                 label=tier, linewidth=2, markersize=4)

    ax2.set_xlabel("Utilisation (rho)", fontsize=12)
    ax2.set_ylabel("Mean Queue Wait (hours)", fontsize=12)
    ax2.set_title("Mean Wait Explodes Near the Cliff", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.48, 0.97)

    fig.tight_layout()
    chart_path = "../results/exp1_utilisation_cliff.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    print(f"  Wrote {chart_path}")

    # -- Find the cliff --
    print("\n" + "=" * 70)
    print("  UTILISATION CLIFF SUMMARY")
    print("=" * 70)
    for tier in ["S1", "S2", "S3", "S4"]:
        td = df[df["tier"] == tier].sort_values("rho")
        target = tier_targets[tier]
        above = td[td["sla_pct"] >= target]
        below = td[td["sla_pct"] < target]
        if len(above) > 0 and len(below) > 0:
            last_ok = above.iloc[-1]["rho"]
            first_fail = below.iloc[0]["rho"]
            first_fail_sla = below.iloc[0]["sla_pct"]
            print(f"  {tier}: holds target ({target}%) through rho={last_ok:.2f}, "
                  f"fails at rho={first_fail:.2f} ({first_fail_sla:.1f}%)")
        elif len(below) == 0:
            print(f"  {tier}: holds target ({target}%) across entire range")
        else:
            print(f"  {tier}: NEVER meets target ({target}%) in tested range")

    return 0


if __name__ == "__main__":
    sys.exit(main())
