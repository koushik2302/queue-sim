"""
Week 4 — Experiment 4: Sensitivity Analysis

Vary each key parameter +/-30% from baseline and measure the impact on
overall SLA and S1 SLA. The question: which conclusions from Experiments
1–3 survive realistic uncertainty in the inputs?

Parameters varied (one at a time):
  - lam_base (arrival rate)
  - c (engineer count)
  - S1 service time mean
  - S4 service time mean
  - S1 SLA target window
  - Lognormal sigma (tail heaviness)
  - S1 arrival share
"""

import sys
import time
import copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_week2 import (Week2Config, SeverityTier, DEFAULT_TIERS,
                        run_replications_week2, summarise_week2)

N_REPS = 12
SIM_HOURS = 2_500.0
WARMUP_HOURS = 300.0

# Baseline: rho~0.85, where things are interesting
C_BASE = 8
WEIGHTED_SVC = 0.4725
RHO_BASE = 0.85
LAM_BASE = RHO_BASE * C_BASE / WEIGHTED_SVC


def make_baseline():
    return Week2Config(
        lam_base=LAM_BASE, c=C_BASE,
        sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
        use_priority=True, nonstationary=True,
    )


def run_and_summarise(cfg):
    results = run_replications_week2(cfg, n_reps=N_REPS)
    summary = summarise_week2(results)
    return summary


def vary_lam(factor):
    cfg = make_baseline()
    cfg.lam_base *= factor
    return cfg, f"lam_base x{factor:.2f}"


def vary_c(factor):
    cfg = make_baseline()
    cfg.c = max(1, round(C_BASE * factor))
    return cfg, f"c = {cfg.c} (x{factor:.2f})"


def vary_s1_service(factor):
    cfg = make_baseline()
    tiers = list(DEFAULT_TIERS)
    old = tiers[0]
    tiers[0] = SeverityTier(old.name, old.sla_target_hrs, old.sla_pct, old.priority,
                            old.service_mu_hrs * factor, old.service_sigma, old.arrival_share)
    cfg.tiers = tiers
    return cfg, f"S1 svc_mean x{factor:.2f}"


def vary_s4_service(factor):
    cfg = make_baseline()
    tiers = list(DEFAULT_TIERS)
    old = tiers[3]
    tiers[3] = SeverityTier(old.name, old.sla_target_hrs, old.sla_pct, old.priority,
                            old.service_mu_hrs * factor, old.service_sigma, old.arrival_share)
    cfg.tiers = tiers
    return cfg, f"S4 svc_mean x{factor:.2f}"


def vary_s1_sla_window(factor):
    cfg = make_baseline()
    tiers = list(DEFAULT_TIERS)
    old = tiers[0]
    tiers[0] = SeverityTier(old.name, old.sla_target_hrs * factor, old.sla_pct, old.priority,
                            old.service_mu_hrs, old.service_sigma, old.arrival_share)
    cfg.tiers = tiers
    return cfg, f"S1 SLA window x{factor:.2f}"


def vary_sigma(factor):
    cfg = make_baseline()
    tiers = []
    for old in DEFAULT_TIERS:
        tiers.append(SeverityTier(old.name, old.sla_target_hrs, old.sla_pct, old.priority,
                                  old.service_mu_hrs, old.service_sigma * factor, old.arrival_share))
    cfg.tiers = tiers
    return cfg, f"all sigma x{factor:.2f}"


def vary_s1_share(factor):
    cfg = make_baseline()
    tiers = list(DEFAULT_TIERS)
    new_s1_share = min(0.30, tiers[0].arrival_share * factor)
    # Redistribute remainder proportionally across S2–S4
    remaining = 1.0 - new_s1_share
    old_rest = sum(t.arrival_share for t in tiers[1:])
    new_tiers = [SeverityTier(tiers[0].name, tiers[0].sla_target_hrs, tiers[0].sla_pct,
                              tiers[0].priority, tiers[0].service_mu_hrs, tiers[0].service_sigma,
                              new_s1_share)]
    for t in tiers[1:]:
        new_tiers.append(SeverityTier(t.name, t.sla_target_hrs, t.sla_pct, t.priority,
                                      t.service_mu_hrs, t.service_sigma,
                                      t.arrival_share * remaining / old_rest))
    cfg.tiers = new_tiers
    return cfg, f"S1 share x{factor:.2f}"


VARIATIONS = [
    vary_lam, vary_c, vary_s1_service, vary_s4_service,
    vary_s1_sla_window, vary_sigma, vary_s1_share,
]

FACTORS = [0.70, 0.85, 1.0, 1.15, 1.30]


def main():
    rows = []
    t0 = time.time()

    for vary_fn in VARIATIONS:
        for factor in FACTORS:
            cfg, label = vary_fn(factor)
            print(f"  {label:30s} rho~{cfg.rho_approx:.3f} ...", end="", flush=True)
            try:
                summary = run_and_summarise(cfg)
                p_name = label.split("x")[0].strip() if "x" in label else label
                if p_name.startswith("c "):
                    p_name = "c"
                rows.append({
                    "parameter": p_name,
                    "factor": factor,
                    "label": label,
                    "rho_approx": round(cfg.rho_approx, 3),
                    "overall_sla": round(summary["overall"]["sla_pct"] * 100, 2),
                    "s1_sla": round(summary["S1"]["sla_pct"] * 100, 2),
                    "s4_sla": round(summary["S4"]["sla_pct"] * 100, 2),
                    "s4_mean_wait": round(summary["S4"]["mean_wait"], 4),
                    "overall_mean_wait": round(summary["overall"]["mean_wait"], 4),
                })
                print(f"  SLA={summary['overall']['sla_pct']*100:.1f}%")
            except Exception as e:
                print(f"  ERROR: {e}")
                p_name = label.split("x")[0].strip() if "x" in label else label
                if p_name.startswith("c "):
                    p_name = "c"
                rows.append({
                    "parameter": p_name,
                    "factor": factor, "label": label,
                    "rho_approx": round(cfg.rho_approx, 3),
                    "overall_sla": 0, "s1_sla": 0, "s4_sla": 0,
                    "s4_mean_wait": float("inf"), "overall_mean_wait": float("inf"),
                })

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)
    out_csv = "../results/exp4_sensitivity.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  Wrote {out_csv}  ({elapsed:.0f}s)")

    # -- Tornado chart: impact on overall SLA at +/-30% --
    params = df["parameter"].unique()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, metric, title in [
        (ax1, "overall_sla", "Overall SLA (%)"),
        (ax2, "s1_sla", "S1 SLA (%)")
    ]:
        baseline_val = df[(df["factor"] == 1.0)].iloc[0][metric]
        deltas_lo = []
        deltas_hi = []
        labels = []

        for param in params:
            sub = df[df["parameter"] == param]
            lo = sub[sub["factor"] == 0.70]
            hi = sub[sub["factor"] == 1.30]
            if len(lo) > 0 and len(hi) > 0:
                d_lo = lo.iloc[0][metric] - baseline_val
                d_hi = hi.iloc[0][metric] - baseline_val
                deltas_lo.append(d_lo)
                deltas_hi.append(d_hi)
                labels.append(param)

        # Sort by total swing
        swings = [abs(hi - lo) for lo, hi in zip(deltas_lo, deltas_hi)]
        order = np.argsort(swings)[::-1]

        y = np.arange(len(labels))
        ax.barh(y, [deltas_lo[i] for i in order], height=0.4, align="center",
                color="#d62728", alpha=0.7, label="-30%")
        ax.barh(y, [deltas_hi[i] for i in order], height=0.4, align="center",
                color="#2ca02c", alpha=0.7, label="+30%")
        ax.set_yticks(y)
        ax.set_yticklabels([labels[i] for i in order], fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"Δ {title} from baseline ({baseline_val:.1f}%)", fontsize=11)
        ax.set_title(f"Sensitivity: {title}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    chart_path = "../results/exp4_sensitivity.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    print(f"  Wrote {chart_path}")

    # -- Print key findings --
    print("\n" + "=" * 70)
    print("  SENSITIVITY SUMMARY (baseline rho~0.85)")
    print("=" * 70)
    baseline = df[df["factor"] == 1.0].iloc[0]
    print(f"  Baseline: overall SLA={baseline['overall_sla']:.1f}%  "
          f"S1={baseline['s1_sla']:.1f}%  S4={baseline['s4_sla']:.1f}%\n")

    for param in params:
        sub = df[df["parameter"] == param]
        lo = sub[sub["factor"] == 0.70]
        hi = sub[sub["factor"] == 1.30]
        if len(lo) > 0 and len(hi) > 0:
            swing = abs(hi.iloc[0]["overall_sla"] - lo.iloc[0]["overall_sla"])
            print(f"  {param:25s}  -30%: {lo.iloc[0]['overall_sla']:6.1f}%  "
                  f"+30%: {hi.iloc[0]['overall_sla']:6.1f}%  "
                  f"swing={swing:.1f}pp")

    return 0


if __name__ == "__main__":
    sys.exit(main())
