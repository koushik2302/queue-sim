"""
Week 2 — Run the realistic queue simulation and report results.

Experiments:
  A. Priority vs FIFO under severity tiers + lognormal service times
  B. Stationary vs non-stationary arrivals
  C. Per-tier SLA breakdown showing S4 starvation under strict priority
"""

import sys
import time
import pandas as pd
import numpy as np
from sim_week2 import Week2Config, run_replications_week2, summarise_week2, DEFAULT_TIERS

N_REPS = 20
SIM_HOURS = 4_000.0
WARMUP_HOURS = 500.0


def _run_scenario(label, cfg):
    print(f"\n{'-'*70}")
    print(f"  {label}")
    print(f"  c={cfg.c}  lam_base={cfg.lam_base}  rho~{cfg.rho_approx:.3f}"
          f"  priority={'ON' if cfg.use_priority else 'OFF (FIFO)'}"
          f"  nonstationary={'ON' if cfg.nonstationary else 'OFF'}")
    print(f"{'-'*70}")

    t0 = time.time()
    results = run_replications_week2(cfg, n_reps=N_REPS)
    elapsed = time.time() - t0

    summary = summarise_week2(results)

    rows = []
    for key in ["overall", "S1", "S2", "S3", "S4"]:
        s = summary[key]
        ci_lo, ci_hi = s["sla_ci"]
        tier_def = next((t for t in cfg.tiers if t.name == key), None)
        target = tier_def.sla_pct if tier_def else None
        met_target = ""
        if target is not None:
            met_target = "[OK]" if s["sla_pct"] >= target else "[X]"

        rows.append({
            "tier": key,
            "n_tickets": s["n_tickets"],
            "mean_wait_hr": round(s["mean_wait"], 4),
            "p95_wait_hr": round(s["p95_wait"], 4),
            "sla_%": round(100 * s["sla_pct"], 2),
            "sla_ci_lo": round(100 * ci_lo, 2),
            "sla_ci_hi": round(100 * ci_hi, 2),
            "target_%": round(100 * target, 0) if target else "",
            "met?": met_target,
        })

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 130)
    pd.set_option("display.max_columns", None)
    print(df.to_string(index=False))
    print(f"  ({N_REPS} reps x {SIM_HOURS:,.0f}h, elapsed {elapsed:.1f}s)")
    return summary, df


def main():
    all_frames = {}

    # -- Scenario 1: Priority + non-stationary (the realistic baseline) --
    cfg1 = Week2Config(
        lam_base=10.0, c=6,
        sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
        use_priority=True, nonstationary=True,
    )
    s1, df1 = _run_scenario("SCENARIO 1: Priority + Non-stationary (realistic)", cfg1)
    all_frames["priority_nonstat"] = df1

    # -- Scenario 2: FIFO + non-stationary --
    cfg2 = Week2Config(
        lam_base=10.0, c=6,
        sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
        use_priority=False, nonstationary=True,
    )
    s2, df2 = _run_scenario("SCENARIO 2: FIFO + Non-stationary", cfg2)
    all_frames["fifo_nonstat"] = df2

    # -- Scenario 3: Priority + stationary (isolate the arrival effect) --
    cfg3 = Week2Config(
        lam_base=10.0, c=6,
        sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
        use_priority=True, nonstationary=False,
    )
    s3, df3 = _run_scenario("SCENARIO 3: Priority + Stationary (constant arrivals)", cfg3)
    all_frames["priority_stat"] = df3

    # -- Scenario 4: Higher load (rho~0.85) to stress-test --
    cfg4 = Week2Config(
        lam_base=14.0, c=8,
        sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
        use_priority=True, nonstationary=True,
    )
    s4, df4 = _run_scenario("SCENARIO 4: Higher load (rho~0.85), Priority + Non-stationary", cfg4)
    all_frames["high_load"] = df4

    # -- Comparison table --
    print("\n" + "=" * 80)
    print("  COMPARISON: S1 SLA across scenarios")
    print("=" * 80)
    for label, df in all_frames.items():
        s1_row = df[df["tier"] == "S1"].iloc[0]
        s4_row = df[df["tier"] == "S4"].iloc[0]
        print(f"  {label:25s}  S1 SLA={s1_row['sla_%']:6.2f}%   "
              f"S4 SLA={s4_row['sla_%']:6.2f}%   "
              f"S4 mean_wait={s4_row['mean_wait_hr']:.4f}h")

    print("\n  Key questions for Week 3:")
    print("  * Does S4 starve under priority? (compare FIFO vs priority S4 SLA)")
    print("  * Does non-stationarity degrade SLA beyond what rho alone predicts?")
    print("  * Where does the utilisation cliff begin with lognormal tails?\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
