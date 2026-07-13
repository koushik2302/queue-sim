"""
Week 3 — Experiment 2: Policy Comparison

FIFO vs Strict Priority vs Earliest-Deadline-First vs Anti-Starvation Hybrid.

The question: does strict severity-priority beat FIFO — and what does it
quietly cost? Watch for S4 starvation under strict priority at high rho.

Policies:
  1. FIFO          — first come, first served regardless of severity
  2. Strict Priority — S1 always before S2, S2 before S3, etc.
  3. EDF            — earliest deadline first (arrival + sla_target)
  4. Hybrid         — priority, but tickets waiting > 50% of their SLA
                      window get boosted one priority level (anti-starvation)

Run at two utilisation levels: moderate (rho~0.75) and high (rho~0.90)
to show how the trade-offs sharpen under load.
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


# --------------------------------------------------------------
#  Custom simulation with pluggable priority functions
# --------------------------------------------------------------
def _priority_fn_fifo(ticket, env):
    """FIFO: priority = arrival time."""
    return ticket.arrival


def _priority_fn_strict(ticket, env):
    """Strict severity: S1=1, S2=2, S3=3, S4=4. Ties broken by arrival."""
    return (ticket.priority, ticket.arrival)


def _priority_fn_edf(ticket, env):
    """Earliest deadline first: arrival + sla_target."""
    return ticket.arrival + ticket.sla_target_hrs


def _priority_fn_hybrid(ticket, env):
    """
    Anti-starvation hybrid: start with severity priority, but if a ticket
    has been waiting > 50% of its SLA window, boost it one level.
    """
    waited = env.now - ticket.arrival
    fraction_used = waited / ticket.sla_target_hrs if ticket.sla_target_hrs > 0 else 0
    # Boost: reduce priority number (= higher priority) by 1 for each 50% of SLA consumed
    boost = int(fraction_used / 0.5)
    effective_prio = max(0, ticket.priority - boost)
    return (effective_prio, ticket.arrival)


POLICIES = {
    "FIFO": _priority_fn_fifo,
    "Strict Priority": _priority_fn_strict,
    "Earliest Deadline": _priority_fn_edf,
    "Hybrid (anti-starve)": _priority_fn_hybrid,
}


def _ticket_process_policy(env, ticket, engineers, rng, tier, priority_fn):
    prio = priority_fn(ticket, env)
    # PriorityResource accepts any comparable as priority
    with engineers.request(priority=prio) as req:
        yield req
        ticket.start_service = env.now
        m, s = _lognormal_mean_and_sigma(tier.service_mu_hrs, tier.service_sigma)
        service_time = rng.lognormal(m, s)
        yield env.timeout(service_time)
        ticket.end_service = env.now


def _arrival_process_policy(env, engineers, rng, cfg, completed, priority_fn):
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
        t = Ticket2(
            tid=tid, severity=tier.name, priority=tier.priority,
            sla_target_hrs=tier.sla_target_hrs, arrival=env.now,
        )
        env.process(_ticket_process_policy(env, t, engineers, rng, tier, priority_fn))
        completed.append(t)


def run_policy(cfg, seed, priority_fn):
    """Run one replication with a custom priority function."""
    cfg.validate()
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    engineers = simpy.PriorityResource(env, capacity=cfg.c)
    completed = []
    env.process(_arrival_process_policy(env, engineers, rng, cfg, completed, priority_fn))
    env.run()

    kept = [t for t in completed
            if t.arrival >= cfg.warmup_hours and t.end_service is not None]
    if not kept:
        raise RuntimeError("No tickets survived warm-up.")

    waits = np.array([t.wait for t in kept])
    sevs = np.array([t.severity for t in kept])
    sla_met = np.array([t.sla_met for t in kept])

    per_tier = {}
    for tier in cfg.tiers:
        mask = sevs == tier.name
        if mask.sum() == 0:
            per_tier[tier.name] = {"n": 0, "mean_wait": 0, "p95_wait": 0, "sla_pct": 1.0}
            continue
        tw = waits[mask]
        per_tier[tier.name] = {
            "n": int(mask.sum()),
            "mean_wait": float(tw.mean()),
            "p95_wait": float(np.percentile(tw, 95)),
            "sla_pct": float(sla_met[mask].mean()),
        }

    return {
        "n_tickets": len(kept),
        "overall_sla": float(sla_met.mean()),
        "overall_mean_wait": float(waits.mean()),
        "per_tier": per_tier,
    }


N_REPS = 15
SIM_HOURS = 3_000.0
WARMUP_HOURS = 400.0
C = 8
WEIGHTED_SVC = 0.4725


def main():
    rho_levels = {"moderate (rho~0.75)": 0.75, "high (rho~0.90)": 0.90}
    all_rows = []
    t0 = time.time()

    for rho_label, rho_target in rho_levels.items():
        lam = rho_target * C / WEIGHTED_SVC
        cfg = Week2Config(
            lam_base=lam, c=C,
            sim_hours=SIM_HOURS, warmup_hours=WARMUP_HOURS,
            use_priority=True, nonstationary=True,
        )

        for policy_name, priority_fn in POLICIES.items():
            print(f"  {rho_label} | {policy_name:25s} ...", end="", flush=True)
            rep_results = [run_policy(cfg, seed=42+i, priority_fn=priority_fn)
                           for i in range(N_REPS)]

            # Aggregate
            for tier in ["S1", "S2", "S3", "S4"]:
                sla_vals = [r["per_tier"][tier]["sla_pct"] for r in rep_results]
                wait_vals = [r["per_tier"][tier]["mean_wait"] for r in rep_results]
                p95_vals = [r["per_tier"][tier]["p95_wait"] for r in rep_results]

                from scipy import stats
                m = np.mean(sla_vals)
                sem = stats.sem(sla_vals) if len(sla_vals) > 1 else 0
                half = sem * stats.t.ppf(0.975, max(len(sla_vals)-1, 1))

                all_rows.append({
                    "rho_level": rho_label,
                    "rho": round(rho_target, 2),
                    "policy": policy_name,
                    "tier": tier,
                    "sla_pct": round(m * 100, 2),
                    "sla_ci_lo": round((m - half) * 100, 2),
                    "sla_ci_hi": round((m + half) * 100, 2),
                    "mean_wait_hr": round(np.mean(wait_vals), 4),
                    "p95_wait_hr": round(np.mean(p95_vals), 4),
                })

            overall_sla = np.mean([r["overall_sla"] for r in rep_results])
            print(f"  overall SLA={overall_sla*100:.1f}%")

    elapsed = time.time() - t0
    df = pd.DataFrame(all_rows)
    out_csv = "../results/exp2_policy_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  Wrote {out_csv}  ({elapsed:.0f}s)")

    # -- Charts --
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    policy_colors = {
        "FIFO": "#1f77b4",
        "Strict Priority": "#d62728",
        "Earliest Deadline": "#2ca02c",
        "Hybrid (anti-starve)": "#ff7f0e",
    }
    tier_targets = {"S1": 95, "S2": 90, "S3": 85, "S4": 80}
    tiers = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(tiers))
    width = 0.20

    for idx, (rho_label, rho_target) in enumerate(rho_levels.items()):
        ax = axes[idx]
        sub = df[df["rho"] == rho_target]

        for j, (policy, color) in enumerate(policy_colors.items()):
            ps = sub[sub["policy"] == policy]
            vals = [ps[ps["tier"] == t]["sla_pct"].values[0] for t in tiers]
            bars = ax.bar(x + j * width, vals, width, label=policy, color=color, alpha=0.85)

        # Target lines
        for k, t in enumerate(tiers):
            ax.plot([x[k] - 0.1, x[k] + 4*width + 0.1], [tier_targets[t], tier_targets[t]],
                    "k--", alpha=0.4, linewidth=1)

        ax.set_xticks(x + 1.5 * width)
        ax.set_xticklabels(tiers)
        ax.set_xlabel("Severity Tier", fontsize=12)
        ax.set_title(f"Policy Comparison — {rho_label}", fontsize=13, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.grid(True, axis="y", alpha=0.3)
        if idx == 0:
            ax.set_ylabel("SLA Attainment (%)", fontsize=12)
            ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    chart_path = "../results/exp2_policy_comparison.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    print(f"  Wrote {chart_path}")

    # -- Print comparison table --
    print("\n" + "=" * 90)
    print("  S4 STARVATION CHECK (the quiet cost of strict priority)")
    print("=" * 90)
    pd.set_option("display.width", 130)
    for rho_label in rho_levels:
        print(f"\n  {rho_label}:")
        sub = df[(df["rho_level"] == rho_label) & (df["tier"] == "S4")]
        sub_s1 = df[(df["rho_level"] == rho_label) & (df["tier"] == "S1")]
        for _, row in sub.iterrows():
            s1_row = sub_s1[sub_s1["policy"] == row["policy"]].iloc[0]
            print(f"    {row['policy']:25s}  S1 SLA={s1_row['sla_pct']:6.2f}%  "
                  f"S4 SLA={row['sla_pct']:6.2f}%  "
                  f"S4 mean_wait={row['mean_wait_hr']:.3f}h  "
                  f"S4 p95={row['p95_wait_hr']:.3f}h")

    return 0


if __name__ == "__main__":
    sys.exit(main())
