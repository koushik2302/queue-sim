"""
Phase 3: Validation.
Compares simulation results against Erlang-C analytical solutions.
"""

import os
import sys
import pandas as pd
import numpy as np

# Add src to path just in case
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from analytic import (
    utilisation,
    erlang_c,
    mean_wait_in_queue,
    mean_queue_length,
    service_level
)
from sim import QueueConfig, run_replications, summarise

# Validation configurations
SCENARIOS = [
    ("light",    6.0, 2.0,  6),   # rho=0.50
    ("moderate", 8.0, 2.0,  6),   # rho=0.67
    ("busy",    10.0, 2.0,  6),   # rho=0.83
    ("heavy",   10.8, 2.0,  6),   # rho=0.90
    ("small c",  3.0, 2.0,  2),   # rho=0.75
    ("large c", 32.0, 2.0, 20),   # rho=0.80
]

METRICS = {
    "mean_wait": {
        "analytic_fn": lambda lam, mu, c: mean_wait_in_queue(lam, mu, c),
        "label": "Wq (Mean Wait)",
    },
    "p_wait": {
        "analytic_fn": lambda lam, mu, c: erlang_c(lam, mu, c),
        "label": "P(wait) (Erlang-C)",
    },
    "lq": {
        "analytic_fn": lambda lam, mu, c: mean_queue_length(lam, mu, c),
        "label": "Lq (Mean Queue)",
    },
    "sla_attainment": {
        "analytic_fn": lambda lam, mu, c: service_level(lam, mu, c, 1.0),
        "label": "SLA (wait <= 1h)",
    }
}

# Run parameters
N_REPS = 25
SIM_HOURS = 6000.0
WARMUP_HOURS = 600.0

def main():
    print(f"Starting engine validation against Erlang-C...")
    print(f"Running {N_REPS} replications (sim_hours={SIM_HOURS}, warmup={WARMUP_HOURS})")
    
    rows = []
    total_checks = 0
    failed_checks = 0
    ci_half_widths = []

    for name, lam, mu, c in SCENARIOS:
        rho = utilisation(lam, mu, c)
        print(f"\nScenario: {name} (lam={lam}, mu={mu}, c={c}, rho={rho:.3f})")
        
        cfg = QueueConfig(
            lam=lam,
            mu=mu,
            c=c,
            sim_hours=SIM_HOURS,
            warmup_hours=WARMUP_HOURS
        )
        
        results = run_replications(cfg, n_reps=N_REPS)
        
        for metric_name, m_info in METRICS.items():
            analytic_val = m_info["analytic_fn"](lam, mu, c)
            sim_mean, (ci_lo, ci_hi) = summarise(results, metric_name)
            
            # Check if analytic value is inside the 95% CI
            contained = (ci_lo <= analytic_val <= ci_hi)
            total_checks += 1
            
            ci_width = ci_hi - ci_lo
            half_width_pct = (ci_width / 2.0) / (sim_mean if sim_mean > 0 else 1.0) * 100.0
            ci_half_widths.append(half_width_pct)
            
            if not contained:
                failed_checks += 1
                status = "FAIL [X]"
            else:
                status = "PASS [OK]"
                
            print(f"  {m_info['label']:18s} | Analytic: {analytic_val:.4f} | Sim: {sim_mean:.4f} (95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]) | {status}")
            
            rows.append({
                "scenario": name,
                "lam": lam,
                "mu": mu,
                "c": c,
                "rho": rho,
                "metric": metric_name,
                "analytic": analytic_val,
                "sim_mean": sim_mean,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "passed": contained
            })

    # Save to results/validation.csv
    src_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(src_dir)
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, "validation.csv")
    
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved validation report to: {out_csv}")
    
    # Precision check
    mean_ci_half_width = np.mean(ci_half_widths)
    print(f"Mean CI half-width percentage: {mean_ci_half_width:.2f}%")
    if mean_ci_half_width > 5.0:
        print(f"WARNING: Mean CI half-width is relatively wide ({mean_ci_half_width:.2f}%). Accuracy bounds may be loose.")
        
    print(f"\nValidation Summary:")
    print(f"  Total checks run: {total_checks}")
    print(f"  Failed containment: {failed_checks}")
    print(f"  Expected random failures: ~1.2 (binomial n=24, p=0.05)")
    
    # Pass threshold: fail if >= 4 checks miss CI
    if failed_checks >= 4:
        print(f"RESULT: FAILED (Too many checks missed CI: {failed_checks}/24). Check for implementation bias!")
        return 1
    else:
        print(f"RESULT: PASSED (Fewer than 4 checks missed CI: {failed_checks}/24). Simulation matches Erlang-C.")
        return 0

if __name__ == "__main__":
    sys.exit(main())
