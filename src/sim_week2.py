"""
Week 2 — Realistic support queue simulation.

What changes from Week 1 (M/M/c):
  1. SEVERITY TIERS (S1–S4) with per-tier SLA targets and arrival mix.
  2. LOGNORMAL SERVICE TIMES — real support has a long right tail;
     exponential badly understates it. A few tickets eat an entire day.
  3. NON-STATIONARY ARRIVALS — business-hours peak, Monday spike.
  4. PRIORITY QUEUING — PriorityResource so S1 jumps the queue.

The M/M/c assumption existed ONLY to enable the Erlang-C check (Week 1).
From here on, no closed-form answer exists — which is exactly why
simulation is the right tool, and exactly why Week 1 had to come first.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import numpy as np
import simpy


# --------------------------------------------------------------
#  Severity tier definitions
# --------------------------------------------------------------
@dataclass(frozen=True)
class SeverityTier:
    """
    Parameters for one severity level.

    sla_target_hrs : queue wait must be under this to meet SLA
    sla_pct        : fraction that must meet the target (e.g. 0.95)
    priority       : lower = higher priority for PriorityResource
    service_mu     : mean service time (hours) — centre of lognormal
    service_sigma  : lognormal shape parameter (sigma of underlying normal)
                     sigma ~ 0.8–1.0 gives the heavy right tail seen in real
                     support; sigma = 0 would collapse to deterministic.
    arrival_share  : fraction of total arrivals that are this severity
    """
    name: str
    sla_target_hrs: float
    sla_pct: float
    priority: int
    service_mu_hrs: float
    service_sigma: float
    arrival_share: float


# Synthetic but plausible enterprise L1/L2 mix.
# Service times informed by general industry experience, not proprietary data.
DEFAULT_TIERS = [
    SeverityTier("S1", sla_target_hrs=0.25, sla_pct=0.95, priority=1,
                 service_mu_hrs=0.75, service_sigma=0.6, arrival_share=0.05),
    SeverityTier("S2", sla_target_hrs=1.0,  sla_pct=0.90, priority=2,
                 service_mu_hrs=0.50, service_sigma=0.8, arrival_share=0.15),
    SeverityTier("S3", sla_target_hrs=4.0,  sla_pct=0.85, priority=3,
                 service_mu_hrs=0.50, service_sigma=0.9, arrival_share=0.40),
    SeverityTier("S4", sla_target_hrs=8.0,  sla_pct=0.80, priority=4,
                 service_mu_hrs=0.40, service_sigma=1.0, arrival_share=0.40),
]


def _lognormal_mean_and_sigma(mu_hrs: float, sigma: float):
    """
    Convert desired mean + lognormal shape into the underlying normal params.
    If X ~ Lognormal(m, s), then E[X] = exp(m + s²/2).
    So m = ln(mu) - s²/2.
    """
    import math
    m = math.log(mu_hrs) - (sigma ** 2) / 2.0
    return m, sigma


# --------------------------------------------------------------
#  Non-stationary arrival rate
# --------------------------------------------------------------
def arrival_rate_multiplier(hour_of_day: float, day_of_week: int) -> float:
    """
    Time-varying multiplier on the base arrival rate.

    hour_of_day : 0–24 (fractional)
    day_of_week : 0=Monday … 6=Sunday

    Shape:
      - Business hours (8–18): full rate
      - Overnight (22–6): 20% of base
      - Shoulders (6–8, 18–22): linear ramp
      - Monday: 1.3x (backlog from weekend)
      - Weekend: 0.3x
    """
    # Hour-of-day profile
    if 8.0 <= hour_of_day < 18.0:
        h_mult = 1.0
    elif 22.0 <= hour_of_day or hour_of_day < 6.0:
        h_mult = 0.20
    elif 6.0 <= hour_of_day < 8.0:
        h_mult = 0.20 + 0.80 * (hour_of_day - 6.0) / 2.0
    else:  # 18–22
        h_mult = 1.0 - 0.80 * (hour_of_day - 18.0) / 4.0

    # Day-of-week profile
    if day_of_week >= 5:  # Sat/Sun
        d_mult = 0.30
    elif day_of_week == 0:  # Monday
        d_mult = 1.30
    else:
        d_mult = 1.0

    return h_mult * d_mult


# --------------------------------------------------------------
#  Config
# --------------------------------------------------------------
@dataclass
class Week2Config:
    """
    Full Week 2 configuration.

    lam_base : AVERAGE arrival rate (tickets/hr) across the whole week.
               The actual instantaneous rate is lam_base * multiplier(t).
    """
    lam_base: float = 10.0
    mu_service: float = 2.0       # only used for rho estimate
    c: int = 6
    sim_hours: float = 2000.0
    warmup_hours: float = 200.0
    tiers: List[SeverityTier] = field(default_factory=lambda: list(DEFAULT_TIERS))
    use_priority: bool = True     # False = FIFO regardless of severity
    nonstationary: bool = True    # False = constant rate (for comparison)

    @property
    def rho_approx(self) -> float:
        """Approximate utilisation using weighted-mean service time."""
        weighted_svc = sum(
            t.arrival_share * t.service_mu_hrs for t in self.tiers
        )
        return self.lam_base * weighted_svc / self.c

    def validate(self):
        share_sum = sum(t.arrival_share for t in self.tiers)
        if abs(share_sum - 1.0) > 0.01:
            raise ValueError(f"Arrival shares sum to {share_sum}, not 1.0")
        if self.warmup_hours >= self.sim_hours:
            raise ValueError("warmup must be < sim_hours")


# --------------------------------------------------------------
#  Ticket
# --------------------------------------------------------------
@dataclass
class Ticket2:
    tid: int
    severity: str
    priority: int
    sla_target_hrs: float
    arrival: float
    start_service: Optional[float] = None
    end_service: Optional[float] = None

    @property
    def wait(self) -> float:
        return self.start_service - self.arrival

    @property
    def sla_met(self) -> bool:
        return self.wait <= self.sla_target_hrs


# --------------------------------------------------------------
#  Run result
# --------------------------------------------------------------
@dataclass
class Week2Result:
    n_tickets: int
    overall_mean_wait: float
    overall_p95_wait: float
    overall_sla_pct: float          # fraction meeting their tier's SLA
    per_tier: Dict[str, dict]       # tier_name -> {n, mean_wait, p95_wait, sla_pct}
    waits: np.ndarray = field(repr=False, default=None)
    severities: np.ndarray = field(repr=False, default=None)
    sla_targets: np.ndarray = field(repr=False, default=None)


# --------------------------------------------------------------
#  Simulation
# --------------------------------------------------------------
def _ticket_process(env, ticket, engineers, rng, tier):
    """Lifecycle: queue (with priority) -> service (lognormal) -> leave."""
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


def _arrival_process(env, engineers, rng, cfg, completed):
    """
    Thinning algorithm for non-stationary Poisson arrivals.

    Generate candidates at the PEAK rate, then accept each with probability
    rate(t)/peak_rate. This is exact for any time-varying rate function.
    For stationary mode, every candidate is accepted.
    """
    # Peak multiplier across the week (Monday business hours)
    peak_mult = 1.3 * 1.0  # Monday * business hours
    peak_rate = cfg.lam_base * peak_mult if cfg.nonstationary else cfg.lam_base

    tier_cum = np.cumsum([t.arrival_share for t in cfg.tiers])
    tid = 0

    while env.now < cfg.sim_hours:
        gap = rng.exponential(1.0 / peak_rate)
        yield env.timeout(gap)
        if env.now >= cfg.sim_hours:
            break

        # Thinning: accept with prob = current_rate / peak_rate
        if cfg.nonstationary:
            hour_of_day = env.now % 24.0
            day_of_week = int((env.now // 24.0) % 7)
            mult = arrival_rate_multiplier(hour_of_day, day_of_week)
            accept_prob = (cfg.lam_base * mult) / peak_rate
            if rng.random() > accept_prob:
                continue

        # Assign severity
        u = rng.random()
        tier_idx = int(np.searchsorted(tier_cum, u))
        tier_idx = min(tier_idx, len(cfg.tiers) - 1)
        tier = cfg.tiers[tier_idx]

        tid += 1
        t = Ticket2(
            tid=tid,
            severity=tier.name,
            priority=tier.priority,
            sla_target_hrs=tier.sla_target_hrs,
            arrival=env.now,
        )
        env.process(_ticket_process(env, t, engineers, rng, tier))
        completed.append(t)


def run_once_week2(cfg: Week2Config, seed: int) -> Week2Result:
    cfg.validate()
    rng = np.random.default_rng(seed)
    env = simpy.Environment()

    if cfg.use_priority:
        engineers = simpy.PriorityResource(env, capacity=cfg.c)
    else:
        engineers = simpy.Resource(env, capacity=cfg.c)

    completed: List[Ticket2] = []
    env.process(_arrival_process(env, engineers, rng, cfg, completed))
    env.run()

    # Filter warm-up and only completed tickets
    kept = [t for t in completed
            if t.arrival >= cfg.warmup_hours and t.end_service is not None]
    if not kept:
        raise RuntimeError("No tickets survived warm-up.")

    waits = np.array([t.wait for t in kept])
    sevs = np.array([t.severity for t in kept])
    sla_met = np.array([t.sla_met for t in kept])
    sla_targets = np.array([t.sla_target_hrs for t in kept])

    per_tier = {}
    for tier in cfg.tiers:
        mask = sevs == tier.name
        if mask.sum() == 0:
            per_tier[tier.name] = {"n": 0, "mean_wait": 0, "p95_wait": 0,
                                   "sla_pct": 1.0}
            continue
        tw = waits[mask]
        tsla = sla_met[mask]
        per_tier[tier.name] = {
            "n": int(mask.sum()),
            "mean_wait": float(tw.mean()),
            "p95_wait": float(np.percentile(tw, 95)),
            "sla_pct": float(tsla.mean()),
        }

    return Week2Result(
        n_tickets=len(kept),
        overall_mean_wait=float(waits.mean()),
        overall_p95_wait=float(np.percentile(waits, 95)),
        overall_sla_pct=float(sla_met.mean()),
        per_tier=per_tier,
        waits=waits,
        severities=sevs,
        sla_targets=sla_targets,
    )


def run_replications_week2(cfg: Week2Config, n_reps: int = 20,
                           base_seed: int = 42):
    """Run independent replications, return list of Week2Result."""
    return [run_once_week2(cfg, seed=base_seed + i) for i in range(n_reps)]


def summarise_week2(results: List[Week2Result]):
    """Aggregate across replications: mean +/- CI for each tier and overall."""
    from scipy import stats

    tier_names = list(results[0].per_tier.keys())
    summary = {}

    # Overall
    vals = np.array([r.overall_sla_pct for r in results])
    m = vals.mean()
    sem = stats.sem(vals) if len(vals) > 1 else 0
    half = sem * stats.t.ppf(0.975, max(len(vals) - 1, 1))
    summary["overall"] = {
        "mean_wait": float(np.mean([r.overall_mean_wait for r in results])),
        "p95_wait": float(np.mean([r.overall_p95_wait for r in results])),
        "sla_pct": float(m),
        "sla_ci": (float(m - half), float(m + half)),
        "n_tickets": int(np.mean([r.n_tickets for r in results])),
    }

    # Per tier
    for tn in tier_names:
        vals = np.array([r.per_tier[tn]["sla_pct"] for r in results])
        waits = np.array([r.per_tier[tn]["mean_wait"] for r in results])
        p95s = np.array([r.per_tier[tn]["p95_wait"] for r in results])
        ns = np.array([r.per_tier[tn]["n"] for r in results])
        m = vals.mean()
        sem = stats.sem(vals) if len(vals) > 1 else 0
        half = sem * stats.t.ppf(0.975, max(len(vals) - 1, 1))
        summary[tn] = {
            "mean_wait": float(waits.mean()),
            "p95_wait": float(p95s.mean()),
            "sla_pct": float(m),
            "sla_ci": (float(m - half), float(m + half)),
            "n_tickets": int(ns.mean()),
        }

    return summary
