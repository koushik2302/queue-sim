"""
Phase 2: The SimPy Engine.
Discrete-event simulation of an M/M/c queueing system under FIFO policy.
"""

from dataclasses import dataclass
from typing import List
import numpy as np
import simpy
from scipy import stats

@dataclass
class QueueConfig:
    lam: float          # Arrival rate (tickets/hour)
    mu: float           # Service rate per server (tickets/hour)
    c: int              # Number of servers (engineers)
    sim_hours: float    # Simulation time
    warmup_hours: float # Warmup period to discard initial transient state

    @property
    def rho(self) -> float:
        return self.lam / (self.c * self.mu)

    def validate(self):
        if self.rho >= 1.0:
            raise ValueError(f"System is unstable: rho = {self.rho:.3f} >= 1")
        if self.warmup_hours >= self.sim_hours:
            raise ValueError("Warmup hours must be less than simulation hours")

@dataclass
class Ticket:
    tid: int
    arrival: float
    start_service: float = None
    end_service: float = None

    @property
    def wait(self) -> float:
        return self.start_service - self.arrival if self.start_service is not None else None

    @property
    def time_in_system(self) -> float:
        return self.end_service - self.arrival if self.end_service is not None else None

@dataclass
class RunResult:
    n_tickets: int
    mean_wait: float
    p_wait: float
    mean_time_in_system: float
    lq: float
    sla_attainment: float  # wait <= 1.0 hour

def _ticket_process(env, ticket: Ticket, engineers, rng, cfg: QueueConfig, completed: List[Ticket]):
    """Lifecycle of one ticket: queue -> service -> leave."""
    with engineers.request() as req:
        yield req  # Wait for a free engineer
        ticket.start_service = env.now
        service_time = rng.exponential(1.0 / cfg.mu)
        yield env.timeout(service_time)
        ticket.end_service = env.now
    completed.append(ticket)

def _arrival_process(env, engineers, rng, cfg: QueueConfig, completed: List[Ticket]):
    """Poisson arrivals."""
    tid = 0
    while env.now < cfg.sim_hours:
        gap = rng.exponential(1.0 / cfg.lam)
        yield env.timeout(gap)
        if env.now >= cfg.sim_hours:
            break
        tid += 1
        ticket = Ticket(tid=tid, arrival=env.now)
        env.process(_ticket_process(env, ticket, engineers, rng, cfg, completed))

def run_once(cfg: QueueConfig, seed: int) -> RunResult:
    """Run a single replication of the simulation."""
    cfg.validate()
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    engineers = simpy.Resource(env, capacity=cfg.c)
    completed = []
    
    env.process(_arrival_process(env, engineers, rng, cfg, completed))
    # Run the simulation until all processes complete (queue drains)
    env.run()
    
    # Filter out tickets that arrived during warmup or are not completed
    kept = [t for t in completed if t.arrival >= cfg.warmup_hours and t.end_service is not None]
    
    if not kept:
        raise RuntimeError("No tickets completed after warmup.")
    
    waits = np.array([t.wait for t in kept])
    time_in_system = np.array([t.time_in_system for t in kept])
    
    mean_wait = float(np.mean(waits))
    # Ticket has to wait if start_service > arrival (with some float tolerance)
    p_wait = float(np.mean(waits > 1e-9))
    mean_time_system = float(np.mean(time_in_system))
    # Lq = lam * Wq (Little's Law applied to the queue queueing period)
    lq = cfg.lam * mean_wait
    # SLA attainment (fraction of tickets with wait <= 1.0 hour)
    sla_attainment = float(np.mean(waits <= 1.0))
    
    return RunResult(
        n_tickets=len(kept),
        mean_wait=mean_wait,
        p_wait=p_wait,
        mean_time_in_system=mean_time_system,
        lq=lq,
        sla_attainment=sla_attainment
    )

def run_replications(cfg: QueueConfig, n_reps: int, base_seed: int = 42) -> List[RunResult]:
    """Run multiple independent replications."""
    return [run_once(cfg, seed=base_seed + i) for i in range(n_reps)]

def summarise(results: List[RunResult], metric: str, ci: float = 0.95):
    """
    Calculate the mean and CI across replications for a given metric.
    metric can be: 'mean_wait', 'p_wait', 'mean_time_in_system', 'lq', 'sla_attainment'
    """
    vals = np.array([getattr(r, metric) for r in results])
    mean_val = float(np.mean(vals))
    n = len(vals)
    if n <= 1:
        return mean_val, (mean_val, mean_val)
    
    sem = stats.sem(vals)
    # Student's t distribution CI
    half_width = sem * stats.t.ppf((1 + ci) / 2.0, df=n - 1)
    return mean_val, (mean_val - half_width, mean_val + half_width)
