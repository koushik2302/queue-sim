"""
Phase 1: The Erlang-C Ground Truth.
Provides analytical solutions for M/M/c queueing systems.
"""

import math

def offered_load(lam: float, mu: float, c: int) -> float:
    """Calculate offered load a = lam/mu."""
    return lam / mu

def utilisation(lam: float, mu: float, c: int) -> float:
    """Calculate utilisation rho = lam/(cmu). Raises ValueError if rho >= 1."""
    rho = lam / (c * mu)
    if rho >= 1.0:
        raise ValueError(f"System is unstable: utilisation rho = {rho:.3f} >= 1")
    return rho

def erlang_c(lam: float, mu: float, c: int) -> float:
    """
    Calculate the probability that an arriving ticket has to wait in the queue: C(c, a).
    Formula:
      C(c, a) = [a^c / c! * 1/(1-rho)] / [sum_{k=0}^{c-1} (a^k / k!) + a^c/c! * 1/(1-rho)]
    """
    a = offered_load(lam, mu, c)
    rho = utilisation(lam, mu, c)
    
    # Numerator term
    num = (a ** c) / math.factorial(c) * (1.0 / (1.0 - rho))
    
    # Denominator summation term
    denom_sum = sum((a ** k) / math.factorial(k) for k in range(c))
    
    denom = denom_sum + num
    return num / denom

def mean_wait_in_queue(lam: float, mu: float, c: int) -> float:
    """Calculate average wait time in queue (Wq)."""
    c_prob = erlang_c(lam, mu, c)
    return c_prob / (c * mu - lam)

def mean_time_in_system(lam: float, mu: float, c: int) -> float:
    """Calculate average total time in the system (W = Wq + 1/mu)."""
    return mean_wait_in_queue(lam, mu, c) + (1.0 / mu)

def mean_queue_length(lam: float, mu: float, c: int) -> float:
    """Calculate average number of tickets waiting in the queue (Lq = lam * Wq)."""
    return lam * mean_wait_in_queue(lam, mu, c)

def prob_wait_exceeds(lam: float, mu: float, c: int, t: float) -> float:
    """Calculate the probability that the queue wait exceeds time t: P(Wq > t)."""
    c_prob = erlang_c(lam, mu, c)
    return c_prob * math.exp(-(c * mu - lam) * t)

def service_level(lam: float, mu: float, c: int, t: float) -> float:
    """Calculate SLA attainment (fraction of tickets wait <= t): 1 - P(Wq > t)."""
    return 1.0 - prob_wait_exceeds(lam, mu, c, t)

def min_servers_for_sla(lam: float, mu: float, t: float, target: float) -> int:
    """Find the smallest c meeting the target SLA attainment at threshold t."""
    # Start with minimum c required for stability (rho < 1 => c > lam/mu)
    c = max(1, math.floor(lam / mu) + 1)
    while True:
        try:
            sla = service_level(lam, mu, c, t)
            if sla >= target:
                return c
        except ValueError:
            # If system is unstable, we definitely need more servers
            pass
        c += 1

if __name__ == "__main__":
    # Sanity check: lam=10, mu=2, c=6
    lam_test, mu_test, c_test = 10.0, 2.0, 6
    print("Running Erlang-C Sanity Check (lam=10, mu=2, c=6):")
    try:
        rho = utilisation(lam_test, mu_test, c_test)
        c_prob = erlang_c(lam_test, mu_test, c_test)
        wq = mean_wait_in_queue(lam_test, mu_test, c_test)
        w = mean_time_in_system(lam_test, mu_test, c_test)
        lq = mean_queue_length(lam_test, mu_test, c_test)
        sla_1h = service_level(lam_test, mu_test, c_test, 1.0)
        
        print(f"  Utilisation (rho): {rho:.3f}")
        print(f"  P(wait) (C(c, a)): {c_prob:.4f}")
        print(f"  Mean Wait (Wq): {wq:.4f} hours ({wq * 60:.2f} mins)")
        print(f"  Mean Time in System (W): {w:.4f} hours")
        print(f"  Mean Queue Length (Lq): {lq:.4f} tickets")
        print(f"  SLA (wait <= 1.0h): {sla_1h * 100:.2f}%")
        
        min_c = min_servers_for_sla(lam_test, mu_test, 1.0, 0.95)
        print(f"  Min servers for 95% SLA (wait <= 1.0h): {min_c}")
    except ValueError as e:
        print(f"Error: {e}")
