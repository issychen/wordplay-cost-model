"""
Simple Monte Carlo simulation of Wordplay's monthly cost (draft.tex, Section 5).

Run:  python3 simulation.py
"""

import math
import random
import statistics

# ---------------------------------------------------------------------------
# Inputs (change these to try different scenarios)
# ---------------------------------------------------------------------------

CLASS_SIZES = [30, 30, 25, 20]  # N_i: students in each class
DAYS = 30                       # days in the month
P_MEET = 2 / 3                  # chance a class meets on a given day
HOURS = [1, 2]                  # H_{i,t}: hours if it meets (equally likely)

W_H = 2500                      # Firestore writes per student per hour
S = 300                         # saves per student per hour
DELETES_PER_HOUR = 1500         # deletes per student per hour

CAP_Q = 5                       # daily cap on translation requests per student
LAMBDA = 1.0                    # average translation requests a student wants per day
COST_PER_TRANSLATION = (0.10 * 1500 + 0.50 * 1500) / 1e6  # Haiku, about $0.0009

MU = 0                          # average strings checked for reading level per day

FIXED_PER_MONTH = 1.30 + 0.93 * 2  # scheduler + backups/PITR for a 2 GiB database

N_SIM = 1000                    # simulated months


# ---------------------------------------------------------------------------
# Cost formulas (draft.tex, Section 4)
# ---------------------------------------------------------------------------

def pos(x):
    """(x)^+ = max(x, 0): usage inside a free allowance costs nothing."""
    return max(x, 0)


def firestore_day_cost(writes, reads, deletes):
    """Daily Firestore cost after the free allowances."""
    return (0.09 * pos(writes - 20000)
            + 0.03 * pos(reads - 50000)
            + 0.01 * pos(deletes - 20000)) / 1e5


def reading_check_cost(n_strings):
    """Opus reading-level check: about $0.116 for the first chunk of 40, $0.106 after."""
    if n_strings == 0:
        return 0.0
    chunks = math.ceil(n_strings / 40)
    return 0.116 + 0.106 * (chunks - 1)


def poisson(mean):
    """Poisson random number (Knuth's method; fine for small means)."""
    if mean <= 0:
        return 0
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= random.random()
        if p <= limit:
            return k
        k += 1


# ---------------------------------------------------------------------------
# Simulation (draft.tex, Section 5.2)
# ---------------------------------------------------------------------------

def simulate_month():
    """One random month. Returns its cost broken into parts."""
    firestore = 0.0
    claude = 0.0
    total_students = sum(CLASS_SIZES)

    for _ in range(DAYS):
        writes = reads = deletes = 0
        for n in CLASS_SIZES:
            if random.random() < P_MEET:
                h = random.choice(HOURS)
                writes += W_H * n * h
                reads += n * S * (n - 1) * h  # gallery reads grow with n^2
                deletes += DELETES_PER_HOUR * n * h
        firestore += firestore_day_cost(writes, reads, deletes)

        requests = sum(min(poisson(LAMBDA), CAP_Q) for _ in range(total_students))
        claude += requests * COST_PER_TRANSLATION + reading_check_cost(poisson(MU))

    return {
        "Firestore": firestore,
        "Claude": claude,
        "Fixed": FIXED_PER_MONTH,
        "Total": firestore + claude + FIXED_PER_MONTH,
    }


def monte_carlo(n_sim=N_SIM):
    """Run many months and report the average and 95% confidence interval."""
    months = [simulate_month() for _ in range(n_sim)]
    totals = [m["Total"] for m in months]
    mean = statistics.mean(totals)
    sd = statistics.stdev(totals)
    half_width = 1.96 * sd / math.sqrt(n_sim)

    print(f"Classes: {CLASS_SIZES}  ({sum(CLASS_SIZES)} students), {n_sim} simulated months\n")
    print(f"Average monthly cost: ${mean:.2f}")
    print(f"95% confidence interval: ${mean - half_width:.2f} to ${mean + half_width:.2f}")
    print(f"Spread between months (std dev): ${sd:.2f}\n")
    print("Average share of the bill:")
    for part in ["Firestore", "Claude", "Fixed"]:
        avg = statistics.mean(m[part] for m in months)
        print(f"  {part:<10} ${avg:7.2f}  ({100 * avg / mean:4.1f}%)")


def check():
    """Hand calculation from draft.tex: 30 students, 1 hour costs $0.115 a day."""
    n, h = 30, 1
    cost = firestore_day_cost(W_H * n * h, n * S * (n - 1) * h, DELETES_PER_HOUR * n * h)
    assert abs(cost - 0.1153) < 0.001, cost
    print(f"Check passed: 30 students for 1 hour costs ${cost:.4f} a day\n")


if __name__ == "__main__":
    random.seed(1)
    check()
    monte_carlo()
