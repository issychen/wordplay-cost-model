"""
Monte Carlo simulation of Wordplay's monthly cost (draft.tex, Section 5).

Two kinds of randomness:
  1. Student behaviour: which classes meet, for how long, and how many
     translations each student asks for.
  2. Our uncertain estimates: writes per hour, saves per hour and translation
     demand are drawn from a range for each simulated month, because we
     don't know their real values.

Run:  python3 monte_carlo.py
Writes monte_carlo.png with the distribution of monthly costs.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

N_SIM = 5000                    # simulated months
DAYS = 30
CLASS_SIZES = [30, 30, 25, 20]  # N_i
P_MEET = 2 / 3                  # chance a class meets on a given day
HOURS = [1, 2]                  # hours if it meets, equally likely

# Uncertain estimates: (low, high), drawn uniformly for each month.
W_H_RANGE = (2000, 3000)        # Firestore writes per student per hour (cost sheet: 2500)
S_RANGE = (150, 600)            # saves per student per hour (cost sheet: 300)
LAMBDA_RANGE = (0.5, 2.0)       # translations a student wants on a class day

DELETES_PER_HOUR = 1500
CAP_Q = 5                       # daily translation cap per student
COST_PER_TRANSLATION = (0.10 * 1500 + 0.50 * 1500) / 1e6  # Haiku, about $0.0009

DATABASE_GIB = 2
FIXED_PER_MONTH = 1.30 + 0.93 * DATABASE_GIB  # scheduler + backups/PITR/storage

BUDGET = 30.0                   # B: monthly budget to test against
SEED = 1


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def pos(x):
    return np.maximum(x, 0)


def run(rng):
    sizes = np.array(CLASS_SIZES)
    k = len(sizes)
    shape = (N_SIM, DAYS, k)

    # Uncertain estimates, one draw per simulated month.
    w_h = rng.uniform(*W_H_RANGE, size=(N_SIM, 1, 1))
    s = rng.uniform(*S_RANGE, size=(N_SIM, 1, 1))
    lam = rng.uniform(*LAMBDA_RANGE, size=(N_SIM, 1, 1))

    # Which classes meet each day, and for how long (0 if they don't).
    meets = rng.random(shape) < P_MEET
    hours = rng.choice(HOURS, size=shape) * meets

    # Firestore counts per day, summed over classes.
    writes = (w_h * sizes * hours).sum(axis=2)
    reads = (sizes * s * (sizes - 1) * hours).sum(axis=2)
    deletes = (DELETES_PER_HOUR * sizes * hours).sum(axis=2)
    day_cost = (0.09 * pos(writes - 20000)
                + 0.03 * pos(reads - 50000)
                + 0.01 * pos(deletes - 20000)) / 1e5
    firestore = day_cost.sum(axis=1)

    # Translations: students only ask on days their class meets, capped at CAP_Q.
    claude = np.zeros(N_SIM)
    for i, n in enumerate(sizes):
        wanted = rng.poisson(lam[:, :, 0][:, :, None], size=(N_SIM, DAYS, n))
        made = np.minimum(wanted, CAP_Q) * meets[:, :, i][:, :, None]
        claude += made.sum(axis=(1, 2)) * COST_PER_TRANSLATION

    fixed = np.full(N_SIM, FIXED_PER_MONTH)
    total = firestore + claude + fixed
    return {"Firestore": firestore, "Claude": claude, "Fixed": fixed, "Total": total,
            "w_h": w_h.ravel(), "S": s.ravel(), "lambda": lam.ravel()}


def report(r):
    total = r["Total"]
    mean, sd = total.mean(), total.std(ddof=1)
    half = 1.96 * sd / np.sqrt(N_SIM)
    p5, p50, p95 = np.percentile(total, [5, 50, 95])

    print(f"{len(CLASS_SIZES)} classes, {sum(CLASS_SIZES)} students, {N_SIM} simulated months\n")
    print(f"Average monthly cost:    ${mean:.2f}  (95% CI ${mean - half:.2f} to ${mean + half:.2f})")
    print(f"Typical range (5%-95%):  ${p5:.2f} to ${p95:.2f}   median ${p50:.2f}")
    print(f"Chance of going over ${BUDGET:.0f}: {100 * (total > BUDGET).mean():.1f}%\n")

    print("Average share of the bill:")
    for part in ["Firestore", "Claude", "Fixed"]:
        avg = r[part].mean()
        print(f"  {part:<10} ${avg:7.2f}  ({100 * avg / mean:4.1f}%)")

    # Which uncertain estimate moves the bill most: correlation with the total.
    print("\nHow strongly each estimate drives the cost (correlation with total):")
    for name in ["S", "w_h", "lambda"]:
        print(f"  {name:<7} {np.corrcoef(r[name], total)[0, 1]:+.2f}")


def plot(r, path="monte_carlo.png"):
    total = r["Total"]
    plt.figure(figsize=(7, 4))
    plt.hist(total, bins=50, color="#4C78A8", edgecolor="white")
    plt.axvline(total.mean(), color="black", linestyle="--", label=f"Average ${total.mean():.2f}")
    plt.axvline(BUDGET, color="#D62728", label=f"Budget ${BUDGET:.0f}")
    plt.xlabel("Monthly cost ($)")
    plt.ylabel("Simulated months")
    plt.title(f"Wordplay monthly cost, {sum(CLASS_SIZES)} students ({N_SIM} simulations)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    results = run(np.random.default_rng(SEED))
    report(results)
    plot(results)
