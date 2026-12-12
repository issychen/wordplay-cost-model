"""
The Cost of Wordplay: the model and solution of latestdraft.tex, in Python.

The monthly bill C(N, n) is a sum of terms price x (usage - allowance)_+ .
This file computes it four ways, one per step of Section 4 of the paper:

  Step 1  baseline: every gallery works H = 1.5 hours on the same 20 days,
          plus the gallery sizes at which each free allowance runs out
  Step 2  Monte Carlo (Algorithm 1): random active days, hours, translation
          requests and review submissions, averaged over m months
  Step 3  bisection on the daily translation cap q, with common random numbers
  Step 4  sensitivity: each input moved to 0.8x and 1.2x with the same seed

It also prints Table 2 (baseline bill by N and n), the user counts at which
the baseline reaches a budget, and the mixed-gallery-size improvement.

Run:  python3 monte_carlo.py
Writes monte_carlo.png, the distribution of simulated monthly bills.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Inputs(Money in US dollars, a month is 30 days)
# Change this according to the scenario you want to simulate. 
# The default values are from the paper.

@dataclass(frozen=True)
class Inputs:
    # User activity (estimates)
    p: float = 2 / 3          # chance a gallery is active on a day
    hours: tuple = (1, 2)     # hours it works when active, equally likely
    w_h: float = 2500         # writes per user-hour (720 of them are presence records)
    S: float = 300            # saves per user-hour, each read by the other n-1 members
    d_h: float = 1500         # deletes per user-hour
    # Independent users: signed in but not in a class, each alone in a gallery
    # of 1, so nobody else reads their saves. Their schedule is a guess.
    p_ind: float = 0.2        # chance an independent user is active on a day
    hours_ind: tuple = (0.5, 1)    # hours they work when active, equally likely
    # Translation (Claude Haiku)
    lam: float = 0.2          # mean chunks a user asks for in a day (negative binomial)
    r: float = 0.5            # negative binomial spread
    q: int = 5                # daily cap, chunks of 2,000 characters per user
    T_in: float = 1800        # Haiku input tokens per chunk
    T_out: float = 800        # Haiku output tokens per chunk
    # Review checks (Claude Opus)
    nu: float = 2 / 30        # review submissions per day
    first_request: float = 0.116   # $ for the first request of a submission
    next_request: float = 0.106    # $ for each further request
    strings: int = 40         # strings per submission, 40 per request
    # Cloud Functions, hosting, storage
    a: float = 15             # function calls per active user-day
    t: float = 10             # seconds per call
    m_b: float = 3            # MB downloaded per active user-day
    sigma: float = 10         # MB stored per user
    G0: float = 2             # GiB of database not tied to users
    # Fixed costs
    P: int = 2                # Firebase projects
    j: int = 8                # scheduled jobs per project
    beta_d: int = 7           # daily backups kept
    beta_w: int = 14          # weekly backups kept
    g_r: float = 1            # GiB of function images
    langs: int = 1            # new languages a month (developers' own Claude use)
    checks_per_user: float = 4.3   # App Check assessments per user a month


BASE = Inputs()
DAYS = 30
BASELINE_DAYS = 20
BASELINE_HOURS = 1.5


def pos(x):
    return np.maximum(x, 0)


def chunk_cost(x: Inputs):
    """C_chunk: Haiku at $0.10 / $0.50 per million input / output tokens."""
    return (0.10 * x.T_in + 0.50 * x.T_out) / 1e6


def firestore_day(W, R, D):
    """One day of Firestore: $0.09 / $0.03 / $0.01 per 100,000 past the free allowance."""
    return (0.09 * pos(W - 20_000) + 0.03 * pos(R - 50_000) + 0.01 * pos(D - 20_000)) / 1e5


def monthly_terms(x: Inputs, N, user_days, chunks, submissions, gb_per_day):
    """Every term of C except Firestore and translation, for one month.

    user_days   sum over days of M_t (users active that day)
    chunks      sum over days of Y_t (translation chunks served)
    submissions review submissions in the month
    gb_per_day  array of the 30 (or 20) daily download amounts b_t in GB
    """
    G = x.G0 + N * x.sigma / 1024 # database size, GiB
    c = x.a * user_days + chunks + submissions # function calls
    V, Z = 0.167 * x.t * c, 0.25 * x.t * c # vCPU-s, GiB-s
    A = x.checks_per_user * N # App Check assessments
    k = math.ceil(x.strings / 40) # requests per submission
    return {
        "check": submissions * (x.first_request + x.next_request * (k - 1)),
        "storage": 0.15 * max(G - 1, 0),
        "calls": 0.40 * max(c - 2e6, 0) / 1e6,
        "compute": 0.000024 * max(V - 180_000, 0) + 0.0000025 * max(Z - 360_000, 0),
        "hosting": float(np.sum(0.15 * pos(np.asarray(gb_per_day) - 0.36))),
        "auth": 0.0055 * max(min(N, 1e5) - 5e4, 0) + 0.0046 * max(N - 1e5, 0),
        "fixed": (0.10 * max(x.j * x.P - 3, 0) + 0.03 * (x.beta_d + x.beta_w) * G
                  + 0.15 * G + 0.10 * max(x.g_r - 0.5, 0)),
        "app_check": 0 if A <= 1e4 else (8 if A <= 1e5 else 8 + (A - 1e5) / 1000),
        "dev": 3 * x.langs,
    }


def gallery_sizes(N, n):
    """N users in N // n galleries of about n each (sizes differ by at most 1)."""
    K = max(N // min(n, N), 1)
    return np.array([len(g) for g in np.array_split(np.arange(N), K)])


# Step 1: baseline and thresholds
def mean_capped_negbin(lam, r, q):
    """E min(X, q) for X negative binomial with mean lam and spread r."""
    prob = r / (r + lam)
    pmf = [math.exp(math.lgamma(k + r) - math.lgamma(k + 1) - math.lgamma(r)
                    + r * math.log(prob) + k * math.log(1 - prob)) for k in range(q)]
    return sum(k * pk for k, pk in enumerate(pmf)) + q * (1 - sum(pmf))


def baseline(N, n, x: Inputs = BASE, independent=0):
    """Deterministic month for N class users in galleries of n, plus
    `independent` users not in a class: (bill, terms)."""
    return baseline_sizes(gallery_sizes(N, n) if N else [], x, independent)


def baseline_sizes(sizes, x: Inputs = BASE, independent=0):
    """Deterministic month: all galleries active on 20 days for 1.5 hours.

    Independent users instead work every day at their expected level:
    p_ind of them active, for the mean of hours_ind. With independent = 0
    this is exactly the paper's baseline.
    """
    sizes, H = np.asarray(sizes, dtype=float), BASELINE_HOURS
    N = int(sizes.sum())
    per_user = mean_capped_negbin(x.lam, x.r, x.q)      # E min(X, q)
    # Class galleries, on each of their 20 active days
    Yc = N * per_user
    Wc = (x.w_h * sizes * H).sum() + Yc
    Rc = (x.S * sizes * (sizes - 1) * H).sum() + Yc
    Dc = (x.d_h * sizes * H).sum()
    # Independent users, on each of the 30 days (no reads by others)
    Mi = independent * x.p_ind
    Hi = float(np.mean(x.hours_ind))
    Yi = Mi * per_user
    Wi, Ri, Di = x.w_h * Mi * Hi + Yi, Yi, x.d_h * Mi * Hi
    other_days = DAYS - BASELINE_DAYS
    terms = {"firestore": BASELINE_DAYS * firestore_day(Wc + Wi, Rc + Ri, Dc + Di)
                          + other_days * firestore_day(Wi, Ri, Di),
             "translate": (BASELINE_DAYS * Yc + DAYS * Yi) * chunk_cost(x)}
    gb = [(N + Mi) * x.m_b / 1024] * BASELINE_DAYS + [Mi * x.m_b / 1024] * other_days
    terms.update(monthly_terms(x, N + independent, BASELINE_DAYS * N + DAYS * Mi,
                               BASELINE_DAYS * Yc + DAYS * Yi, DAYS * x.nu, gb))
    return sum(terms.values()), terms


def thresholds(H, x: Inputs = BASE):
    """First gallery size n at which each daily free allowance is used up."""
    first = lambda f, limit: next(n for n in range(1, 10_000) if f(n) > limit)
    return (first(lambda n: x.w_h * n * H, 20_000),
            first(lambda n: x.S * n * (n - 1) * H, 50_000),
            first(lambda n: x.d_h * n * H, 20_000))



# Step 2: Monte Carlo simulation (algorithm 1)

def simulate(sizes, x: Inputs = BASE, m=300, seed=1, q=None, independent=0):
    """Monthly bills of m simulated months for galleries of the given sizes,
    plus `independent` users who are not in a class.

    Each independent user is active on their own (chance p_ind a day) for
    1 of hours_ind, and is a gallery of 1, so nobody reads their saves.

    Every random number is drawn the same way whatever the inputs, so runs
    with the same seed share their draws (common random numbers): changing
    q or p changes the bill, not the noise.
    """
    q = x.q if q is None else q
    sizes = np.asarray(sizes, dtype=int)
    N, K, I = int(sizes.sum()), len(sizes), independent
    owner = np.repeat(np.arange(K), sizes)               # gallery of each user
    rng = np.random.default_rng(seed)
    prob = x.r / (x.r + x.lam)
    bills = np.empty(m)
    for s in range(m):                                   # one simulated month
        active = rng.random((DAYS, K)) < x.p             # e_i
        H = rng.choice(x.hours, size=(DAYS, K)) * active # H_i, 0 when inactive
        wanted = rng.negative_binomial(x.r, prob, size=(DAYS, N))   # X_u
        subs = rng.poisson(x.nu, size=DAYS)              # review submissions
        Y = (np.minimum(wanted, q) * active[:, owner]).sum(axis=1)  # chunks a day
        M = (active * sizes).sum(axis=1)                 # users active a day
        W = (x.w_h * sizes * H).sum(axis=1) + Y
        R = (x.S * sizes * (sizes - 1) * H).sum(axis=1) + Y
        D = (x.d_h * sizes * H).sum(axis=1)
        if I:                                            # users not in a class
            on = rng.random((DAYS, I)) < x.p_ind
            hours = rng.choice(x.hours_ind, size=(DAYS, I)) * on
            asked = rng.negative_binomial(x.r, prob, size=(DAYS, I))
            Yi = (np.minimum(asked, q) * on).sum(axis=1)
            W = W + x.w_h * hours.sum(axis=1) + Yi
            R = R + Yi                                   # only their budget checks
            D = D + x.d_h * hours.sum(axis=1)
            Y, M = Y + Yi, M + on.sum(axis=1)
        terms = monthly_terms(x, N + I, M.sum(), Y.sum(), subs.sum(), M * x.m_b / 1024)
        bills[s] = (firestore_day(W, R, D).sum() + Y.sum() * chunk_cost(x)
                    + sum(terms.values()))
    return bills


def summarize(bills):
    mean = bills.mean()
    half = 1.96 * bills.std(ddof=1) / math.sqrt(len(bills))
    p10, p90 = np.percentile(bills, [10, 90])
    return mean, half, p10, p90


# Step 3: the daily cap, by bisection with common random numbers
def largest_cap(sizes, budget, x: Inputs = BASE, m=300, seed=1, q_max=40):
    """Largest q in {0..q_max} with simulated mean bill <= budget, or None."""
    bill = lambda q: simulate(sizes, x, m, seed, q).mean()
    tried = []
    if bill(q_max) <= budget:
        return q_max, [q_max]
    if bill(0) > budget:
        return None, [0]
    lo, hi = 0, q_max # bill(lo) <= B < bill(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        tried.append(mid)
        if bill(mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo, tried


def worst_case_per_account(q, x: Inputs = BASE):
    """One account at the cap every day: 30 q (C_chunk + one read and one write)."""
    return DAYS * q * (chunk_cost(x) + 1.2e-6)


def users_within_budget(n, budget, x: Inputs = BASE):
    """Largest N whose baseline bill is within the budget, for galleries of n."""
    lo, hi = 1, 1
    while baseline(hi, n, x)[0] <= budget:
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if baseline(mid, n, x)[0] <= budget else (lo, mid)
    return lo

# Step 4: sensitivity

SENSITIVITY = ["p", "S", "w_h", "d_h", "a", "t", "m_b", "sigma", "lam", "T_in", "T_out"]


def sensitivity(sizes, x: Inputs = BASE, m=300, seed=1):
    base = simulate(sizes, x, m, seed).mean()
    rows = []
    for name in SENSITIVITY:
        v = getattr(x, name)
        low = simulate(sizes, replace(x, **{name: 0.8 * v}), m, seed).mean() - base
        high = simulate(sizes, replace(x, **{name: 1.2 * v}), m, seed).mean() - base
        rows.append((name, low, high))
    return base, sorted(rows, key=lambda row: -max(abs(row[1]), abs(row[2])))


# Report
def main():
    N, n = 900, 30
    B = 164.50   # a budget between the q = 2 and q = 3 bills of these draws
    sizes = gallery_sizes(N, n)

    print("Step 1: baseline and thresholds")
    for H in (1, 2):
        w, r_, d = thresholds(H)
        print(f"  H = {H}: allowances used up at n = {w} (writes), {r_} (reads), {d} (deletes)")
    print(f"  one gallery of 30 for one hour: ${firestore_day(2500*30, 300*30*29, 1500*30):.4f} a day, "
          f"two hours: ${firestore_day(5000*30, 600*30*29, 3000*30):.4f}")
    total, terms = baseline(N, n)
    print(f"  baseline, {N} users in galleries of {n}: ${total:.2f}")
    for name, v in sorted(terms.items(), key=lambda kv: -kv[1]):
        if v >= 0.005:
            print(f"    {name:<10} ${v:8.2f}  {100 * v / total:4.1f}%")

    print("\nTable 2: baseline bill by users N and gallery size n")
    print(f"  {'N':>7} {'n=10':>11} {'n=30':>11} {'n=100':>11} {'one gallery':>14}")
    for NN in (30, 300, 1000, 3000, 10_000, 30_000):
        row = [baseline(NN, g)[0] for g in (10, 30, 100, NN)]
        print(f"  {NN:>7,} " + " ".join(f"{v:>11,.2f}" for v in row[:3]) + f" {row[3]:>14,.2f}")

    print("\nStep 2: Monte Carlo (Algorithm 1), m = 300 months")
    bills = simulate(sizes)
    mean, half, p10, p90 = summarize(bills)
    print(f"  {N} users in galleries of {n}: ${mean:.2f} +/- {half:.2f} "
          f"(10th to 90th percentile ${p10:.2f} to ${p90:.2f}), baseline ${total:.2f}")

    print("\nStep 3: daily translation cap")
    for q in (0, 1, 2, 3, 5):
        print(f"  q = {q}: expected bill ${simulate(sizes, q=q).mean():.2f}")
    q_best, tried = largest_cap(sizes, B)
    print(f"  bisection for B = ${B:.2f} tries q = {tried}, returns q = {q_best}")
    print(f"  worst case per account at q = 5: ${worst_case_per_account(5):.3f} a month")
    for g in (30, 10, 100, 10 ** 9):
        label = "one gallery" if g == 10 ** 9 else f"galleries of {g}"
        print(f"  $200 a month is reached at {users_within_budget(g, 200):,} users with {label}")

    print("\nStep 4: sensitivity, each input at 0.8x and 1.2x (same seed)")
    base, rows = sensitivity(sizes)
    print(f"  base ${base:.2f}")
    for name, low, high in rows:
        print(f"  {name:<6} {low:+8.2f} {high:+8.2f}")

    print("\nImprovement: galleries of different sizes, 900 users (baseline)")
    for label, mix in (("30 x 30", [30] * 30), ("45 x 10 + 9 x 50", [10] * 45 + [50] * 9),
                       ("300 each in 10, 30, 100", [10] * 30 + [30] * 10 + [100] * 3)):
        mix = np.array(mix)
        pairs = int((mix * (mix - 1)).sum())
        print(f"  {label:<24} sum n_i(n_i-1) = {pairs:>6,}  bill ${baseline_sizes(mix)[0]:.2f}")

    print(f"\nUsers not in a class (active {BASE.p_ind:.0%} of days for "
          f"{' or '.join(str(h) for h in BASE.hours_ind)} h; these are guesses)")
    print(f"  {'class':>6} {'independent':>12} {'baseline':>10} {'simulated':>10} {'per extra indep. user':>22}")
    base_sim = None
    for I in (0, 300, 900, 3000):
        b = baseline(N, n, independent=I)[0]
        sim = simulate(sizes, independent=I).mean()
        base_sim = sim if I == 0 else base_sim
        extra = f"${(sim - base_sim) / I:.3f}" if I else ""
        print(f"  {N:>6} {I:>12,} {b:>10.2f} {sim:>10.2f} {extra:>22}")
    alone = simulate([], independent=N).mean()
    print(f"  {N} independent users and no classes: ${alone:.2f} a month, "
          f"against ${base_sim:.2f} for {N} users in galleries of {n}")

    plot(bills, mean, f"{N} users in galleries of {n}")



def plot(bills, mean, label, path="monte_carlo.png"):
    plt.figure(figsize=(7, 4))
    plt.hist(bills, bins=40, color="#4B2E83", edgecolor="white")
    plt.axvline(mean, color="#85754D", linestyle="--", linewidth=2, label=f"mean ${mean:.2f}")
    plt.xlabel("Monthly bill ($)")
    plt.ylabel("Simulated months")
    plt.title(f"Wordplay monthly bill, {label} ({len(bills)} months)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
