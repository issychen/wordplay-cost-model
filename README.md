# The Cost of Wordplay

A mathematical model of what it costs to keep [Wordplay](https://wordplay.dev), a free educational programming platform, running each month. Wordplay's owner pays for Google Firebase (database, sign-in, servers, hosting) and Anthropic's Claude (translation and review). This project predicts that bill from the number of users and how they share work.

**Paper:** [`latestdraft.pdf`](latestdraft.pdf) (source: [`latestdraft.tex`](latestdraft.tex)), by Issy Chen and Siran Luo, Math 381, University of Washington, December 2026.

## The paper in brief

The paper (13 pages) asks four questions and answers each with one tool:

| Question | Short answer | Tool |
|---|---|---|
| 1. What does Wordplay cost per month as users grow? | About $0.19 per user, mostly database reads, writes and deletes | Baseline month |
| 2. How does the way users are grouped change it? | Grouping matters more than how many users there are | Baseline for different gallery sizes |
| 3. How large a daily translation cap fits a budget? | A cap hardly changes the average bill but limits the worst case | Monte Carlo + bisection |
| 4. How wrong could the answer be? | How often classes meet is the biggest unknown (±$32 of $165) | ±20% sensitivity analysis |

Sections: Background, Simplifications, Mathematical model (inputs, usage, cost terms, the cost function), Solution (Steps 1–4, with Algorithm 1 for the simulation), Results (with tables for the bill, the cap and sensitivity), Improvements (uneven gallery sizes, users not in a class), Conclusions, AI statement and References.

## Main findings

- With 900 users in class galleries of 30, the bill is about **$165 a month**. At 9,000 users it's about **$1,669**, roughly **$0.19 per user**.
- **81%** of the bill is Firestore reads, writes and deletes. Claude is under 2%.
- **Gallery size drives the cost.** Each save is read by the other *n* − 1 members of a gallery, so reads grow with *n*(*n* − 1). The same 900 users cost $117 a month in galleries of 10 and $2,280 in one shared gallery.
- With a **$200 a month** budget, galleries of 30 support about 1,085 users, and one shared gallery supports 253.
- A daily translation cap of 5 chunks per user keeps the worst case under **$0.09 per account a month**.
- **Users not in a class** (signed in, working alone) add only about **$0.03 a month** each, because nobody else reads their work.

## The model

The monthly bill *C*(*N*, *n*) is a sum of terms of the form *price × (usage − free allowance)₊*. *N* is the number of users and *n* the number of people per gallery. It is solved in four steps:

1. **Baseline:** one fixed month, plus the gallery sizes where each free allowance runs out.
2. **Monte Carlo simulation:** 300 random months of active days, hours and translation requests. Free allowances make the bill convex, so by Jensen's inequality the bill at average usage underestimates the average bill.
3. **Bisection** with common random numbers: the largest daily translation cap that keeps the bill under a budget.
4. **Sensitivity:** each input moved ±20% with the same random seed.

## Running the code

Requires Python 3 with `numpy` and `matplotlib`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
python monte_carlo.py
```

It takes about 12 seconds. It prints every number in the paper's Results section (Table 2, the simulation, the cap, sensitivity, mixed gallery sizes and users not in a class) and saves `monte_carlo.png`, a histogram of the simulated monthly bills.

### Trying your own inputs

All inputs from Table 1 of the paper are in the `Inputs` class at the top of `monte_carlo.py`. Change a default there, or call the functions directly:

```python
from monte_carlo import *
from dataclasses import replace

baseline(5000, 20)[0]                                        # 5,000 users in galleries of 20
simulate(gallery_sizes(900, 30), independent=300).mean()     # plus 300 users not in a class
mine = replace(BASE, p=0.5, S=200)                           # your own activity guesses
simulate(gallery_sizes(900, 30), mine).mean()
largest_cap(gallery_sizes(900, 30), 170, mine)               # largest cap under a $170 budget
```

## Files

| File | What it is |
|---|---|
| `latestdraft.tex`, `latestdraft.pdf` | The paper |
| `monte_carlo.py` | The model and all four solution steps |
| `figures/` | Screenshots of wordplay.dev used in the paper |
| `main.tex`, `draft.tex`, `projectdraft.tex` | Earlier drafts and the original cost-formula notes |
| `simulation.py` | An early, simpler simulation, kept for history |

## Data sources

Prices were read from [Firebase pricing](https://firebase.google.com/pricing), [Firestore pricing](https://cloud.google.com/firestore/pricing) and [Claude API pricing](https://www.anthropic.com/pricing) on 2 December 2026. Usage facts, such as presence writes every 5 seconds and the 10,000-character daily translation limit, come from the [Wordplay source code](https://github.com/wordplaydev/wordplay). User activity rates are estimates; the sensitivity analysis shows how much they matter.

## Acknowledgments

Thanks to Prof. Amy Ko for answering our questions about Wordplay, and to Prof. Billey for guidance.
