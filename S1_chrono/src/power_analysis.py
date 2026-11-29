"""power_analysis.py - sample-size rule of the pre-registration (Level 2).

Input: the pilot runs (split diag, run ids pilot_<cond>_<seed>), which are
DISCARDED from all results. Per field f the interaction contrast on the
primary outcome is
    I_f = E_progress(D) - E_progress(C) - E_progress(B) + E_progress(A).
Rule (docs/preregistration.md):
    SESOI  = 2 % of the mean E_progress of condition A (pilot)
    n_sup  = smallest n with >= 80 % power of the two-sided one-sample t test
             (alpha 0.05) of mean(I_f) = 0 when the true mean is SESOI
    n_tost = smallest n with >= 80 % power of the TOST equivalence test with
             bounds +-SESOI (alpha 0.05 per one-sided test, i.e. 90 % CI)
             when the true mean is 0
    n      = min(80, max(30, n_sup, n_tost))
with SD = pilot standard deviation of I_f (n - 1 in the denominator).
Power is computed with the noncentral t distribution; for TOST the usual
approximation  power = P(T_upper < -t_crit) - P(T_lower < t_crit),
T_lower ~ nct(df, +SESOI sqrt(n) / SD), T_upper ~ nct(df, -SESOI sqrt(n) / SD).

Usage:  python src/power_analysis.py        (prints; fills nothing in)
"""

import json
import math
import sys

import numpy as np
from scipy import stats

ALPHA, POWER, N_MIN, N_CAP, SESOI_FRACTION, N_SEARCH_MAX = 0.05, 0.80, 30, 80, 0.02, 100000
CONDS = ("A", "B", "C", "D")


def power_ttest(n, sd, effect, alpha=ALPHA):
    df, nc = n - 1, effect * math.sqrt(n) / sd
    tc = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def power_tost(n, sd, bound, alpha=ALPHA):
    df, nc = n - 1, bound * math.sqrt(n) / sd
    tc = stats.t.ppf(1 - alpha, df)
    return max(0.0, float(stats.nct.cdf(-tc, df, -nc) - stats.nct.cdf(tc, df, nc)))


def smallest_n(power_fn, sd, effect):
    for n in range(2, N_SEARCH_MAX + 1):
        if power_fn(n, sd, effect) >= POWER:
            return n
    return None                                   # not reachable within the search limit


def sample_size(sd, sesoi):
    n_sup, n_tost = smallest_n(power_ttest, sd, sesoi), smallest_n(power_tost, sd, sesoi)
    big = N_SEARCH_MAX + 1
    n = min(N_CAP, max(N_MIN, n_sup or big, n_tost or big))
    return {"n_sup": n_sup, "n_tost": n_tost, "n": n,
            "power_sup_at_n": power_ttest(n, sd, sesoi), "power_tost_at_n": power_tost(n, sd, sesoi)}


def load_pilot(prefix="pilot_"):
    from logger import SPLIT_DIRS
    out = {}
    for p in sorted(SPLIT_DIRS["diag"].glob(prefix + "*.json")):
        m = json.load(open(p))
        if "outcome" in m:
            out.setdefault(int(m["seed"]), {})[m["condition"]] = m
    return out


def main():
    runs = load_pilot()
    fields = {s: r for s, r in runs.items() if all(c in r for c in CONDS)}
    if len(fields) < 2:
        print(f"power_analysis: {len(fields)} complete pilot fields found - nothing to compute")
        return 1
    e = {s: {c: r[c]["outcome"]["E_progress"] for c in CONDS} for s, r in fields.items()}
    i_f = np.array([v["D"] - v["C"] - v["B"] + v["A"] for v in e.values()])
    mean_a = float(np.mean([v["A"] for v in e.values()]))
    sesoi, sd = SESOI_FRACTION * mean_a, float(np.std(i_f, ddof=1))
    print(f"POWER ANALYSIS (pilot, {len(fields)} fields, seeds {min(fields)}-{max(fields)}; pilot runs are "
          f"DISCARDED from all results)")
    print("  per-field contrast I_f = D - C - B + A on E_progress [J/m]: "
          + ", ".join(f"{s}: {v:+.3f}" for s, v in zip(e, i_f)))
    print(f"  mean I_f = {i_f.mean():+.3f} J/m, SD = {sd:.3f} J/m (n - 1)")
    print(f"  mean E_progress of A = {mean_a:.3f} J/m -> SESOI = {100 * SESOI_FRACTION:g} % = {sesoi:.3f} J/m; "
          f"SD / SESOI = {sd / sesoi:.2f}")
    r = sample_size(sd, sesoi)
    print(f"  n_sup (80 % power, two-sided t test, alpha {ALPHA}, true mean = SESOI) = {r['n_sup']}")
    print(f"  n_tost (80 % power, TOST with +-SESOI, alpha {ALPHA} one-sided, true mean = 0) = {r['n_tost']}")
    print(f"  rule: n = min({N_CAP}, max({N_MIN}, n_sup, n_tost)) = {r['n']}"
          + ("   (CAPPED at 80)" if max(r["n_sup"] or 10**9, r["n_tost"] or 10**9) > N_CAP else ""))
    print(f"  power at n = {r['n']}: t test {r['power_sup_at_n']:.3f}, TOST {r['power_tost_at_n']:.3f}")
    print("  (computed value only: the placeholder in docs/preregistration.md is NOT filled by this script)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
