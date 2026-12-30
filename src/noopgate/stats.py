"""The statistics. In this file a higher score is always better."""
import math

import numpy as np
from scipy import special, stats


def welch_p(candidate, incumbent):
    """One-sided Welch t-test: how often would noise alone make the candidate look this much better?

    A small value means "hard to explain by luck". Welch's version allows the two groups to have
    different spreads, and it estimates both spreads from the runs themselves.
    """
    c, i = np.asarray(candidate, float), np.asarray(incumbent, float)
    n, m = len(c), len(i)
    if n < 2 or m < 2:
        raise ValueError("need at least 2 runs of each version; one run cannot show its own noise")
    if not (np.isfinite(c).all() and np.isfinite(i).all()):
        raise ValueError("scores must be finite numbers")
    difference = c.mean() - i.mean()
    vc, vi = c.var(ddof=1) / n, i.var(ddof=1) / m
    if vc + vi <= 1e-24 * max(1.0, abs(i.mean())) ** 2:
        # Every run of a version gave the same score, so there is no spread to divide by. Fall back to
        # counting: if labels were random, a perfect split has probability 1 / (n + m choose n).
        return 1 / math.comb(n + m, n) if difference > 0 and c.min() > i.max() else 1.0
    t = difference / math.sqrt(vc + vi)
    df = (vc + vi) ** 2 / (vc**2 / (n - 1) + vi**2 / (m - 1))
    return float(special.stdtr(df, -t))


def detectable_gain(sd, runs, alpha, power=0.8):
    """Smallest true gain that `runs` runs per version detect with probability `power`.

    Assumes roughly normal noise with the same spread in both versions. For planning only.
    """
    df = 2 * runs - 2
    critical = stats.t.ppf(1 - alpha, df)
    low, high = 0.0, 100.0
    for _ in range(60):  # bisection on the gain, measured in standard deviations
        gain = (low + high) / 2
        if special.nctdtr(df, gain * math.sqrt(runs / 2), critical) > 1 - power:
            low = gain
        else:
            high = gain
    return high * sd


def noise_report(scores, looks=(5, 10), alpha=0.05):
    """Summarise repeated runs of the SAME code: the noise floor.

    The result is for planning. It is never used as a threshold, because a spread estimated from a few
    runs is often too small, and a threshold built on it would let noise through.
    """
    x = np.asarray(scores, float)
    if len(x) < 3:
        raise ValueError("need at least 3 runs to describe noise; 10 or more is better")
    n, sd = len(x), float(x.std(ddof=1))
    low, high = (sd * math.sqrt((n - 1) / stats.chi2.ppf(q, n - 1)) for q in (0.975, 0.025))
    pairs = np.abs(x[:, None] - x[None, :])[np.triu_indices(n, 1)]
    return {
        "runs": n,
        "mean": float(x.mean()),
        "sd": sd,
        "sd_low": low,  # 95% interval for the true spread, assuming normal noise
        "sd_high": high,
        "largest_gap": float(pairs.max()),  # identical code, yet two runs differed by this much
        "detectable": {k: detectable_gain(sd, k, alpha / len(looks)) for k in looks},
    }
