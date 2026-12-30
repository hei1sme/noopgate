"""How often are the audit's verdicts wrong when the truth is known? Simulated loops of 10 kept changes.

Noise: one score has SD 1. `shared` is the part of the noise that both versions of a pair have in common
because they use the same seed. Every change claims a gain of 1 SD. Writes results/verdicts.json.
"""
import json
from pathlib import Path

import numpy as np

from noopgate.audit import HELD, NOT_HELD, UNCLEAR, judge

LOOPS, CHANGES, CLAIM = 2000, 10, 1.0


def loops(rng, gains, seeds, shared):
    """Fraction of changes per verdict, and the share of loops with at least one wrong verdict of each kind."""
    counts, any_held, any_not = {HELD: 0, NOT_HELD: 0, UNCLEAR: 0}, 0, 0
    truth = np.concatenate([[0.0], np.cumsum(gains)])
    for _ in range(LOOPS):
        scores = truth + shared**0.5 * rng.normal(size=(seeds, 1)) + (1 - shared) ** 0.5 * rng.normal(size=(seeds, len(truth)))
        out = judge([{"gains": g, "claimed": CLAIM} for g in np.diff(scores, axis=1).T])
        for r in out:
            counts[r["verdict"]] += 1
        any_held += any(r["verdict"] == HELD and g <= 0 for r, g in zip(out, gains))
        any_not += any(r["verdict"] == NOT_HELD and g >= CLAIM / 2 for r, g in zip(out, gains))
    n = LOOPS * CHANGES
    return {**{k: v / n for k, v in counts.items()}, "loops_wrong_held": any_held / LOOPS, "loops_wrong_not_held": any_not / LOOPS}


if __name__ == "__main__":
    rng, table = np.random.default_rng(20261231), []
    for shared in (0.0, 0.8):
        for seeds in (5, 10, 20):
            for gain in (0.0, 0.25, 0.5, 1.0, 2.0):
                table.append({"shared": shared, "seeds": seeds, "gain": gain, **loops(rng, [gain] * CHANGES, seeds, shared)})
                r = table[-1]
                print(f"shared {shared} seeds {seeds:2} true gain {gain:4}: held {r[HELD]:.3f}  not held {r[NOT_HELD]:.3f}  "
                      f"unclear {r[UNCLEAR]:.3f}  any wrong held {r['loops_wrong_held']:.3f}  any wrong not {r['loops_wrong_not_held']:.3f}")
    path = Path(__file__).parent / "results" / "verdicts.json"
    path.write_text(json.dumps(table, indent=1) + "\n")
