"""Audit loops whose truth is known: does the audit find the changes that never worked?

A keep-if-better loop (one run per edit) works on the scores of real training runs in results/pools.npz:
35 edits that do nothing, three that help, two that harm, in random order. Each kept change is then audited
with fresh runs. The true effect of a change is the difference between two pool means, or exactly 0.
Writes results/audit_known.json.
"""
import json
from pathlib import Path

import numpy as np
from evaluate import Trained

from noopgate.audit import HELD, NOT_HELD, UNCLEAR, judge

LOOPS = 2000


def finished_loop(source):
    """The kept versions of one keep-if-better loop, with the score the loop logged for each."""
    version = source.baseline
    kept = [(version, source.draw(version), None)]
    for i in source.rng.permutation(len(source.mixed)):
        edit = source.mixed[i]
        new = source.apply(version, edit)
        score = source.draw(new)
        if score > kept[-1][1]:
            version = new
            kept.append((version, score, edit))
    return kept


def run(seeds):
    source = Trained(np.random.default_rng([20261231, seeds]))
    kinds = {k: {HELD: 0, NOT_HELD: 0, UNCLEAR: 0} for k in ("no effect", "helps", "harms")}
    claimed, measured, true, false_loops, loops = [], [], [], 0, 0
    for _ in range(LOOPS):
        kept = finished_loop(source)
        if len(kept) < 2:
            continue
        loops += 1
        fresh = np.array([[source.draw(v) for _ in range(seeds)] for v, _, _ in kept])
        out = judge([{"gains": fresh[i] - fresh[i - 1], "claimed": kept[i][1] - kept[i - 1][1]} for i in range(1, len(kept))])
        wrong = False
        for i, r in enumerate(out, 1):
            change = 0.0 if kept[i][2] is None else source.gain(kept[i][0]) - source.gain(kept[i - 1][0])
            kinds["no effect" if change == 0 else "helps" if change > 0 else "harms"][r["verdict"]] += 1
            wrong |= r["verdict"] == HELD and change <= 0
        false_loops += wrong
        claimed.append(kept[-1][1] - kept[0][1])
        measured.append(fresh[-1].mean() - fresh[0].mean())
        true.append(source.gain(kept[-1][0]))
    mean = lambda x: float(np.mean(x)) / source.unit
    return {"seeds": seeds, "loops": loops, "verdicts": kinds, "loops_with_a_wrong_held_up": false_loops / loops,
            "claimed_gain": mean(claimed), "measured_gain": mean(measured), "true_gain": mean(true)}


if __name__ == "__main__":
    table = [run(seeds) for seeds in (5, 10, 20)]
    for r in table:
        print(json.dumps(r))
    (Path(__file__).parent / "results" / "audit_known.json").write_text(json.dumps(table, indent=1) + "\n")
