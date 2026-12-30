"""Feed the same kinds of edits to every rule and count what happens. See ANALYSIS_PLAN.md.

    python bench/evaluate.py simulated    # normal noise with SD 1, effects known exactly
    python bench/evaluate.py trained      # scores drawn from the real training runs in results/pools.npz
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from rules import rules

from noopgate import Gate

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONFIRM = Gate((10,), 0.05, give_up=1.0)  # the sealed check, the same for every rule


class Simulated:
    """A version is its true gain over the baseline, in SDs. Edits add up."""

    baseline = 0.0
    single = {f"{g:g}": g for g in (0, 0.25, 0.5, 1, 1.5, 2)}
    mixed = [0.5, 0.5, 1, 1, 2, -0.5, -0.5, -1, -1, -2] + [0] * 40

    def __init__(self, rng):
        self.rng = rng

    def draw(self, version, sealed=False):
        return self.rng.normal(version, 1.0)

    def apply(self, version, edit):
        return version + edit

    def gain(self, version, sealed=False):
        return version

    unit = 1.0


class Trained:
    """A version is a string of five on/off flags. Its true score is the mean of its pool."""

    baseline = "00000"
    single = {"no effect": None, "momentum": 0, "wider": 1, "longer": 2, "lower rate": 3, "bigger batch": 4}
    mixed = [0, 1, 2, 3, 4] + [None] * 35
    pools = None

    def __init__(self, rng):
        self.rng = rng
        if Trained.pools is None:
            with np.load(RESULTS / "pools.npz") as f:
                Trained.pools = {k: f[k] for k in f.files}
            Trained.means = {k: v.mean(0) for k, v in Trained.pools.items()}
        self.unit = float(self.pools[self.baseline][:, 0].std(ddof=1))

    def draw(self, version, sealed=False):
        pool = self.pools[version]
        return float(pool[self.rng.integers(len(pool)), int(sealed)])

    def apply(self, version, edit):
        return version if edit is None else version[:edit] + "1" + version[edit + 1:]

    def gain(self, version, sealed=False):
        return float(self.means[version][int(sealed)] - self.means[self.baseline][int(sealed)])


def loop(source, make, edits, confirm=True):
    """Run one whole loop. Gains are in SDs of the unchanged code."""
    rule, runs, version = make(), 0, source.baseline

    def draw(v):
        nonlocal runs
        runs += 1
        return source.draw(v)

    rule.start(draw, version)
    setup, out = runs, {"noop_kept": 0, "good_kept": 0, "harmful_kept": 0}
    for edit in edits:
        new = source.apply(version, edit)
        kept = rule.offer(draw, version, new)
        change = 0.0 if new == version else source.gain(new) - source.gain(version)
        if kept:
            out["noop_kept" if change == 0 else "good_kept" if change > 0 else "harmful_kept"] += 1
            version = new
    kept_any = out["noop_kept"] + out["good_kept"] + out["harmful_kept"] > 0
    out |= {"any_noop_kept": out["noop_kept"] > 0, "setup_runs": setup, "runs": runs - setup,
            "reported_gain": rule.reported() / source.unit, "true_gain": source.gain(version) / source.unit}
    if confirm:
        verdict = None
        if kept_any:  # nothing kept: no claim, and the sealed test stays closed
            verdict, _, _ = CONFIRM.decide(lambda: source.draw(version, True), lambda: source.draw(source.baseline, True))
        claimed = verdict is not None and verdict.action == "keep"
        out |= {"claimed": claimed, "false_claim": claimed and source.gain(version, True) <= 0}
    return out


def shard(job):
    kind, name, setting, repeats, seed = job
    source = {"simulated": Simulated, "trained": Trained}[kind](np.random.default_rng(seed))
    length = {"noop loop": 50, "mixed loop": len(source.mixed)}.get(setting, 50)
    make, rows = rules(length)[name], []
    for _ in range(repeats):
        if setting == "noop loop":
            edits = [0 if kind == "simulated" else None] * 50
        elif setting == "mixed loop":
            edits = [source.mixed[i] for i in source.rng.permutation(len(source.mixed))]
        else:
            edits = [source.single[setting]]
        rows.append(loop(source, make, edits, confirm=setting.endswith("loop")))
    # Sums and sums of squares are enough for means and standard errors.
    return (name, setting), {k: (float(sum(r[k] for r in rows)), float(sum(r[k] ** 2 for r in rows))) for k in rows[0]}, repeats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["simulated", "trained"])
    parser.add_argument("--decisions", type=int, default=20_000)
    parser.add_argument("--loops", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = {"simulated": Simulated, "trained": Trained}[args.kind]
    jobs, shards = [], 20
    for name in rules(50):
        for setting in [*source.single, "noop loop", "mixed loop"]:
            repeats = (args.loops if setting.endswith("loop") else args.decisions) // shards
            jobs += [(args.kind, name, setting, repeats) for _ in range(shards)]
    seeds = np.random.SeedSequence([args.seed, args.kind == "trained"]).spawn(len(jobs))
    totals = {}
    with Pool(args.workers) as pool:
        for key, sums, count in pool.imap_unordered(shard, [(*j, s) for j, s in zip(jobs, seeds)], chunksize=1):
            entry = totals.setdefault(key, {"count": 0, "sums": {}})
            entry["count"] += count
            for k, (a, b) in sums.items():
                x, y = entry["sums"].get(k, (0.0, 0.0))
                entry["sums"][k] = (x + a, y + b)
    table = {}
    for name in rules(50):
        for setting in [*source.single, "noop loop", "mixed loop"]:
            n, sums = totals[name, setting]["count"], totals[name, setting]["sums"]
            table.setdefault(setting, {})[name] = {"count": n} | {
                k: {"mean": a / n, "se": (max(0.0, b / n - (a / n) ** 2) / n) ** 0.5} for k, (a, b) in sums.items()}
    result = {"kind": args.kind, "seed": args.seed, "table": table}
    if args.kind == "trained":
        s = Trained(np.random.default_rng(0))
        result["pools"] = {k: {"val_mean": float(v[:, 0].mean()), "val_sd": float(v[:, 0].std(ddof=1)),
                               "test_mean": float(v[:, 1].mean()), "test_sd": float(v[:, 1].std(ddof=1)),
                               "gain_in_sd": s.gain(k) / s.unit, "runs": len(v)} for k, v in s.pools.items()}
    path = args.out or RESULTS / f"{args.kind}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    print("saved", path)
