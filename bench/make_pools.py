"""Train the digits network many times for every combination of five edits, and save the scores.

One pool per combination: 32 pools x 1,500 seeds = 48,000 training runs, CPU only.
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples" / "digits"))
import train

EDITS = {  # three meant to help, two meant to harm; chosen on seeds 900000+, which are not used here
    "momentum": {"momentum": 0.2},
    "wider": {"hidden": 32},
    "longer": {"epochs": 20},
    "lower rate": {"learning_rate": 0.3},
    "bigger batch": {"batch": 100},
}
DATA = train.load_data()


def one(job):
    settings, seed = job
    weights = train.train(seed, DATA, {**train.SETTINGS, **settings})
    return train.accuracy(weights, *DATA["val"]), train.accuracy(weights, *DATA["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    started, pools = time.time(), {}
    with Pool(args.workers) as pool:
        for number, on in enumerate(itertools.product([0, 1], repeat=len(EDITS))):
            settings = {k: v for flag, edit in zip(on, EDITS.values()) if flag for k, v in edit.items()}
            seeds = range(number * 10_000, number * 10_000 + args.runs)  # no seed is shared between pools
            pools["".join(map(str, on))] = np.array(pool.map(one, [(settings, s) for s in seeds], chunksize=25))
            print(number + 1, "/ 32", flush=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "pools.npz", **pools)
    about = {"runs_per_pool": args.runs, "edits": EDITS, "baseline": train.SETTINGS, "numpy": np.__version__,
             "workers": args.workers, "wall_seconds": round(time.time() - started)}
    (out / "pools.json").write_text(json.dumps(about, indent=2) + "\n")
