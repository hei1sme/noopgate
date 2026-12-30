"""Run our own keep-if-better loops on three small tasks, then audit every change they kept. See audits/PLAN.md.

    python bench/own_loops.py digits     # or: table, text (needs PyTorch)

Every loop has one fixed training seed, like most public loops: each edit is trained once with that seed and
kept if the score beats the best so far. The audit gives every kept version the same new seeds.
Writes results/own_<task>.json with every score.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

from own_tasks import TASKS

import numpy as np

AUDIT_SEEDS = range(5000, 5010)      # what the audit sees
TRUTH_SEEDS = range(20_000, 20_100)  # many more runs, to know (almost) the truth afterwards; cheap tasks only


def run(job):
    task, settings, seed = job
    return TASKS[task]["score"](settings, seed)


def loop(task, number, order):
    """One finished loop: the kept versions, oldest first."""
    spec = TASKS[task]
    settings = dict(spec["start"])
    best = run((task, settings, number))
    kept, tried = [{"note": "start", "settings": settings, "logged": best}], [["start", best]]
    for i in order:
        note, change = spec["edits"][i]
        candidate = {**settings, **change}
        score = run((task, candidate, number))
        tried.append([note, score])
        if score > best:
            best, settings = score, candidate
            kept.append({"note": note, "settings": settings, "logged": score})
    return {"loop": number, "tried": tried, "kept": kept}


def loop_job(job):
    return loop(*job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=list(TASKS))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    started, spec = time.time(), TASKS[args.task]
    rng = np.random.default_rng(20261230)
    orders = [(args.task, n, rng.permutation(len(spec["edits"])).tolist()) for n in range(spec["loops"])]
    seeds = list(AUDIT_SEEDS) + (list(TRUTH_SEEDS) if args.task != "text" else [])
    workers = 1 if args.task == "text" else args.workers
    with get_context("spawn").Pool(workers) as pool:
        loops = pool.map(loop_job, orders, chunksize=1)
        print(f"{len(loops)} loops done, {time.time() - started:.0f} s", flush=True)
        versions = [v for l in loops for v in l["kept"]]
        jobs = [(args.task, v["settings"], s) for v in versions for s in seeds]
        scores = pool.map(run, jobs, chunksize=1 if args.task == "text" else 20)
    for i, v in enumerate(versions):
        mine = scores[i * len(seeds):(i + 1) * len(seeds)]
        v["audit"], v["truth"] = mine[:len(AUDIT_SEEDS)], mine[len(AUDIT_SEEDS):]
    out = {"task": args.task, "wall_seconds": round(time.time() - started), "loops": loops}
    path = Path(__file__).parent / "results" / f"own_{args.task}.json"
    path.write_text(json.dumps(out) + "\n")
    print("saved", path, f"{len(versions)} versions, {len(jobs)} audit runs, {out['wall_seconds']} s")
