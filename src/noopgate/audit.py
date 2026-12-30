"""Check a loop that has already finished: does each kept change still help when it is run again?

The input is an audit.toml that names a git repository and its kept versions, oldest first. Every version
runs with the same new seeds. Two neighbours are compared seed by seed, so the change is tested on top of
the code it was really added to. The audited repository is only read.
"""
import csv
import hashlib
import io
import json
import math
import re
import shlex
import subprocess
import tarfile
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import special

HELD, NOT_HELD, UNCLEAR = "held up", "did not hold up", "not enough evidence"
DEFAULTS = {"direction": "max", "seeds": 10, "first_seed": 5000, "alpha": 0.05, "timeout": 3600, "workers": 1,
            "seed_edits": [], "original_seed": None, "score_pattern": None}
REQUIRED = {"repo", "files", "command", "metric", "version"}


class AuditError(Exception):
    pass


# ---- statistics: gains are "after minus before", turned so that positive is better ----------------------


def paired_p(gains, at_least=0.0):
    """One-sided paired t-test. Small p: the true gain is hard to explain if it were `at_least` or less."""
    d = np.asarray(gains, float) - at_least
    n, sd = len(d), d.std(ddof=1)
    if sd <= 1e-12 * max(1.0, abs(d.mean())):  # the seed changes nothing: count signs instead
        return 0.5**n if d.mean() > 1e-12 else 1.0
    return float(special.stdtr(n - 1, -d.mean() / (sd / math.sqrt(n))))


def interval(gains, level=0.95):
    """Mean gain and its two-sided confidence interval."""
    d = np.asarray(gains, float)
    half = special.stdtrit(len(d) - 1, (1 + level) / 2) * d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def holm(p_values, alpha):
    """Holm's correction: which of these tests pass, if the chance of ANY false pass must stay below alpha?"""
    order, passed = np.argsort(p_values), [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        passed[i] = True
    return passed


def judge(changes, alpha=0.05):
    """Add a verdict to each change of one loop. A change holds `gains` (one per seed) and `claimed`.

    held up:             the gain is above zero.
    did not hold up:     not shown above zero, AND shown to be below half of what was claimed.
    not enough evidence: neither. This is not proof that the change does nothing.
    """
    better = holm([paired_p(c["gains"]) for c in changes], alpha)
    # "Below half the claim" is the same test with the signs turned around.
    small = holm([paired_p([-g for g in c["gains"]], -c["claimed"] / 2) if c["claimed"] > 0 else 1.0
                  for c in changes], alpha)
    out = []
    for c, b, s in zip(changes, better, small):
        mean, low, high = interval(c["gains"])
        out.append({**c, "verdict": HELD if b else NOT_HELD if s else UNCLEAR, "gain": mean, "low": low, "high": high,
                    "p": paired_p(c["gains"]), "below_half_claim": s, "seeds_better": sum(g > 0 for g in c["gains"])})
    return out


# ---- running --------------------------------------------------------------------------------------------


class Audit:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        path = self.folder / "audit.toml"
        if not path.exists():
            raise AuditError(f"no audit.toml in {self.folder}")
        raw = path.read_bytes()
        given = tomllib.loads(raw.decode())
        if missing := REQUIRED - given.keys():
            raise AuditError(f"audit.toml is missing: {', '.join(sorted(missing))}")
        if unknown := given.keys() - REQUIRED - DEFAULTS.keys():
            raise AuditError(f"audit.toml has unknown settings: {', '.join(sorted(unknown))}")
        self.s = s = {**DEFAULTS, **given}
        self.versions = s["version"]
        if len(self.versions) < 2 or s["seeds"] < 3:
            raise AuditError("an audit needs at least 2 versions and 3 seeds")
        if "{src}" not in s["command"] or not ("{seed}" in s["command"] or s["seed_edits"]):
            raise AuditError("the command must contain {src}, and {seed} unless seed_edits sets the seed")
        self.sign = 1 if s["direction"] == "max" else -1
        self.repo = (self.folder / s["repo"]).resolve()
        self.id = hashlib.sha256(raw).hexdigest()[:16]
        self.runs_file = self.folder / "runs.jsonl"

    def export(self):
        """Read every version from git. All other files come from the first version, so the scoring code is fixed."""
        self.trees = []
        for v in self.versions:
            commit = v["commit"]
            if not re.fullmatch(r"[0-9A-Za-z._/][0-9A-Za-z._/~^-]*", commit):
                raise AuditError(f"not a commit name: {commit}")
            done = subprocess.run(["git", "-C", str(self.repo), "archive", "--format=tar", commit], capture_output=True)
            if done.returncode:
                raise AuditError(f"cannot read {commit}: {done.stderr.decode(errors='replace').strip()[-200:]}")
            self.trees.append(done.stdout)

    def _place(self, index, seed, target):
        """Write one version into `target` with this seed."""
        with tarfile.open(fileobj=io.BytesIO(self.trees[0])) as tar:
            tar.extractall(target, filter="data")
        with tarfile.open(fileobj=io.BytesIO(self.trees[index])) as tar:
            for name in self.s["files"]:
                try:
                    tar.extract(name, target, filter="data")
                except KeyError:
                    raise AuditError(f"{name} does not exist in version {index}") from None
        for name, pattern, new in self.s["seed_edits"]:
            path = Path(target) / name
            text, hits = re.subn(pattern, lambda m: new.replace("{seed}", str(seed)), path.read_text())
            if not hits:
                raise AuditError(f"seed edit {pattern!r} matches nothing in {name}, version {index}")
            path.write_text(text)

    def _run(self, job):
        index, seed = job
        with tempfile.TemporaryDirectory(prefix="noopgate-") as target:
            self._place(index, seed, target)
            parts = [p.replace("{src}", target).replace("{seed}", str(seed)) for p in shlex.split(self.s["command"])]
            try:
                done = subprocess.run(parts, cwd=self.folder, capture_output=True, text=True, timeout=self.s["timeout"])
            except subprocess.TimeoutExpired:
                return {"version": index, "seed": seed, "error": "timeout"}
        pattern = self.s["score_pattern"] or rf"^\s*{re.escape(self.s['metric'])}\s*[:=]\s*(\S+)"
        found = re.findall(pattern, done.stdout, re.MULTILINE)
        try:
            score = float(found[-1])
        except (IndexError, ValueError):
            score = math.nan
        if done.returncode or not math.isfinite(score):
            return {"version": index, "seed": seed, "error": f"exit {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}"}
        return {"version": index, "seed": seed, "score": score}

    def read(self):
        """Finished runs, as {(version, seed): entry}. Runs made with other settings are refused."""
        if not self.runs_file.exists():
            return {}
        rows = [json.loads(line) for line in self.runs_file.read_text().splitlines()]
        if any(r["audit"] != self.id for r in rows):
            raise AuditError("runs.jsonl was made with a different audit.toml; start in a new folder")
        return {(r["version"], r["seed"]): r for r in rows}

    def run(self, say=print):
        """Make every run that is still missing. Safe to stop and start again."""
        seeds = list(range(self.s["first_seed"], self.s["first_seed"] + self.s["seeds"]))
        if self.s["original_seed"] is not None:
            if self.s["original_seed"] in seeds:
                raise AuditError("the original seed is not a fresh seed; choose another first_seed")
            seeds.insert(0, self.s["original_seed"])
        done = self.read()
        # Seed by seed, all versions: neighbours run close in time, so a slow drift hits both alike.
        jobs = [(v, seed) for seed in seeds for v in range(len(self.versions)) if (v, seed) not in done]
        if jobs:
            self.export()
        with ThreadPoolExecutor(self.s["workers"]) as pool, self.runs_file.open("a") as out:
            for i, row in enumerate(pool.map(self._run, jobs), 1):
                out.write(json.dumps({"audit": self.id, **row}) + "\n")
                out.flush()
                say(f"run {i}/{len(jobs)}: version {row['version']}, seed {row['seed']}: {row.get('score', row.get('error'))}")

    # ---- report -------------------------------------------------------------------------------------------

    def result(self):
        rows, fresh = self.read(), range(self.s["first_seed"], self.s["first_seed"] + self.s["seeds"])
        score = lambda v, seed: self.sign * rows[v, seed]["score"]
        ok = lambda v, seed: "score" in rows.get((v, seed), {})

        def pairs(a, b):
            seeds = [s for s in fresh if ok(a, s) and ok(b, s)]
            return [score(b, s) - score(a, s) for s in seeds]

        logged = [None if v.get("score") is None else self.sign * v["score"] for v in self.versions]
        changes, skipped = [], []
        for i in range(1, len(self.versions)):
            c = {"change": i, "note": self.versions[i].get("note", ""), "gains": pairs(i - 1, i),
                 "claimed": logged[i] - logged[i - 1] if None not in (logged[i], logged[i - 1]) else 0.0}
            (changes if len(c["gains"]) >= 3 else skipped).append(c)
        judged = judge(changes, self.s["alpha"]) if changes else []
        total = pairs(0, len(self.versions) - 1)
        mean, low, high = interval(total) if len(total) >= 3 else (math.nan,) * 3
        claimed = logged[-1] - logged[0] if None not in (logged[-1], logged[0]) else None
        original = [{"version": i, "logged": v.get("score"), "again": rows[i, self.s["original_seed"]].get("score")}
                    for i, v in enumerate(self.versions) if (i, self.s["original_seed"]) in rows]
        return {"changes": judged, "could_not_run": skipped, "failed_runs": sum("error" in r for r in rows.values()),
                "total": {"claimed": claimed, "gain": mean, "low": low, "high": high, "pairs": len(total)},
                "original_seed": original}


def describe(result):
    """The result as a Markdown table and two sentences."""
    lines = ["| # | Kept change | Claimed gain | Gain on new seeds (95% interval) | Seeds better | Verdict |",
             "|---:|---|---:|---:|---:|---|"]
    for c in result["changes"]:
        note = c["note"].replace("|", "/")[:70]
        extra = ", but under half the claim" if c["verdict"] == HELD and c["below_half_claim"] else ""
        lines.append(f"| {c['change']} | {note} | {c['claimed']:+.4g} | {c['gain']:+.4g} ({c['low']:+.4g} to {c['high']:+.4g}) "
                     f"| {c['seeds_better']} of {len(c['gains'])} | {c['verdict']}{extra} |")
    count = {v: sum(c["verdict"] == v for c in result["changes"]) for v in (HELD, NOT_HELD, UNCLEAR)}
    t = result["total"]
    lines += ["", ", ".join(f"{n} {v}" for v, n in count.items()) + f"; {len(result['could_not_run'])} could not be run.",
              f"First to last version: {t['gain']:+.4g} on new seeds ({t['low']:+.4g} to {t['high']:+.4g})"
              + (f"; the loop's own scores say {t['claimed']:+.4g}." if t["claimed"] is not None else ".")]
    return "\n".join(lines)


def draft(repo, log, score_column):
    """Start an audit.toml from a loop's own log: a TSV or CSV file with a commit, a status and a score column."""
    with open(Path(repo) / log, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t" if str(log).endswith("tsv") else ","))
    if not rows or not {"commit", "status", score_column} <= rows[0].keys():
        raise AuditError(f"{log} needs the columns commit, status and {score_column}")
    versions, missing = [], []
    for r in rows:
        if r["status"].strip().lower() not in ("keep", "kept", "baseline"):
            continue
        found = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", r["commit"].strip() + "^{commit}"], capture_output=True)
        (missing if found.returncode else versions).append(r)
    text = [f"repo = {json.dumps(str(repo))}", 'files = ["train.py"]          # the files the agent was allowed to change',
            'command = "python {src}/train.py"', f"metric = {json.dumps(score_column)}", 'direction = "max"             # or "min"',
            "seeds = 10", '# How to put a new seed into the code: file, pattern, replacement',
            'seed_edits = [["train.py", "SEED = \\\\d+", "SEED = {seed}"]]']
    for r in versions:
        note = r.get("description") or r.get("note") or ""
        text += ["", "[[version]]", f"commit = {json.dumps(r['commit'].strip())}", f"score = {float(r[score_column])}", f"note = {json.dumps(note, ensure_ascii=False)}"]
    return "\n".join(text) + "\n", len(versions), [r["commit"] for r in missing]
