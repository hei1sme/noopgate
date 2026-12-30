"""A project on disk: its settings, the saved copies of the code, and the runs."""
import hashlib
import math
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

from .gate import Gate
from .log import Log
from .stats import noise_report, welch_p


class ProjectError(Exception):
    pass


class RunFailed(ProjectError):
    pass


DEFAULTS = {
    "direction": "max",
    "looks": [5, 10],
    "alpha": 0.05,
    "alpha_for": "decision",
    "max_decisions": 50,
    "noise_runs": 10,
    "confirm_runs": 10,
    "first_seed": 1000,
    "timeout": 3600,
}
REQUIRED = {"files", "command", "metric", "sealed_command", "sealed_metric"}


class Project:
    def __init__(self, root="."):
        self.root = Path(root).resolve()
        self.store = self.root / ".noopgate"
        self.log = Log(self.store / "log.jsonl")
        path = self.root / "noopgate.toml"
        if not path.exists():
            raise ProjectError(f"no noopgate.toml in {self.root}")
        raw = path.read_bytes()
        self.settings_hash = hashlib.sha256(raw).hexdigest()
        given = tomllib.loads(raw.decode())
        if missing := REQUIRED - given.keys():
            raise ProjectError(f"noopgate.toml is missing: {', '.join(sorted(missing))}")
        if unknown := given.keys() - REQUIRED - DEFAULTS.keys():
            raise ProjectError(f"noopgate.toml has unknown settings: {', '.join(sorted(unknown))}")
        self.settings = s = {**DEFAULTS, **given}
        if s["direction"] not in ("max", "min") or s["alpha_for"] not in ("decision", "loop"):
            raise ProjectError('direction must be "max" or "min", alpha_for must be "decision" or "loop"')
        for command in (s["command"], s["sealed_command"]):
            if "{src}" not in command or "{seed}" not in command:
                raise ProjectError("both commands must contain {src} and {seed}")
        for name in s["files"]:
            target = (self.root / name).resolve()
            if not target.is_relative_to(self.root) or not target.is_file():
                raise ProjectError(f"not a file inside the project: {name}")
        self.sign = 1 if s["direction"] == "max" else -1
        limit = s["max_decisions"] if s["alpha_for"] == "loop" else None
        self.gate = Gate(tuple(s["looks"]), s["alpha"], limit)

    # ---- saved copies of the code -------------------------------------------------------------

    def _save(self, name):
        folder = self.store / name
        if folder.exists():
            shutil.rmtree(folder)
        for file in self.settings["files"]:
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / file, folder / file)
        return folder

    def _code_hash(self, folder):
        h = hashlib.sha256()
        for file in sorted(self.settings["files"]):
            data = (folder / file).read_bytes()
            h.update(f"{file}:{len(data)}:".encode() + data)
        return h.hexdigest()

    def restore(self):
        """Put the incumbent's files back in the working folder."""
        for file in self.settings["files"]:
            shutil.copy2(self.store / "incumbent" / file, self.root / file)

    # ---- running ------------------------------------------------------------------------------

    def _run(self, folder, seed, sealed=False):
        """One run. Returns the score as printed."""
        s = self.settings
        command, metric = (s["sealed_command"], s["sealed_metric"]) if sealed else (s["command"], s["metric"])
        parts = [p.replace("{src}", str(folder)).replace("{seed}", str(seed)) for p in shlex.split(command)]
        try:
            done = subprocess.run(parts, cwd=self.root, capture_output=True, text=True, timeout=s["timeout"])
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RunFailed(f"{folder.name}, seed {seed}: {error}") from error
        if done.returncode != 0:
            raise RunFailed(f"{folder.name}, seed {seed}: exit code {done.returncode}: {done.stderr.strip()[-300:]}")
        found = re.findall(rf"^\s*{re.escape(metric)}\s*[:=]\s*(\S+)\s*$", done.stdout, re.MULTILINE)
        try:
            score = float(found[-1])
        except (IndexError, ValueError):
            score = math.nan
        if not math.isfinite(score):
            raise RunFailed(f"{folder.name}, seed {seed}: no finite '{metric}: number' line in the output")
        return score

    def _next_seed(self, entries):
        return max([e["seeds"][1] for e in entries if "seeds" in e], default=self.settings["first_seed"] - 1) + 1

    def _runner(self, folder, seeds, sealed=False):
        def run():
            try:
                return self.sign * self._run(folder, next(seeds), sealed)
            except RunFailed as error:
                if folder.name in ("incumbent", "baseline"):  # not the candidate's fault: stop, do not judge
                    raise ProjectError(f"a run of the saved code failed: {error}") from error
                raise
        return run

    # ---- the steps ----------------------------------------------------------------------------

    def _open(self, *, allow_sealed_opened=False):
        entries = self.log.read()
        if not entries:
            raise ProjectError("run 'noopgate init' first")
        if entries[0]["settings_hash"] != self.settings_hash:
            raise ProjectError("noopgate.toml changed after init; the rules may not change during a loop")
        if not allow_sealed_opened and any(e["event"] == "sealed_opened" for e in entries):
            raise ProjectError("the sealed test was opened, so this loop is over; start a new one with new sealed data")
        kept = [e for e in entries if e["event"] == "decision" and e["action"] == "keep"]
        expected = kept[-1]["code"] if kept else entries[0]["code"]
        if self._code_hash(self.store / "incumbent") != expected:
            raise ProjectError("the saved incumbent does not match the log")
        if self._code_hash(self.store / "baseline") != entries[0]["code"]:
            raise ProjectError("the saved baseline does not match the log")
        return entries

    def init(self):
        if self.store.exists():
            raise ProjectError(".noopgate already exists; one folder holds one loop")
        self.store.mkdir()
        self._save("baseline")
        code = self._code_hash(self._save("incumbent"))
        return self.log.add("init", settings=self.settings, settings_hash=self.settings_hash, code=code)

    def measure(self):
        """Run the unchanged incumbent several times to see how much the score moves on its own."""
        first = self._next_seed(self._open())
        n = self.settings["noise_runs"]
        run = self._runner(self.store / "incumbent", iter(range(first, first + n)))
        scores = [run() for _ in range(n)]
        report = noise_report(scores, self.gate.looks, self.gate.level * len(self.gate.looks))
        return self.log.add("noise", seeds=[first, first + n - 1], scores=[self.sign * x for x in scores],
                            report={**report, "mean": self.sign * report["mean"]})

    def attempt(self, note=""):
        """Test the files now in the working folder against the incumbent, both with fresh runs."""
        entries = self._open()
        if not any(e["event"] == "noise" for e in entries):
            raise ProjectError("run 'noopgate measure' first: without the noise floor no gain can be read")
        number = sum(e["event"] == "attempt" for e in entries) + 1
        if number > self.settings["max_decisions"]:
            raise ProjectError(f"max_decisions ({self.settings['max_decisions']}) reached; run 'noopgate confirm'")
        candidate = self._save(f"attempts/{number:04d}")
        code = self._code_hash(candidate)
        if code == self._code_hash(self.store / "incumbent"):
            raise ProjectError("the files are identical to the incumbent")
        repeat = next((e["attempt"] for e in entries if e["event"] == "attempt" and e["code"] == code), None)
        first, most = self._next_seed(entries), 2 * self.gate.looks[-1]
        # Written before any run, so an attempt that is stopped half way still shows in the log.
        self.log.add("attempt", attempt=number, note=note, code=code, same_code_as=repeat, seeds=[first, first + most - 1])
        seeds = iter(range(first, first + most))
        try:
            verdict, c, i = self.gate.decide(self._runner(candidate, seeds),
                                             self._runner(self.store / "incumbent", seeds))
        except RunFailed as error:
            return self.log.add("decision", attempt=number, code=code, action="discard", reason=f"run failed: {error}")
        entry = self.log.add("decision", attempt=number, code=code, action=verdict.action, reason=verdict.reason,
                             p=verdict.p, level=verdict.level, gain=self.sign * verdict.gain, runs=2 * verdict.runs,
                             candidate=[self.sign * x for x in c], incumbent=[self.sign * x for x in i])
        if verdict.action == "keep":
            shutil.rmtree(self.store / "incumbent")
            shutil.copytree(candidate, self.store / "incumbent")
        return entry

    def confirm(self):
        """Open the sealed test once: final code against the original, fresh seeds, one test."""
        entries = self._open(allow_sealed_opened=True)
        if any(e["event"] == "sealed_opened" for e in entries):
            raise ProjectError("the sealed test was already opened; see 'noopgate log' for its result")
        baseline, final = self.store / "baseline", self.store / "incumbent"
        if self._code_hash(baseline) == self._code_hash(final):
            raise ProjectError("nothing was kept, so there is no gain to confirm; the sealed test stays closed")
        n = self.settings["confirm_runs"]
        first = self._next_seed(entries)
        # Written first: a crash or Ctrl-C after this line still counts as opened.
        self.log.add("sealed_opened", code=self._code_hash(final), seeds=[first, first + 2 * n - 1])
        gate = Gate((n,), self.settings["alpha"], give_up=1.0)
        seeds = iter(range(first, first + 2 * n))
        verdict, f, b = gate.decide(self._runner(final, seeds, True), self._runner(baseline, seeds, True))
        return self.log.add("sealed_result", confirmed=verdict.action == "keep", p=verdict.p, level=verdict.level,
                            gain=self.sign * verdict.gain, final=[self.sign * x for x in f],
                            baseline=[self.sign * x for x in b])

    def summary(self):
        entries = self.log.read()
        attempts = [e for e in entries if e["event"] == "attempt"]
        decisions = [e for e in entries if e["event"] == "decision"]
        per_try = self.gate.level * len(self.gate.looks)
        return {
            "attempts": len(attempts),
            "kept": sum(d["action"] == "keep" for d in decisions),
            "unfinished": len(attempts) - len(decisions),
            "runs": sum(len(e.get(k, [])) for e in entries
                        for k in ("scores", "candidate", "incumbent", "final", "baseline")),
            "false_keeps_if_nothing_helped": per_try * len(attempts),
            "sealed": next((e for e in entries if e["event"] == "sealed_result"), None),
            "sealed_opened": any(e["event"] == "sealed_opened" for e in entries),
        }
