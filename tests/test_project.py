"""The whole loop through the command line, with a toy 'training' script that prints a noisy number."""
import json
import sys

import pytest

from noopgate.cli import main
from noopgate.log import Log, LogError
from noopgate.project import Project, RunFailed

SCRIPT = """import argparse, random
p = argparse.ArgumentParser(); p.add_argument("--seed", type=int); p.add_argument("--split", default="val")
a = p.parse_args()
GAIN = 0.0
print("score:", GAIN + random.Random(a.seed).gauss(0, 1))
"""
CONFIG = f"""files = ["model.py"]
command = "{sys.executable} {{src}}/model.py --seed {{seed}}"
metric = "score"
sealed_command = "{sys.executable} {{src}}/model.py --seed {{seed}} --split test"
sealed_metric = "score"
looks = [3, 5]
noise_runs = 4
confirm_runs = 5
max_decisions = 3
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "model.py").write_text(SCRIPT)
    (tmp_path / "noopgate.toml").write_text(CONFIG)
    return tmp_path


def run(folder, *args):
    return main(["-C", str(folder), *args])


def events(folder):
    return [e["event"] for e in Log(folder / ".noopgate/log.jsonl").read()]


def edit(folder, gain):
    (folder / "model.py").write_text(SCRIPT.replace("GAIN = 0.0", f"GAIN = {gain}"))


def test_full_loop(folder, capsys):
    assert run(folder, "init") == 0
    assert run(folder, "try") == 2  # the noise must be measured first
    assert run(folder, "measure") == 0
    assert run(folder, "try") == 2  # nothing changed
    edit(folder, -9.0)
    assert run(folder, "try", "--note", "worse", "--restore") == 1
    assert "GAIN = 0.0" in (folder / "model.py").read_text()
    assert "GAIN = -9.0" in (folder / ".noopgate/attempts/0001/model.py").read_text()  # discarded, still saved
    assert run(folder, "confirm") == 2 and "sealed_opened" not in events(folder)  # nothing kept yet
    edit(folder, 9.0)
    assert run(folder, "try", "--note", "better") == 0
    assert run(folder, "confirm") == 0
    before = events(folder)
    assert run(folder, "confirm") == 2  # one opening only
    edit(folder, 20.0)
    assert run(folder, "try") == 2  # and no more tuning after it
    assert events(folder) == before
    capsys.readouterr()
    assert run(folder, "log") == 0
    out = capsys.readouterr().out
    assert "worse" in out and "better" in out and "2 attempts, 1 kept" in out


def test_seeds_are_never_reused(folder):
    run(folder, "init"), run(folder, "measure")
    for gain in (0.1, 0.2, 9.0):
        edit(folder, gain)
        run(folder, "try")
    run(folder, "confirm")
    spans = [e["seeds"] for e in Log(folder / ".noopgate/log.jsonl").read() if "seeds" in e]
    assert len(spans) == 5 and all(a[1] < b[0] for a, b in zip(spans, spans[1:]))


def test_limit_on_decisions(folder):
    run(folder, "init"), run(folder, "measure")
    for gain in (-9, -8, -7, 9):
        edit(folder, gain)
        code = run(folder, "try")
    assert code == 2


def test_crash_is_a_logged_discard(folder):
    run(folder, "init"), run(folder, "measure")
    (folder / "model.py").write_text("raise SystemExit('boom')")
    assert run(folder, "try") == 1
    last = Log(folder / ".noopgate/log.jsonl").read()[-1]
    assert last["action"] == "discard" and "boom" in last["reason"]


def test_failing_incumbent_is_not_blamed_on_the_candidate(folder, monkeypatch):
    run(folder, "init"), run(folder, "measure")
    edit(folder, 9.0)
    real = Project._run

    def flaky(self, source, seed, sealed=False):
        if source.name == "incumbent":
            raise RunFailed("disk full")
        return real(self, source, seed, sealed)

    monkeypatch.setattr(Project, "_run", flaky)
    assert run(folder, "try") == 2
    assert events(folder)[-1] == "attempt"  # visible as unfinished, not as a discard


def test_changed_incumbent_copy_is_noticed(folder):
    run(folder, "init"), run(folder, "measure")
    edit(folder, 9.0)
    (folder / ".noopgate/incumbent/model.py").write_text("print('score: 0')")
    assert run(folder, "try") == 2


def test_stopped_attempt_and_opening_stay_in_the_log(folder, monkeypatch):
    run(folder, "init"), run(folder, "measure")
    edit(folder, 9.0)

    def stop(*a, **k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(Project, "_run", stop)
        with pytest.raises(KeyboardInterrupt):
            run(folder, "try")
    assert Project(folder).summary()["unfinished"] == 1
    assert run(folder, "try") == 0
    with monkeypatch.context() as m:
        m.setattr(Project, "_run", stop)
        with pytest.raises(KeyboardInterrupt):
            run(folder, "confirm")
    assert run(folder, "confirm") == 2  # the interrupted opening counts


def test_rules_cannot_change_during_a_loop(folder):
    run(folder, "init")
    (folder / "noopgate.toml").write_text(CONFIG + "alpha = 0.4\n")
    assert run(folder, "measure") == 2


def test_edited_log_is_noticed(folder):
    run(folder, "init"), run(folder, "measure")
    path = folder / ".noopgate/log.jsonl"
    lines = path.read_text().splitlines()
    entry = json.loads(lines[1])
    entry["scores"][0] += 1
    path.write_text("\n".join([lines[0], json.dumps(entry)]) + "\n")
    with pytest.raises(LogError):
        Log(path).read()
    assert run(folder, "log") == 2


def test_lower_is_better(folder):
    (folder / "noopgate.toml").write_text(CONFIG + 'direction = "min"\n')
    run(folder, "init"), run(folder, "measure")
    edit(folder, -9.0)
    assert run(folder, "try") == 0
    last = Log(folder / ".noopgate/log.jsonl").read()[-1]
    assert last["gain"] < 0  # reported in the metric's own direction
    assert run(folder, "confirm") == 0


def test_log_accepts_number_keys(tmp_path):
    # 5 sorts before 10 as a number but after it as text, which once broke the hash chain.
    log = Log(tmp_path / "log.jsonl")
    log.add("noise", report={5: 0.1, 10: 0.2})
    assert log.read()[0]["report"] == {"5": 0.1, "10": 0.2}
