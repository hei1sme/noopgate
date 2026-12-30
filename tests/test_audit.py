import json
import subprocess
import sys
import tomllib

import numpy as np
import pytest

from noopgate.audit import HELD, NOT_HELD, UNCLEAR, Audit, AuditError, describe, draft, holm, interval, judge, paired_p

SCRIPT = """import random
random.seed(42)
print("setup")
print("score:", {level} + random.gauss(0, 0.01){extra})
"""


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def loop(tmp_path):
    """A finished loop of three kept changes: a real gain, a claim that is only noise, and a real loss."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    commits = []
    for level, extra in ((0.5, ""), (0.6, ""), (0.6, " + random.gauss(0, 0.001)"), (0.55, "")):
        (repo / "train.py").write_text(SCRIPT.format(level=level, extra=extra))
        (repo / "judge.py").write_text(f"# {level}\n")
        git(repo, "add", "."), git(repo, "commit", "-qm", "step")
        commits.append(git(repo, "rev-parse", "HEAD"))
    folder = tmp_path / "audit"
    folder.mkdir()
    versions = "".join(f'[[version]]\ncommit = "{c}"\nscore = {s}\nnote = "v{i}"\n'
                       for i, (c, s) in enumerate(zip(commits, (0.5, 0.6, 0.65, 0.7))))
    (folder / "audit.toml").write_text(
        f'repo = "../repo"\nfiles = ["train.py"]\ncommand = "{sys.executable} {{src}}/train.py"\nmetric = "score"\nseeds = 6\n'
        f'seed_edits = [["train.py", "random\\\\.seed\\\\(\\\\d+\\\\)", "random.seed({{seed}})"]]\noriginal_seed = 42\n{versions}')
    return folder


def test_verdicts_on_a_finished_loop(loop):
    audit = Audit(loop)
    audit.run(say=lambda _: None)
    r = audit.result()
    assert [c["verdict"] for c in r["changes"]] == [HELD, NOT_HELD, NOT_HELD]
    assert [round(c["claimed"], 6) for c in r["changes"]] == [0.1, 0.05, 0.05]
    assert r["total"]["pairs"] == 6 and 0.04 < r["total"]["gain"] < 0.06
    assert len(r["original_seed"]) == 4
    assert "1 held up, 2 did not hold up" in describe(r)


def test_a_stopped_audit_continues(loop):
    audit = Audit(loop)
    audit.run(say=lambda _: None)
    lines = audit.runs_file.read_text().splitlines()
    audit.runs_file.write_text("\n".join(lines[:10]) + "\n")
    seen = []
    audit.run(say=seen.append)
    assert len(seen) == len(lines) - 10
    assert sorted(audit.runs_file.read_text().splitlines()) == sorted(lines)


def test_changed_settings_need_a_new_folder(loop):
    Audit(loop).run(say=lambda _: None)
    path = loop / "audit.toml"
    path.write_text(path.read_text().replace("seeds = 6", "seeds = 7"))
    with pytest.raises(AuditError, match="different audit.toml"):
        Audit(loop).run()


def test_only_the_listed_files_change(loop, tmp_path):
    audit = Audit(loop)
    audit.export()
    target = tmp_path / "out"
    target.mkdir()
    audit._place(3, 7, target)
    assert (target / "judge.py").read_text() == "# 0.5\n"  # still the first version
    assert "0.55" in (target / "train.py").read_text() and "random.seed(7)" in (target / "train.py").read_text()


def test_seed_edit_must_match(loop):
    path = loop / "audit.toml"
    path.write_text(path.read_text().replace("random\\\\.seed", "np\\\\.seed"))
    with pytest.raises(AuditError, match="matches nothing"):
        Audit(loop).run(say=lambda _: None)


def test_failed_runs_are_counted_not_hidden(loop):
    path = loop / "audit.toml"
    path.write_text(path.read_text().replace('metric = "score"', 'metric = "loss"'))
    audit = Audit(loop)
    audit.run(say=lambda _: None)
    r = audit.result()
    assert r["changes"] == [] and len(r["could_not_run"]) == 3 and r["failed_runs"] == 28


def test_paired_p_matches_scipy():
    from scipy import stats
    d = np.random.default_rng(0).normal(0.3, 1, 12)
    assert paired_p(d) == pytest.approx(stats.ttest_1samp(d, 0, alternative="greater").pvalue)
    low, high = stats.ttest_1samp(d, 0).confidence_interval()
    assert interval(d) == pytest.approx((d.mean(), low, high))


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03], 0.05) == [True, False, False]  # 0.01 <= 0.05/3, then 0.03 > 0.05/2
    assert holm([0.01, 0.02, 0.03], 0.05) == [True, True, True]


def test_no_spread_and_no_claim():
    out = judge([{"gains": [0.0] * 8, "claimed": 0.1}, {"gains": [0.2] * 8, "claimed": 0.1}, {"gains": [0.0] * 8, "claimed": 0.0}])
    assert [c["verdict"] for c in out] == [NOT_HELD, HELD, UNCLEAR]


def test_draft_from_a_log(loop):
    repo = loop.parent / "repo"
    commits = git(repo, "rev-list", "--reverse", "HEAD").split()
    rows = [(commits[0], 0.5, "keep", 'the "start"'), (commits[1], 0.6, "discard", "worse"), (commits[2], 0.65, "keep", "wider"),
            ("0" * 40, 0.7, "keep", "lost commit")]
    log = "commit\tval\tstatus\tdescription\n" + "".join(f"{c}\t{s}\t{k}\t{d}\n" for c, s, k, d in rows)
    (repo / "results.tsv").write_text(log)
    text, found, missing = draft(repo, "results.tsv", "val")
    settings = tomllib.loads(text)
    assert found == 2 and missing == ["0" * 40]
    assert [v["commit"] for v in settings["version"]] == [commits[0], commits[2]]
    assert [v["score"] for v in settings["version"]] == [0.5, 0.65]
    assert settings["seed_edits"] == [["train.py", "SEED = \\d+", "SEED = {seed}"]]
    with pytest.raises(AuditError, match="needs the columns"):
        draft(repo, "results.tsv", "accuracy")
