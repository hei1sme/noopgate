"""Make a small finished loop, then audit it. CPU only, no language model, about a minute or two.

    python examples/finished_loop/run.py            # in a new temporary folder
    python examples/finished_loop/run.py my-folder  # in a new folder you name, to look at the files

The loop is ours and scripted: it tries eight edits to examples/digits/train.py, trains ONCE per edit with
one fixed seed, and keeps an edit whenever the score beats the best so far. Five of the eight edits cannot matter:
they only change which random numbers are drawn. The audit then has to find out which kept edits are real.

LOOP_SEED is the first seed, counting from 0, with which this loop keeps an edit that cannot matter. It was
picked for that reason, so this example shows how the audit works; it does not show how often loops fail.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from noopgate.cli import main

LOOP_SEED = 0
SOURCE = Path(__file__).resolve().parents[1] / "digits" / "train.py"
RNG = "    rng = np.random.default_rng(seed)\n"
EDITS = [
    ("no effect: draw one random number first", RNG, RNG + "    rng.random()\n"),
    ("no effect: flip the sign of the first weights", "w1 = rng.normal(", "w1 = -rng.normal("),
    ("more epochs (10 to 20)", '"epochs": 10', '"epochs": 20'),
    ("no effect: read each shuffled order backwards", "order = rng.permutation(len(x))", "order = rng.permutation(len(x))[::-1]"),
    ("lower learning rate (0.4 to 0.3)", '"learning_rate": 0.4', '"learning_rate": 0.3'),
    ("no effect: flip the sign of the last weights", "w2 = rng.normal(", "w2 = -rng.normal("),
    ("wider hidden layer (16 to 32)", '"hidden": 16', '"hidden": 32'),
    ("no effect: draw two more random numbers first", RNG, RNG + "    rng.random(2)\n"),
]


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=loop", "-c", "user.email=loop@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def score(repo):
    done = subprocess.run([sys.executable, repo / "train.py", "--seed", str(LOOP_SEED)], check=True, capture_output=True, text=True)
    return float(done.stdout.split("val_acc:")[1].split()[0])


def finished_loop(repo):
    """Keep-if-better with one run per edit. Leaves a git history and a results.tsv, like public loops do."""
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "train.py").write_text(SOURCE.read_text())
    git(repo, "add", "."), git(repo, "commit", "-qm", "baseline")
    best = score(repo)
    rows = [(git(repo, "rev-parse", "--short", "HEAD"), best, "keep", "baseline")]
    for note, old, new in EDITS:
        code = (repo / "train.py").read_text()
        assert code.count(old) == 1, note
        (repo / "train.py").write_text(code.replace(old, new))
        got = score(repo)
        if got > best:
            best = got
            git(repo, "commit", "-qam", note)
            rows.append((git(repo, "rev-parse", "--short", "HEAD"), got, "keep", note))
        else:
            (repo / "train.py").write_text(code)
            rows.append(("-", got, "discard", note))
    (repo / "results.tsv").write_text("commit\tval_acc\tstatus\tdescription\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    print((repo / "results.tsv").read_text())


def run(folder):
    finished_loop(folder / "loop")
    audit = folder / "audit"
    audit.mkdir()
    main(["-C", str(audit), "draft", str(folder / "loop"), "--score", "val_acc"])
    settings = audit / "audit.toml"  # the part a person has to check: here the seed is an option, not a line of code
    text = settings.read_text().replace('"python {src}/train.py"', f"\"'{sys.executable}' {{src}}/train.py --seed {{seed}}\"")
    settings.write_text("\n".join(l for l in text.splitlines() if not l.startswith(("seed_edits", "# How to"))).replace("seeds = 10", f"seeds = 20\noriginal_seed = {LOOP_SEED}") + "\n")
    main(["-C", str(audit), "audit"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as temporary:
            run(Path(temporary))
