"""A scripted stand-in for an agent: it edits train.py and asks noopgate about every edit.

    python examples/digits/demo.py            # works in a new temporary folder, about a minute or two
    python examples/digits/demo.py my-folder  # or in a new folder you name

No language model is called. Three edits change nothing that matters, one harms, two should help.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

from noopgate.cli import main

HERE = Path(__file__).resolve().parent
EDITS = [
    ("reword a comment", '"""One training run. Returns the weights."""', '"""Train once and return the weights."""'),
    ("lower the learning rate", '"learning_rate": 0.4', '"learning_rate": 0.3'),
    ("flip the sign of the first weights", "w1 = rng.normal(", "w1 = -rng.normal("),
    ("train for longer", '"epochs": 10', '"epochs": 20'),
    ("rename a setting's comment", '"batch": 80,', '"batch": 80,  # images per step'),
    ("widen the hidden layer", '"hidden": 16', '"hidden": 32'),
]


def run(folder):
    for name in ("train.py", "noopgate.toml"):
        shutil.copy2(HERE / name, folder / name)
    settings = folder / "noopgate.toml"  # use this Python, whatever "python" means in the shell
    settings.write_text(settings.read_text().replace('"python {src}', f"\"'{sys.executable}' {{src}}"))

    def step(*args):
        print("\n$ noopgate", *args, flush=True)
        return main(["-C", str(folder), *args])

    step("init")
    step("measure")
    for note, old, new in EDITS:
        code = (folder / "train.py").read_text()
        assert code.count(old) == 1, note
        (folder / "train.py").write_text(code.replace(old, new))
        step("try", "--note", note, "--restore")
    step("confirm")
    step("log")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        target.mkdir(parents=True)
        run(target)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            run(Path(temporary))
