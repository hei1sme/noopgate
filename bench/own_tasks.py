"""Three small training tasks and, for each, the edits our own loops may try.

Each task is a function score(settings, seed). Higher is always better. The seed sets the initial weights,
the order of the data and any subsampling; the data split is fixed. "salt" only picks another stream of
random numbers, so an edit that sets it has a true effect of exactly zero. Those are the planted controls.
"""
import fcntl
import os
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "noopgate"


def rng_seed(settings, seed):
    return int(np.random.SeedSequence([seed, settings["salt"]]).generate_state(1)[0])


# ---- 1. digits: the NumPy network of examples/digits, validation accuracy ---------------------------------

sys.path.insert(0, str(HERE.parent / "examples" / "digits"))
import train as digits  # noqa: E402

_digits = None


def score_digits(settings, seed):
    global _digits
    _digits = _digits or digits.load_data()
    return digits.accuracy(digits.train(rng_seed(settings, seed), _digits, settings), *_digits["val"])


# ---- 2. diabetes: gradient boosted trees on scikit-learn's bundled table (442 patients), validation R2 ------

_table = None


def score_table(settings, seed):
    global _table
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import GradientBoostingRegressor

    if _table is None:
        x, y = load_diabetes(return_X_y=True)
        order = np.random.default_rng(0).permutation(len(y))
        _table = x[order[:300]], y[order[:300]], x[order[300:]], y[order[300:]]
    x, y, vx, vy = _table
    model = GradientBoostingRegressor(random_state=rng_seed(settings, seed), **{k: v for k, v in settings.items() if k != "salt"})
    return float(model.fit(x, y).score(vx, vy))


# ---- 3. text: a tiny character-level transformer (PyTorch), minus the validation loss in nats ---------------

TEXT = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
_text = None


def score_text(settings, seed):
    global _text
    import torch
    import torch.nn.functional as F
    from torch import nn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = settings
    if _text is None:
        path = CACHE / "tinyshakespeare.txt"
        if not path.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(TEXT, path)
        raw = path.read_text()
        letters = sorted(set(raw))
        codes = torch.tensor([letters.index(c) for c in raw], device=device)
        _text = codes[:-60_000], codes[-60_000:], len(letters)
    data, held, size = _text
    with open(os.environ.get("GPU_LOCK", "/tmp/gpu.lock"), "a") as lock:  # one GPU job at a time, one run long
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.manual_seed(rng_seed(s, seed))
        block = s["context"]

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.token, self.place = nn.Embedding(size, s["width"]), nn.Embedding(block, s["width"])
                layer = lambda: nn.TransformerEncoderLayer(s["width"], s["heads"], 4 * s["width"], s["dropout"], s["activation"],
                                                           batch_first=True, norm_first=True)
                self.blocks = nn.ModuleList(layer() for _ in range(s["layers"]))
                self.norm, self.out = nn.LayerNorm(s["width"]), nn.Linear(s["width"], size)
                self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(block))

            def forward(self, x):
                h = self.token(x) + self.place.weight
                for b in self.blocks:
                    h = b(h, src_mask=self.mask, is_causal=True)
                return self.out(self.norm(h))

        net = Net().to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"], betas=(s["beta1"], 0.99))
        reach = torch.arange(block + 1, device=device)
        for step in range(s["steps"]):
            warm, left = min(1, (step + 1) / max(1, s["warmup"])), 1 - step / s["steps"]
            for group in optimizer.param_groups:
                group["lr"] = s["learning_rate"] * warm * (left if s["decay"] else 1)
            cut = data[torch.randint(len(data) - block - 1, (s["batch"], 1), device=device) + reach]
            loss = F.cross_entropy(net(cut[:, :-1]).flatten(0, 1), cut[:, 1:].flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            cut = held[: (len(held) - 1) // block * block + 1]
            x, y = cut[:-1].view(-1, block), cut[1:].view(-1, block)
            return -float(F.cross_entropy(net(x).flatten(0, 1), y.flatten()))


# ---- the edits: each changes one setting. Written before any loop ran. --------------------------------------

NOTHING = [(f"no effect: random stream {i}", {"salt": i}) for i in range(1, 6)]
one = lambda key, *values: [(f"{key} = {v}", {key: v}) for v in values]

TASKS = {
    "digits": {
        "score": score_digits, "loops": 20,
        "start": {"hidden": 16, "epochs": 10, "batch": 80, "learning_rate": 0.4, "momentum": 0.0, "salt": 0},
        "edits": NOTHING + one("hidden", 12, 20, 24, 32) + one("epochs", 8, 12, 15, 20) + one("batch", 40, 64, 100, 128)
        + one("learning_rate", 0.2, 0.3, 0.5, 0.6) + one("momentum", 0.1, 0.2, 0.3, 0.5),
    },
    "table": {
        "score": score_table, "loops": 20,
        "start": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.7, "max_features": 0.5,
                  "min_samples_leaf": 1, "loss": "squared_error", "salt": 0},
        "edits": NOTHING + one("n_estimators", 60, 80, 120, 150) + one("learning_rate", 0.05, 0.08, 0.12, 0.15) + one("max_depth", 1, 2, 4)
        + one("subsample", 0.5, 0.6, 0.8, 0.9) + one("max_features", 0.3, 0.7) + one("min_samples_leaf", 3, 5) + one("loss", "huber"),
    },
    "text": {
        "score": score_text, "loops": 8,
        "start": {"width": 64, "layers": 2, "heads": 4, "context": 64, "batch": 32, "steps": 300, "learning_rate": 0.003,
                  "weight_decay": 0.01, "beta1": 0.9, "warmup": 0, "decay": False, "dropout": 0.0, "activation": "gelu", "salt": 0},
        "edits": NOTHING + one("width", 48, 80, 96) + one("layers", 1, 3) + one("heads", 2, 8) + one("batch", 24, 48)
        + one("learning_rate", 0.002, 0.004, 0.006) + one("weight_decay", 0.0, 0.1) + one("beta1", 0.8, 0.95) + one("warmup", 20, 50)
        + one("decay", True) + one("dropout", 0.05) + one("activation", "relu"),
    },
}
