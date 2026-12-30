"""Train a tiny neural network on 8x8 handwritten digits and print its score.

This is the file an agent would edit. One run takes a fraction of a second on one CPU core.

    python train.py --seed 1                 # prints "val_acc: 0.9..."
    python train.py --seed 1 --split test    # the sealed split: only the final check should use it

The seed controls the initial weights and the order of the training examples, and nothing else. The
data split never changes, so two runs of the same code differ only because of the seed.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # tiny matrices: more threads only add overhead
import numpy as np

SETTINGS = {
    "hidden": 16,
    "epochs": 10,
    "batch": 80,
    "learning_rate": 0.4,
    "momentum": 0.0,
}

CACHE = Path(os.environ.get("DIGITS_CACHE", Path.home() / ".cache" / "noopgate" / "digits.npz"))


def load_data():
    """Fixed split of scikit-learn's bundled digits: 800 train, 400 validation, 597 test images."""
    if not CACHE.exists():
        from sklearn.datasets import load_digits  # slow import, so it is used once

        images, labels = load_digits(return_X_y=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        temporary = CACHE.with_name(f"{os.getpid()}.npz")
        np.savez(temporary, images=(images / 16.0).astype(np.float32), labels=labels)
        os.replace(temporary, CACHE)
    with np.load(CACHE) as f:
        images, labels = f["images"], f["labels"]
    order = np.random.default_rng(0).permutation(len(labels))
    parts = {"train": order[:800], "val": order[800:1200], "test": order[1200:]}
    return {name: (images[index], labels[index]) for name, index in parts.items()}


def train(seed, data, settings=SETTINGS):
    """One training run. Returns the weights."""
    rng = np.random.default_rng(seed)
    x, y = data["train"]
    hidden, batch, rate = settings["hidden"], settings["batch"], settings["learning_rate"]
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden)).astype(np.float32)
    w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 10)).astype(np.float32)
    weights = [w1, np.zeros(hidden, np.float32), w2, np.zeros(10, np.float32)]
    speed = [np.zeros_like(w) for w in weights]
    targets = np.eye(10, dtype=np.float32)[y]
    for _ in range(settings["epochs"]):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            index = order[start:start + batch]
            w1, b1, w2, b2 = weights
            h = np.maximum(x[index] @ w1 + b1, 0)
            logits = h @ w2 + b2
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            d2 = (p - targets[index]) / len(index)
            d1 = (d2 @ w2.T) * (h > 0)
            for i, g in enumerate([x[index].T @ d1, d1.sum(0), h.T @ d2, d2.sum(0)]):
                speed[i] = settings["momentum"] * speed[i] - rate * g
                weights[i] = weights[i] + speed[i]
    return weights


def accuracy(weights, x, y):
    w1, b1, w2, b2 = weights
    return float(((np.maximum(x @ w1 + b1, 0) @ w2 + b2).argmax(1) == y).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    data = load_data()
    print(f"{args.split}_acc: {accuracy(train(args.seed, data), *data[args.split]):.6f}")
