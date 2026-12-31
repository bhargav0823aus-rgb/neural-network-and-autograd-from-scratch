"""Train a real text classifier with this engine: film reviews from SST-2.

The model averages the vectors of the words in a review, then passes the average through a small network.
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .groups import group_by_sentence
from .nn import Adam, Layer, Network
from .tensor import Tensor, cross_entropy

DATA = Path(os.environ.get("DATA_DIR", "data"))


class Averager(Layer):
    def __init__(self, vocab, size, hidden, rng):
        self.vectors = Tensor(rng.normal(0, 0.1, (vocab, size)).astype(np.float32))
        self.network = Network([size, hidden, 2], rng)

    def __call__(self, ids, rng=None, drop=0.3):
        """ids: (reviews, words), filled up with 0. While learning, some words are hidden so that it cannot lean on just a few."""
        keep = ids > 0
        if rng is not None:
            keep = keep & (rng.random(ids.shape) > drop)
        share = (keep / np.maximum(keep.sum(1, keepdims=True), 1)).astype(np.float32)[..., None]
        return self.network((self.vectors.rows(ids) * share).sum(1))


def pad(rows):
    out = np.zeros((len(rows), max(map(len, rows), default=1) or 1), np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def load(split):
    t = pd.read_parquet(DATA / f"sst2_{split}.parquet")
    return [s.lower().split() for s in t["sentence"]], t["label"].to_numpy()


def right(model, rows, y):
    order, guess = np.argsort([len(r) for r in rows]), np.empty(len(rows), int)
    for i in range(0, len(rows), 1024):
        pick = order[i:i + 1024]
        guess[pick] = model(pad([rows[j] for j in pick])).data.argmax(1)
    return guess == y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--size", type=int, default=64)
    a = p.parse_args()
    texts, y = load("train")
    test_texts, test_y = load("validation")
    counts = Counter(w for t in texts for w in t)
    index = {w: i for i, w in enumerate((w for w, c in counts.most_common() if c >= 2), 1)}  # 0 is the filler
    number = lambda rows: [[index[w] for w in r if w in index] or [0] for r in rows]
    x, xt = number(texts), number(test_texts)
    group = np.array(group_by_sentence([" ".join(t) for t in texts]))
    rng = np.random.default_rng(0)
    held = np.isin(group, rng.permutation(group.max() + 1)[: (group.max() + 1) // 10])  # whole sentences, so that no snippet leaks
    train, check = np.flatnonzero(~held), np.flatnonzero(held)
    model = Averager(len(index) + 1, a.size, 64, rng)
    optimiser, best, history, start = Adam(model.parameters(), 1e-3, shrink=1e-2), (0, None, 0), [], time.time()
    for r in range(1, a.rounds + 1):
        rng.shuffle(train)
        chunks = [train[i:i + 256] for i in range(0, len(train), 256)]
        total = 0.0
        for pick in chunks:
            loss = cross_entropy(model(pad([x[i] for i in pick]), rng), y[pick])
            loss.backward()
            optimiser.step()
            total += float(loss.data)
        score = right(model, [x[i] for i in check], y[check]).mean()
        history.append({"round": r, "loss": round(total / len(chunks), 4), "check": round(float(score), 4), "seconds": round(time.time() - start)})
        print(history[-1], flush=True)
        if score > best[0]:
            best = (score, [q.data.copy() for q in model.parameters()], r)
    for q, saved in zip(model.parameters(), best[1]):
        q.data = saved
    ok = right(model, xt, test_y)
    means = ok[rng.integers(0, len(ok), (2000, len(ok)))].mean(1)
    report = {"parameters": sum(q.data.size for q in model.parameters()), "vocabulary": len(index), "history": history, "best_round": best[2],
              "test_sentences": len(ok), "accuracy": round(float(ok.mean()), 4), "interval": [round(float(v), 4) for v in np.percentile(means, (2.5, 97.5))]}
    Path("results").mkdir(exist_ok=True)
    Path("results/reviews.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "history"})


if __name__ == "__main__":
    main()
