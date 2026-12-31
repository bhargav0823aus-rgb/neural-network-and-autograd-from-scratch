"""Draw one neuron with all its gradients, and a network learning to separate two shapes."""
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .draw import to_dot  # noqa: E402
from .nn import Adam, Network  # noqa: E402
from .tensor import Tensor, cross_entropy  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
LOOK = """graph [fontname="Segoe UI",bgcolor=white,pad=0.3,nodesep=0.3,ranksep=0.35]; node [fontname="Segoe UI",fontsize=12,shape=box,style="rounded,filled",
fillcolor="#eaf1fb",color="#2563a8"]; edge [color="#555555"];"""


def neuron():
    w, x, b, y = Tensor(2.0, name="w"), Tensor(3.0, name="x"), Tensor(-1.0, name="b"), Tensor(-4.0, name="minus the target")
    guess = w * x
    guess.name = "w × x"
    guess = guess + b
    guess.name = "guess"
    error = guess + y
    error.name = "error"
    loss = error ** 2
    loss.name = "loss"
    loss.backward()
    dot = to_dot(loss).replace("rankdir=LR;", "rankdir=LR; " + LOOK)
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=130", "-o", "images/neuron.png"], input=dot.encode("utf-8"), check=True)


def moons(n=300, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, np.pi, n)
    y = np.arange(n) % 2
    x = np.where(y[:, None] == 0, np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.4 - np.sin(a)])
    return (x + rng.normal(0, 0.12, (n, 2))).astype(np.float32), y


def learning():
    x, y = moons()
    net = Network([2, 16, 16, 2], np.random.default_rng(0), "tanh")
    step, shots, loss = Adam(net.parameters(), 0.01), {}, None
    a, b = np.meshgrid(np.linspace(-1.5, 2.5, 160), np.linspace(-1.2, 1.6, 120))
    grid = np.c_[a.ravel(), b.ravel()].astype(np.float32)
    for t in range(501):
        if t in (0, 40, 500):
            p = np.exp(net(Tensor(grid)).log_softmax().data[:, 1]).reshape(a.shape)
            shots[t] = (p, (net(Tensor(x)).data.argmax(1) == y).mean())
        loss = cross_entropy(net(Tensor(x)), y)
        loss.backward()
        step.step()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, (t, (p, ok)) in zip(axes, shots.items()):
        ax.contourf(a, b, p, levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.55)
        ax.contour(a, b, p, levels=[0.5], colors="black", linewidths=1.2)
        for k, colour in ((0, "#a5281b"), (1, BLUE)):
            ax.scatter(*x[y == k].T, s=9, color=colour)
        ax.set(title=f"after {t} steps: {ok:.0%} right" if t else f"before learning: {ok:.0%} right", xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig("images/learning.png")
    print({t: round(float(v[1]), 3) for t, v in shots.items()}, sum(q.data.size for q in net.parameters()), "numbers")


def main():
    neuron()
    learning()
    path = Path("results/reviews.json")
    if path.exists():
        m = json.loads(path.read_text())
        rounds = [h["round"] for h in m["history"]]
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.1))
        a.plot(rounds, [h["loss"] for h in m["history"]], marker="o", color=ORANGE)
        a.set(xlabel="Round", ylabel="Loss", title="Training loss keeps falling")
        b.plot(rounds, [100 * h["check"] for h in m["history"]], marker="o", color=BLUE)
        b.axvline(m["best_round"], color=GREY, ls="--", lw=1)
        b.set(xlabel="Round", ylabel="Accuracy (%)", title="Accuracy on held-back sentences does not")
        fig.tight_layout()
        fig.savefig("results/reviews.png")


if __name__ == "__main__":
    main()
