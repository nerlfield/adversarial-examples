"""Draw the classic 784-128-64-10 MNIST MLP as a 2D graph: every neuron and every connection."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [784, 128, 64, 10]


def draw(out: Path) -> None:
    bg, fg = "#0b0d12", "#e8ecf4"
    xs = np.linspace(0, 1, len(LAYERS))
    # Smaller layers get a shorter column so the graph tapers instead of spreading 10 dots over the full height.
    spans = [(n / LAYERS[0]) ** 0.35 for n in LAYERS]
    ys = [np.linspace(-s / 2, s / 2, n) for n, s in zip(LAYERS, spans)]

    fig, ax = plt.subplots(figsize=(14, 18), facecolor=bg)
    ax.set_facecolor(bg)

    for i in range(len(LAYERS) - 1):
        a, b = np.meshgrid(ys[i], ys[i + 1], indexing="ij")
        segs = np.stack(
            [np.column_stack([np.full(a.size, xs[i]), a.ravel()]),
             np.column_stack([np.full(b.size, xs[i + 1]), b.ravel()])],
            axis=1,
        )
        # Same color everywhere; opacity only thins out denser layers so they don't fill in solid.
        alpha = min(0.5, 32 / len(segs) ** 0.7)
        ax.add_collection(LineCollection(segs, colors=fg, alpha=alpha, linewidths=0.3, zorder=1))

    for x, y, n in zip(xs, ys, LAYERS):
        size = 4 if n > 200 else 14 if n > 50 else 60
        ax.scatter(np.full(n, x), y, s=size, c=fg, edgecolors="none", zorder=2)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.52, 0.52)
    ax.axis("off")
    fig.savefig(out, dpi=200, facecolor=bg, bbox_inches="tight", pad_inches=0.2)
    print(f"saved {out}")


if __name__ == "__main__":
    draw(ROOT / "assets" / "mnist_mlp_graph.png")
