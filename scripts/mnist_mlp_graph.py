"""Train the classic 784-128-64-10 MNIST MLP and draw every neuron and connection as a 2D graph.

Edges are colored by the sign of the trained weight (warm = positive, cool = negative)
and their opacity scales with |weight|, so the picture shows what the network learned
rather than a uniform grey wedge.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [784, 128, 64, 10]


def train(epochs: int = 2) -> nn.Sequential:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 10),
    )
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST(ROOT / "data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(ROOT / "data", train=False, download=True, transform=tf)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True)
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=1000)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            correct = sum((model(x).argmax(1) == y).sum().item() for x, y in test_dl)
        print(f"epoch {epoch + 1}: test acc {correct / len(test_ds):.4f}")
    return model


def draw(weights: list[np.ndarray], out: Path) -> None:
    bg = "#0b0d12"
    xs = np.linspace(0, 1, len(LAYERS))
    # Smaller layers get a shorter column so the graph tapers instead of spreading 10 dots over the full height.
    spans = [(n / LAYERS[0]) ** 0.35 for n in LAYERS]
    ys = [np.linspace(-s / 2, s / 2, n) if n > 1 else np.zeros(1) for n, s in zip(LAYERS, spans)]

    fig, ax = plt.subplots(figsize=(14, 18), facecolor=bg)
    ax.set_facecolor(bg)

    pos_rgb, neg_rgb = np.array([1.0, 0.55, 0.25]), np.array([0.3, 0.65, 1.0])
    for i, w in enumerate(weights):  # w: (out, in)
        out_idx, in_idx = np.meshgrid(np.arange(w.shape[0]), np.arange(w.shape[1]), indexing="ij")
        out_idx, in_idx, wv = out_idx.ravel(), in_idx.ravel(), w.ravel()
        order = np.argsort(np.abs(wv))  # strongest edges drawn last, on top
        out_idx, in_idx, wv = out_idx[order], in_idx[order], wv[order]

        mag = np.abs(wv) / np.quantile(np.abs(wv), 0.995)
        alpha = np.clip(mag, 0, 1) ** 1.5 * (0.35 if w.shape[1] > 200 else 0.6)
        rgb = np.where(wv[:, None] > 0, pos_rgb, neg_rgb)
        colors = np.column_stack([rgb, alpha])

        segs = np.stack(
            [np.column_stack([np.full_like(wv, xs[i]), ys[i][in_idx]]),
             np.column_stack([np.full_like(wv, xs[i + 1]), ys[i + 1][out_idx]])],
            axis=1,
        )
        ax.add_collection(LineCollection(segs, colors=colors, linewidths=0.35, zorder=1))

    for x, y, n in zip(xs, ys, LAYERS):
        size = 4 if n > 200 else 14 if n > 50 else 60
        ax.scatter(np.full(n, x), y, s=size, c="#e8ecf4", edgecolors="none", zorder=2)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.52, 0.52)
    ax.axis("off")
    fig.savefig(out, dpi=200, facecolor=bg, bbox_inches="tight", pad_inches=0.2)
    print(f"saved {out}")


if __name__ == "__main__":
    model = train()
    ws = [m.weight.detach().numpy() for m in model if isinstance(m, nn.Linear)]
    draw(ws, ROOT / "assets" / "mnist_mlp_graph.png")
