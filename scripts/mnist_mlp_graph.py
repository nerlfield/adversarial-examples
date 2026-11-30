"""Draw the classic 784-128-64-10 MNIST MLP as a 2D graph: every neuron and every connection.

    python scripts/mnist_mlp_graph.py            # plain graph
    python scripts/mnist_mlp_graph.py --digit 4  # neurons colored by mean activation on test images of that digit

Neuron 0 of each layer is at the top, so the input column reads pixel rows top to bottom and
the output column reads 0..9 top to bottom.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [784, 128, 64, 10]
WEIGHTS = ROOT / "data" / "mnist_mlp.pt"


def load_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import datasets, transforms

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 10),
    )
    if WEIGHTS.exists():
        model.load_state_dict(torch.load(WEIGHTS))
        return model.eval()

    torch.manual_seed(0)
    train_ds = datasets.MNIST(ROOT / "data", train=True, download=True, transform=transforms.ToTensor())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(3):
        for x, y in torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True):
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    torch.save(model.state_dict(), WEIGHTS)
    return model.eval()


def mean_activations(digit: int) -> list[np.ndarray]:
    """Mean activation of every neuron over all MNIST test images of `digit`.

    Input = pixel intensity, hidden = post-ReLU, output = softmax probability.
    """
    import torch
    from torchvision import datasets, transforms

    model = load_model()
    test_ds = datasets.MNIST(ROOT / "data", train=False, download=True, transform=transforms.ToTensor())
    x = torch.stack([img for img, y in test_ds if y == digit])
    acts = [x.flatten(1)]
    with torch.no_grad():
        h = acts[0]
        for layer in list(model)[1:]:
            h = layer(h)
            if isinstance(layer, torch.nn.ReLU):
                acts.append(h)
        acts.append(h.softmax(1))
        acc = (h.argmax(1) == digit).float().mean().item()
    print(f"{len(x)} test images of digit {digit}, {acc:.1%} classified correctly")
    return [a.mean(0).numpy() for a in acts]


def draw(out: Path, activations: list[np.ndarray] | None = None) -> None:
    bg, fg = "#0b0d12", "#e8ecf4"
    xs = np.linspace(0, 1, len(LAYERS))
    # Smaller layers get a shorter column so the graph tapers instead of spreading 10 dots over the full height.
    spans = [(n / LAYERS[0]) ** 0.35 for n in LAYERS]
    ys = [np.linspace(s / 2, -s / 2, n) for n, s in zip(LAYERS, spans)]

    fig, ax = plt.subplots(figsize=(14, 18), facecolor=bg)
    ax.set_facecolor(bg)

    # Recede edges behind the heatmap by darkening their color, not their opacity: the input layer's
    # opacity is already ~1% and would round to zero in 8-bit alpha.
    edge_color = fg if activations is None else "#6b7180"
    for i in range(len(LAYERS) - 1):
        a, b = np.meshgrid(ys[i], ys[i + 1], indexing="ij")
        segs = np.stack(
            [np.column_stack([np.full(a.size, xs[i]), a.ravel()]),
             np.column_stack([np.full(b.size, xs[i + 1]), b.ravel()])],
            axis=1,
        )
        # Same color everywhere; opacity only thins out denser layers so they don't fill in solid.
        alpha = min(0.5, 32 / len(segs) ** 0.7)
        ax.add_collection(LineCollection(segs, colors=edge_color, alpha=alpha, linewidths=0.3, zorder=1))

    cmap = plt.get_cmap("inferno")
    for i, (x, y, n) in enumerate(zip(xs, ys, LAYERS)):
        if activations is None:
            size, color = (4 if n > 200 else 14 if n > 50 else 60), fg
        else:
            size = 12 if n > 200 else 22 if n > 100 else 40 if n > 50 else 140
            act = activations[i]
            # Per-layer scale: each column's brightest neuron hits the top of the colormap.
            # Floor at 0.12 so silent neurons stay visible as dim dots instead of vanishing.
            color = cmap(0.12 + 0.88 * act / max(act.max(), 1e-8))
        ax.scatter(np.full(n, x), y, s=size, c=color, edgecolors="none", zorder=2)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.52, 0.52)
    ax.axis("off")
    fig.savefig(out, dpi=200, facecolor=bg, bbox_inches="tight", pad_inches=0.2)
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--digit", type=int, help="color neurons by mean activation on test images of this digit")
    args = p.parse_args()
    if args.digit is None:
        draw(ROOT / "assets" / "mnist_mlp_graph.png")
    else:
        draw(ROOT / "assets" / f"mnist_mlp_digit{args.digit}.png", mean_activations(args.digit))
