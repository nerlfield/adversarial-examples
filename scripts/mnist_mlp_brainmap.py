"""Lay out the MNIST MLP's neurons by function instead of architecture, then light it up per digit.

The idea mirrors brain imaging: the "anatomy" (where each neuron sits) is fixed and comes from
what the neuron does, and a stimulus lights up regions of it.

Layout: every neuron (input pixels, both hidden layers, outputs) gets a 10-d profile, its mean
z-scored response to each digit class over the MNIST test set. UMAP with correlation distance
puts neurons with similar profiles next to each other, so layer membership stops mattering and
neurons that serve the same digit end up in the same area. Neurons that never fire (blank
border pixels, dead ReLUs) have no function and are left out.

Color: mean z-score on the chosen digit, i.e. how far above (warm) or below (cool) its own
baseline the neuron responds to that digit.

    python scripts/mnist_mlp_brainmap.py            # digit 4 + all-digits grid
    python scripts/mnist_mlp_brainmap.py --digit 7
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from torchvision import datasets

from mnist_mlp_graph import ROOT, load_model

BG = "#0b0d12"
CMAP = LinearSegmentedColormap.from_list(
    "scan", [(0, "#7cc4ff"), (0.25, "#2f6fd6"), (0.5, "#2a2f3a"), (0.75, "#e0452b"), (1, "#ffe8a3")]
)
ZMAX = 1.5  # color saturates at ±1.5 standard deviations from the neuron's baseline
GRID = 500


def selectivity() -> tuple[np.ndarray, np.ndarray]:
    """(neurons, 10) mean z-scored response per digit class, and a mask of neurons that ever fire."""
    model = load_model()
    ds = datasets.MNIST(ROOT / "data", train=False, download=True)
    x, y = ds.data.float().div(255).flatten(1), ds.targets.numpy()
    with torch.no_grad():
        h1 = model[2](model[1](x))
        h2 = model[4](model[3](h1))
        out = model[5](h2).softmax(1)
    acts = torch.cat([x, h1, h2, out], 1).numpy()
    sd = acts.std(0)
    alive = sd > 1e-6
    z = (acts - acts.mean(0)) / np.where(alive, sd, 1)
    return np.stack([z[y == c].mean(0) for c in range(10)], 1), alive


def layout(profiles: np.ndarray) -> np.ndarray:
    import umap

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emb = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="correlation", random_state=0).fit_transform(profiles)
    lo, hi = emb.min(0), emb.max(0)
    return (emb - (lo + hi) / 2) / ((hi - lo).max() / 2)  # center the bounding box, fit to [-1, 1]


def box(extent) -> tuple[float, float, float, float]:
    """A scalar extent means the square [-e, e]^2; otherwise (x0, x1, y0, y1)."""
    return (-extent, extent, -extent, extent) if np.isscalar(extent) else tuple(extent)


def fields(pos: np.ndarray, extent, sigma_frac: float = 0.012):
    """Bin neurons onto a grid and blur: tissue density, and a kernel-smoothed value map per neuron weight."""
    x0, x1, y0, y1 = box(extent)
    h = GRID
    w = int(round(GRID * (x1 - x0) / (y1 - y0)))
    ix = np.clip(((pos[:, 0] - x0) / (x1 - x0) * w).astype(int), 0, w - 1)
    iy = np.clip(((pos[:, 1] - y0) / (y1 - y0) * h).astype(int), 0, h - 1)
    counts = np.zeros((h, w))
    np.add.at(counts, (iy, ix), 1)
    density = gaussian_filter(counts, GRID * sigma_frac)

    def smooth(values: np.ndarray) -> np.ndarray:
        acc = np.zeros((h, w))
        np.add.at(acc, (iy, ix), values)
        return gaussian_filter(acc, GRID * sigma_frac) / np.maximum(density, 1e-9)

    return density, smooth


def render(ax, pos, z, density, smooth, extent, dot_size):
    ax.set_facecolor(BG)
    ext = box(extent)
    tissue = np.clip(density / np.quantile(density[density > 0], 0.9), 0, 1)

    # Faint "tissue" wherever neurons are, so the map has a shape even where nothing fires.
    glow = np.zeros((*density.shape, 4))
    glow[..., :3] = 0.55
    glow[..., 3] = tissue ** 0.6 * 0.22
    ax.imshow(glow, extent=ext, origin="lower", interpolation="bilinear")

    # Smoothed activation, fMRI-style blobs: opacity grows with |z| and fades out off-tissue.
    zf = np.clip(smooth(z) / ZMAX, -1, 1)
    blob = CMAP((zf + 1) / 2)
    blob[..., 3] = np.clip(np.abs(zf) * 1.4, 0, 1) ** 1.3 * np.clip(tissue * 2.5, 0, 1) * 0.85
    ax.imshow(blob, extent=ext, origin="lower", interpolation="bilinear")

    order = np.argsort(np.abs(z))
    ax.scatter(*pos[order].T, s=dot_size, c=CMAP((np.clip(z[order] / ZMAX, -1, 1) + 1) / 2),
               edgecolors="none", zorder=3)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--digit", type=int, default=4)
    args = p.parse_args()

    profiles, alive = selectivity()
    print(f"{alive.sum()} active neurons mapped, {(~alive).sum()} never-firing neurons left out")
    pos = layout(profiles[alive])
    extent = 1.06
    density, smooth = fields(pos, extent)
    z = profiles[alive]

    fig, ax = plt.subplots(figsize=(14, 14), facecolor=BG)
    render(ax, pos, z[:, args.digit], density, smooth, extent, dot_size=22)
    out = ROOT / "assets" / f"mnist_mlp_brainmap_digit{args.digit}.png"
    fig.savefig(out, dpi=160, facecolor=BG, bbox_inches="tight", pad_inches=0.1)
    print(f"saved {out}")

    fig, axs = plt.subplots(2, 5, figsize=(25, 10.4), facecolor=BG)
    for d, ax in enumerate(axs.flat):
        render(ax, pos, z[:, d], density, smooth, extent, dot_size=5)
        ax.text(0.04, 0.95, str(d), transform=ax.transAxes, color="#8a91a0", fontsize=22, va="top")
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    out = ROOT / "assets" / "mnist_mlp_brainmap_all.png"
    fig.savefig(out, dpi=110, facecolor=BG)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
