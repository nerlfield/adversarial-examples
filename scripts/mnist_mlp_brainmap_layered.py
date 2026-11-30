"""Functional brain map plus architectural distance: layers drift apart, function stays organized.

Start from the functional map (mnist_mlp_brainmap: neurons placed by per-digit selectivity), then offset
every neuron along x by alpha * its layer index. Two neurons' distance therefore combines how different
their jobs are with how many layers apart they sit:
    distance^2 ~ functional^2 + (alpha * layer gap * spacing)^2
At alpha = 0 it is the pure functional map; at alpha = 1 each layer is its own "cortical area" side by
side, all sharing the same functional coordinates, so a digit's area lines up across layers.

Putting the layer gap inside the UMAP distance instead was tried first and doesn't give a gradual
trade-off: UMAP only sees each neuron's 30 nearest neighbours, so once those are all same-layer
(around alpha 0.2) the layers tear apart into islands and the small layers get squashed.

    python scripts/mnist_mlp_brainmap_layered.py [--digit 4]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

import mnist_mlp_brainmap as bm
from mnist_mlp_graph import LAYERS, ROOT

ALPHAS = [0.0, 0.35, 0.65, 1.0]
SPACING = 2.15  # layer offset at alpha = 1; the functional map is 2 wide, so layers just separate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--digit", type=int, default=4)
    args = p.parse_args()

    profiles, alive = bm.selectivity()
    prof = profiles[alive]
    layer = np.repeat(np.arange(len(LAYERS)), LAYERS)[alive]
    z = prof[:, args.digit]
    top_class = prof.argmax(1)
    base = bm.layout(prof)

    half_w = SPACING * (len(LAYERS) - 1) / 2 + 1.06
    extent = (-half_w, half_w, -1.06, 1.06)
    fig, axs = plt.subplots(len(ALPHAS), 1, figsize=(20, 20 * len(ALPHAS) * 2.12 / (2 * half_w)), facecolor=bm.BG)
    print(f"{'alpha':>5s} {'digit-area coherence':>21s} {'same-class nbrs':>16s} {'same-layer nbrs':>16s}")
    for ax, alpha in zip(axs, ALPHAS):
        offset = alpha * SPACING * (layer - (len(LAYERS) - 1) / 2)
        pos = base + np.column_stack([offset, np.zeros_like(offset)])

        nb = NearestNeighbors(n_neighbors=11).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
        coherence = np.corrcoef(z, z[nb].mean(1))[0, 1]
        print(f"{alpha:5.2f} {coherence:21.2f} {(top_class[nb] == top_class[:, None]).mean():16.2f} "
              f"{(layer[nb] == layer[:, None]).mean():16.2f}")

        density, smooth = bm.fields(pos, extent)
        bm.render(ax, pos, z, density, smooth, extent, dot_size=10)
        ax.text(0.01, 0.95, f"α = {alpha:g}", transform=ax.transAxes, color="#8a91a0", fontsize=18, va="top")

    fig.subplots_adjust(hspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    out = ROOT / "assets" / f"mnist_mlp_brainmap_layered_digit{args.digit}.png"
    fig.savefig(out, dpi=110, facecolor=bm.BG)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
