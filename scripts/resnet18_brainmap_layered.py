"""ResNet18 functional brain map with stage distance, the ResNet counterpart of mnist_mlp_brainmap_layered.

Same functional layout as resnet18_brainmap (channels + outputs placed by per-class selectivity), then each
unit is offset along x by alpha * its stage index (stem, layer1..layer4, outputs). At alpha = 1 every stage
is its own area, all sharing the functional coordinates, so a class's area lines up across stages.

Outputs: a sweep over alpha for one class, and the alpha = 1 strip for all ten classes.

    python scripts/resnet18_brainmap_layered.py [--cls church]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

import mnist_mlp_brainmap as bm
from mnist_mlp_graph import ROOT
from resnet18_brainmap import CLASSES, STAGES, selectivity, stage_of

ALPHAS = [0.0, 0.35, 0.65, 1.0]
SPACING = 2.15
LABEL = "#8a91a0"


def offset(base, stage, alpha):
    dx = alpha * SPACING * (stage - (len(STAGES) - 1) / 2)
    return base + np.column_stack([dx, np.zeros_like(dx)])


def strip(ax, pos, z, extent, label, stage_labels=False):
    density, smooth = bm.fields(pos, extent)
    bm.render(ax, pos, z, density, smooth, extent, dot_size=2.5)
    ax.text(0.005, 0.95, label, transform=ax.transAxes, color=LABEL, fontsize=16, va="top")
    if stage_labels:
        for s, name in enumerate(STAGES):
            ax.text(SPACING * (s - (len(STAGES) - 1) / 2), -1.0, name, color=LABEL, fontsize=13, ha="center")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cls", default="church", choices=CLASSES)
    args = p.parse_args()
    c = CLASSES.index(args.cls)

    profiles, depth, _ = selectivity()
    stage = stage_of(depth)
    top_class = profiles.argmax(1)
    base = bm.layout(profiles)

    half_w = SPACING * (len(STAGES) - 1) / 2 + 1.06
    extent = (-half_w, half_w, -1.06, 1.06)
    row_h = 20 * 2.12 / (2 * half_w)

    print(f"{'alpha':>5s} {'class-area coherence':>21s} {'same-class nbrs':>16s} {'same-stage nbrs':>16s}")
    fig, axs = plt.subplots(len(ALPHAS), 1, figsize=(20, row_h * len(ALPHAS)), facecolor=bm.BG)
    for ax, alpha in zip(axs, ALPHAS):
        pos = offset(base, stage, alpha)
        nb = NearestNeighbors(n_neighbors=11).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
        z = profiles[:, c]
        print(f"{alpha:5.2f} {np.corrcoef(z, z[nb].mean(1))[0, 1]:21.2f} "
              f"{(top_class[nb] == top_class[:, None]).mean():16.2f} {(stage[nb] == stage[:, None]).mean():16.2f}")
        strip(ax, pos, z, extent, f"{args.cls}   α = {alpha:g}", stage_labels=alpha == 1)
    fig.subplots_adjust(hspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    out = ROOT / "assets" / f"resnet18_brainmap_layered_{args.cls.replace(' ', '_')}.png"
    fig.savefig(out, dpi=110, facecolor=bm.BG)
    print(f"saved {out}")

    # alpha = 1 for every class: does each class have an area in each stage, and do they line up?
    pos = offset(base, stage, 1.0)
    nb = NearestNeighbors(n_neighbors=11).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
    agree = (top_class[nb] == top_class[:, None]).mean(1)
    print("neighbours preferring the same class, per stage (chance 0.10): " +
          ", ".join(f"{name} {agree[stage == s].mean():.2f}" for s, name in enumerate(STAGES)))
    fig, axs = plt.subplots(len(CLASSES), 1, figsize=(20, row_h * len(CLASSES)), facecolor=bm.BG)
    for k, ax in enumerate(axs):
        strip(ax, pos, profiles[:, k], extent, CLASSES[k], stage_labels=k == len(CLASSES) - 1)
    fig.subplots_adjust(hspace=0.02, left=0.01, right=0.99, top=0.995, bottom=0.005)
    out = ROOT / "assets" / "resnet18_brainmap_layered_all.png"
    fig.savefig(out, dpi=90, facecolor=bm.BG)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
