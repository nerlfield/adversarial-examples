"""How much of the functional brain map survives if we only ever show the network 4s?

Three layouts of the same neurons, all evaluated against the full-data "response to 4" contrast:
  1. reference  - per-digit selectivity profiles (needs all ten digits, labeled)
  2. 4s only    - co-activation across the test images of digit 4
  3. weights    - each neuron's linearized vote for each logit, W3 @ W2 @ W1 with ReLUs ignored (no data)
Layouts 2 and 3 are colored with the only signal a 4s-only run has: mean activation on 4s
relative to the neuron's own layer, rank-mapped onto the reference value range.

Metrics (k=10 nearest neighbors in the 2D layout):
  4-region coherence  corr(neuron's 4-contrast, mean 4-contrast of its neighbors); random layout ~0
  cross-layer nbrs    share of neighbors from a different layer
  overlap w/ ref      share of neighbors shared with the reference layout
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torchvision import datasets

import mnist_mlp_brainmap as bm
from mnist_mlp_graph import LAYERS, ROOT, load_model

warnings.filterwarnings("ignore")
K = 10


def embed(profiles):
    import umap

    return umap.UMAP(n_neighbors=30, min_dist=0.25, metric="correlation", random_state=0).fit_transform(profiles)


def neighbors(E):
    return NearestNeighbors(n_neighbors=K + 1).fit(E).kneighbors(E, return_distance=False)[:, 1:]


def main():
    model = load_model()
    ds = datasets.MNIST(ROOT / "data", train=False, download=True)
    x, y = ds.data.float().div(255).flatten(1), ds.targets.numpy()
    with torch.no_grad():
        h1 = model[2](model[1](x))
        h2 = model[4](model[3](h1))
        out = model[5](h2).softmax(1)
    acts = torch.cat([x, h1, h2, out], 1).numpy()
    layer = np.repeat(np.arange(4), LAYERS)

    profiles, alive = bm.selectivity()
    z4 = profiles[:, 4]

    a4 = acts[y == 4]
    alive4 = a4.std(0) > 1e-6
    print(f"{(alive & ~alive4).sum()} of {alive.sum()} active neurons never fire on a 4 and can't be placed from 4s alone")

    W1, W2, W3 = (m.weight.detach().numpy() for m in model if isinstance(m, torch.nn.Linear))
    vote = np.concatenate([(W3 @ W2 @ W1).T, (W3 @ W2).T, W3.T, np.eye(10)])

    # What a 4s-only run can use for color: activity relative to the neuron's layer peers.
    mean4 = a4.mean(0)
    proxy = np.zeros_like(mean4)
    for l in range(4):
        m = layer == l
        proxy[m] = (mean4[m] - np.median(mean4[m])) / mean4[m].std()
    print(f"4s-only color vs true 4-contrast: r = {np.corrcoef(proxy[alive], z4[alive])[0, 1]:.2f}")
    proxy[alive] = np.sort(z4[alive])[proxy[alive].argsort().argsort()]

    ref = embed(profiles[alive])
    layouts = [
        ("all digits (reference)", ref, alive, z4),
        ("only 4s, co-activation", embed(a4[:, alive4].T), alive4, proxy),
        ("weights only, 4s for color", embed(vote[alive]), alive, proxy),
        ("random positions", np.random.default_rng(0).normal(size=ref.shape), alive, None),
    ]

    ref_ids, ref_nb = np.flatnonzero(alive), neighbors(ref)
    ref_sets = {n: set(ref_ids[ref_nb[i]]) for i, n in enumerate(ref_ids)}
    print(f"\n{'layout':28s} {'4-region coherence':>19s} {'cross-layer nbrs':>17s} {'overlap w/ ref':>15s}")
    for name, E, mask, _ in layouts:
        ids, nb = np.flatnonzero(mask), neighbors(E)
        coherence = np.corrcoef(z4[ids], z4[ids][nb].mean(1))[0, 1]
        mix = (layer[ids][nb] != layer[ids][:, None]).mean()
        overlap = np.mean([len(set(ids[nb[i]]) & ref_sets[n]) / K for i, n in enumerate(ids) if n in ref_sets])
        print(f"{name:28s} {coherence:19.2f} {mix:17.2f} {overlap:15.2f}")

    fig, axs = plt.subplots(1, 3, figsize=(24, 8.4), facecolor=bm.BG)
    for ax, (name, E, mask, color) in zip(axs, layouts):
        lo, hi = E.min(0), E.max(0)
        E = (E - (lo + hi) / 2) / ((hi - lo).max() / 2)
        density, smooth = bm.fields(E, 1.06)
        bm.render(ax, E, color[mask], density, smooth, 1.06, dot_size=6)
    fig.subplots_adjust(wspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    out = ROOT / "assets" / "mnist_mlp_brainmap_generalization.png"
    fig.savefig(out, dpi=110, facecolor=bm.BG)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
