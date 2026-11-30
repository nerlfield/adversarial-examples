"""One-image circuit map: every unit of any torch.fx-traceable classifier on a single canvas.

  x  = depth: longest path from the input in the traced computation graph (architecture, literally),
       then warped: each unit is pulled toward the x of its functional neighbours (strength --warp),
       so functionally similar units drift together even when the architecture puts them apart
  y  = function: one shared 1-D UMAP coordinate of each unit's per-class response profile, so units doing
       the same job sit at the same height in every layer
  color = response to the chosen class vs the unit's own baseline (warm above, cool below)
  lines = circuit candidates: pairs of units in graph-adjacent nodes (incl. skip connections) that both
          respond to the class and co-vary across that class's images (functional connectivity)

Areas = every tensor-producing node of the traced graph; units = channels, one rank-based reduction
((N,C,H,W) -> mean HW, (N,T,D) -> mean T). Nothing else is model-specific.

    python scripts/circuit_map.py --model resnet18 --cls church
    python scripts/circuit_map.py --model mnist_mlp --cls 4
"""
import argparse
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.fx
from matplotlib.collections import LineCollection
from sklearn.neighbors import NearestNeighbors

import mnist_mlp_brainmap as bm
from brainmap_any import mnist_mlp, reduce, resnet18
from mnist_mlp_graph import ROOT

warnings.filterwarnings("ignore")
W, H = 4.0, 2.0  # canvas: depth spans [0, W], function spans [0, H]


class Recorder(torch.fx.Interpreter):
    def run_node(self, n):
        out = super().run_node(n)
        if n.op != "output":
            r = reduce(out)
            if r is not None:
                self.record[n.name] = r.detach()
        return out


def record(model, loader):
    """Per-image channel activations of every node, node depth, node edges, node labels."""
    gm = torch.fx.symbolic_trace(model.eval())
    rec, chunks, ys = Recorder(gm), [], []
    t = time.time()
    with torch.no_grad():
        for x, y in loader:
            rec.record = {}
            rec.run(x)
            names = list(rec.record)
            chunks.append(torch.cat([rec.record[k] for k in names], 1).half())
            ys.append(y)
    widths = [rec.record[k].shape[1] for k in names]
    print(f"recorded {sum(len(c) for c in chunks)} images in {time.time() - t:.0f}s: "
          f"{len(names)} nodes, {sum(widths)} units")

    idx, nodes = {k: i for i, k in enumerate(names)}, {nd.name: nd for nd in gm.graph.nodes}
    edges, depth = set(), np.zeros(len(names), int)
    for k in names:  # names are in execution (topological) order
        stack = list(nodes[k].all_input_nodes)
        while stack:
            p = stack.pop()
            if p.name in idx:
                edges.add((idx[p.name], idx[k]))
                depth[idx[k]] = max(depth[idx[k]], depth[idx[p.name]] + 1)
            else:
                stack.extend(p.all_input_nodes)
    top = [str(nodes[k].target).split(".")[0] if nodes[k].op == "call_module" else "" for k in names]
    return (torch.cat(chunks).numpy(), torch.cat(ys).numpy(), np.repeat(np.arange(len(names)), widths),
            depth, np.array(sorted(edges)), np.array(top))


def layout(prof, depth_u, warp, seed=0):
    import umap

    t = time.time()
    y = umap.UMAP(n_components=1, n_neighbors=30, min_dist=0.1, metric="correlation",
                  random_state=seed).fit_transform(prof)[:, 0]
    y = (y - y.min()) / np.ptp(y) * H
    x0 = depth_u / depth_u.max() * W
    centered = prof - prof.mean(1, keepdims=True)
    nb = NearestNeighbors(n_neighbors=16, metric="cosine").fit(centered).kneighbors(return_distance=False)
    x = x0.copy()
    for _ in range(40):  # tethered smoothing: each unit sits between its depth and its functional neighbours
        x = (1 - warp) * x0 + warp * x[nb].mean(1)
    col = W / depth_u.max()
    x += np.random.default_rng(seed).uniform(-0.35, 0.35, len(x)) * col
    print(f"layout: {time.time() - t:.0f}s")
    return np.column_stack([x, y])


def circuit_edges(acts_c, unit_node, node_edges, hot, min_corr, max_edges):
    """Pairs (u, v) in graph-adjacent nodes, both hot, positively co-varying across the class's images."""
    a = acts_c.astype(np.float32)
    a = (a - a.mean(0)) / (a.std(0) + 1e-6)
    pairs, scores = [], []
    for na, nb in node_edges:
        ia = np.flatnonzero((unit_node == na) & hot)
        ib = np.flatnonzero((unit_node == nb) & hot)
        if len(ia) == 0 or len(ib) == 0:
            continue
        r = a[:, ia].T @ a[:, ib] / len(a)
        i, j = np.nonzero(r > min_corr)
        pairs.append(np.column_stack([ia[i], ib[j]]))
        scores.append(r[i, j])
    pairs, scores = np.concatenate(pairs), np.concatenate(scores)
    keep = np.argsort(-scores)[:max_edges]
    return pairs[keep], scores[keep]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mnist_mlp", "resnet18"], default="resnet18")
    p.add_argument("--cls", default=None)
    p.add_argument("--warp", type=float, default=0.3, help="0 = pure architecture depth, toward 1 = pulled by function")
    args = p.parse_args()
    model, loader, class_names, _ = {"mnist_mlp": mnist_mlp, "resnet18": resnet18}[args.model]()
    c = class_names.index(args.cls) if args.cls else 0

    cache = ROOT / "data" / f"circuit_map_{args.model}.npz"
    if cache.exists():
        d = np.load(cache)
        acts, y, unit_node, depth, node_edges, top = (d[k] for k in ["acts", "y", "unit_node", "depth", "edges", "top"])
    else:
        acts, y, unit_node, depth, node_edges, top = record(model, loader)
        np.savez(cache, acts=acts, y=y, unit_node=unit_node, depth=depth, edges=node_edges, top=top)

    a32 = acts.astype(np.float32)
    mean, sd = a32.mean(0), a32.std(0)
    alive = sd > 1e-6 * (1 + np.abs(mean))
    prof = np.stack([(a32[y == k].mean(0) - mean) / np.where(alive, sd, 1) for k in range(len(class_names))], 1)
    del a32
    units = np.flatnonzero(alive)
    prof, unode = prof[units], unit_node[units]
    pos = layout(prof, depth[unode], args.warp)
    z = prof[:, c]

    hot = np.zeros(len(unit_node), bool)
    hot[units[z > 0.75]] = True
    pairs, scores = circuit_edges(acts[y == c], unit_node, node_edges, hot, min_corr=0.5,
                                  max_edges=6000 if len(units) > 5000 else 1500)
    where = np.full(len(unit_node), -1)
    where[units] = np.arange(len(units))
    segs = np.stack([pos[where[pairs[:, 0]]], pos[where[pairs[:, 1]]]], 1)
    print(f"{hot.sum()} units respond to '{class_names[c]}', {len(pairs)} circuit links drawn")

    extent = (-0.06, W + 0.06, -0.16, H + 0.06)
    bm.GRID = 900
    density, smooth = bm.fields(pos, extent, sigma_frac=0.006)
    fig, ax = plt.subplots(figsize=(22, 22 * (extent[3] - extent[2]) / (extent[1] - extent[0])), facecolor=bm.BG)
    bm.render(ax, pos, z, density, smooth, extent, dot_size=1.5 if len(units) > 5000 else 6)
    s = (scores - scores.min()) / (np.ptp(scores) + 1e-9)
    ax.add_collection(LineCollection(segs, colors=np.column_stack([np.tile([1, 0.85, 0.55], (len(s), 1)),
                                                                    0.06 + 0.3 * s]),
                                     linewidths=0.35 + 0.5 * s, zorder=4))

    # Generic annotations: top-level module where it starts (bottom), and each class's band (right).
    xd = depth / depth.max() * W
    seen, last_x, row = set(), -1.0, 0
    for i in np.argsort(depth, kind="stable"):
        if top[i] and top[i] not in seen:
            seen.add(top[i])
            row = row + 1 if xd[i] - last_x < 0.22 else 0  # stagger labels that would collide
            last_x = xd[i]
            ax.text(xd[i], -0.04 - 0.035 * (row % 3), top[i], color="#6b7180", fontsize=9, ha="left", va="top")
    bands = []
    for k, name in enumerate(class_names):
        sel = (prof.argmax(1) == k) & (depth[unode] >= np.quantile(depth, 0.6))
        if sel.any():
            bands.append([np.median(pos[sel, 1]), k, name])
    bands.sort()
    for i in range(1, len(bands)):  # keep labels from overlapping
        bands[i][0] = max(bands[i][0], bands[i - 1][0] + 0.055)
    for yb, k, name in bands:
        ax.text(W + 0.03, yb, name, color="#8a91a0" if k != c else "#ffe8a3", fontsize=9, va="center")
    ax.set_xlim(extent[0], extent[1] + 0.25)
    ax.text(0.0, H + 0.04, f"{args.model}: {class_names[c]}   (x = depth, warped {args.warp:g}; y = function)",
            color="#8a91a0", fontsize=12, va="bottom")
    out = ROOT / "assets" / f"circuit_map_{args.model}_{class_names[c].replace(' ', '_')}.png"
    fig.savefig(out, dpi=130, facecolor=bm.BG, bbox_inches="tight", pad_inches=0.1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
