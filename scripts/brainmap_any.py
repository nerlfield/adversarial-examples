"""Architecture-agnostic functional brain map: works on any torch.fx-traceable classifier, no per-model setup.

Everything comes from the model's own computation graph:
  areas  = every node in the traced graph that outputs a tensor (input, conv, batchnorm, relu, residual add,
           pooling, flatten, linear, ...), nothing selected or grouped by hand
  wiring = the graph's own edges, so skip connections and branches appear as they are
  units  = feature channels of each area's output. One generic reduction, by tensor rank only:
           (N, C, H, W) -> mean over H, W;  (N, T, D) -> mean over T;  (N, F) -> as is
Function: each unit's mean z-scored response per class, accumulated as running sums, so memory doesn't grow
with dataset size. Layout: one shared UMAP of all units (correlation distance), so every area uses the same
functional coordinates. Areas are drawn in graph (topological) order, snaking through a grid, each showing
its own units on the shared map; faint lines are the graph's edges. Never-varying units are left out.

    python scripts/brainmap_any.py --model mnist_mlp --cls 4
    python scripts/brainmap_any.py --model resnet18 --cls church
"""
import argparse
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.fx
from matplotlib.collections import LineCollection

import mnist_mlp_brainmap as bm
from mnist_mlp_graph import ROOT

warnings.filterwarnings("ignore")
CELL = 2.3  # grid spacing for areas; each area's map spans [-1, 1]


def reduce(t):
    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.dim() < 2:
        return None
    if t.dim() == 2:
        return t
    if t.dim() == 3:
        return t.mean(1)
    return t.flatten(2).mean(2)


class Recorder(torch.fx.Interpreter):
    """Runs the traced graph and reduces every node's output immediately (before any in-place op can touch it)."""

    def run_node(self, n):
        out = super().run_node(n)
        if n.op != "output":
            r = reduce(out)
            if r is not None:
                self.record[n.name] = r.detach()
        return out


def class_profiles(model, loader, n_classes, map_label=lambda y: y):
    """Per-unit, per-class mean z-scored response, the graph's areas and edges, all from one pass over the data."""
    gm = torch.fx.symbolic_trace(model)
    rec = Recorder(gm)
    s = s2 = cls_sum = None
    counts = np.zeros(n_classes)
    t = time.time()
    with torch.no_grad():
        for x, y in loader:
            y = map_label(y)
            rec.record = {}
            rec.run(x)
            names = list(rec.record)
            a = torch.cat([rec.record[k] for k in names], 1).double()
            onehot = torch.nn.functional.one_hot(y, n_classes).double()
            if s is None:
                widths = [rec.record[k].shape[1] for k in names]
                s, s2, cls_sum = a.sum(0), (a ** 2).sum(0), onehot.T @ a
            else:
                s, s2, cls_sum = s + a.sum(0), s2 + (a ** 2).sum(0), cls_sum + onehot.T @ a
            counts += onehot.sum(0).numpy()
    n = counts.sum()
    mean = (s / n).numpy()
    sd = np.sqrt(np.maximum((s2 / n).numpy() - mean ** 2, 0))
    alive = sd > 1e-6 * (1 + np.abs(mean))
    prof = ((cls_sum.numpy() / counts[:, None]) - mean) / np.where(alive, sd, 1)
    area = np.repeat(np.arange(len(names)), widths)

    idx = {k: i for i, k in enumerate(names)}
    nodes = {nd.name: nd for nd in gm.graph.nodes}
    edges = set()
    for k in names:  # connect through non-recorded nodes (e.g. size/getattr) to the nearest recorded ancestors
        stack = list(nodes[k].all_input_nodes)
        while stack:
            p = stack.pop()
            if p.name in idx:
                edges.add((idx[p.name], idx[k]))
            else:
                stack.extend(p.all_input_nodes)
    mods = dict(gm.named_modules())
    labels = [f"{nodes[k].target} {type(mods[nodes[k].target]).__name__}" if nodes[k].op == "call_module" else k
              for k in names]
    print(f"{int(n)} images in {time.time() - t:.0f}s; {len(names)} areas, {len(area)} units, "
          f"{(~alive).sum()} never vary")
    return prof.T[alive], area[alive], labels, sorted(edges)


def draw(prof, area, labels, edges, cls, title, out):
    n_areas = len(labels)
    cols = math.ceil(math.sqrt(n_areas * 1.5))
    rows = math.ceil(n_areas / cols)
    cell = []
    for i in range(n_areas):  # snake through the grid so consecutive areas stay adjacent
        r, c = divmod(i, cols)
        cell.append((c if r % 2 == 0 else cols - 1 - c, rows - 1 - r))
    centers = np.array(cell, float) * CELL

    t = time.time()
    base = bm.layout(prof)
    print(f"UMAP over {len(prof)} units: {time.time() - t:.0f}s")
    pos = base + centers[area]

    pad = 1.15
    extent = (-pad, centers[:, 0].max() + pad, -pad - 0.25, centers[:, 1].max() + pad)
    h = extent[3] - extent[2]
    bm.GRID = int(min(2400, 260 * h / 2))
    density, smooth = bm.fields(pos, extent, sigma_frac=0.012 * 2.12 / h)

    w = extent[1] - extent[0]
    fig, ax = plt.subplots(figsize=(22, 22 * h / w), facecolor=bm.BG)
    segs = [centers[[a, b]] for a, b in edges if area_has(area, a) and area_has(area, b)]
    ax.add_collection(LineCollection(segs, colors="#8a91a0", alpha=0.18, linewidths=0.8, zorder=0))
    bm.render(ax, pos, prof[:, cls], density, smooth, extent, dot_size=1.2 if len(prof) > 5000 else 4)
    for i, (cx, cy) in enumerate(centers):
        ax.text(cx, cy - 1.12, labels[i], color="#6b7180", fontsize=6.5, ha="center", va="top")
    ax.text(extent[0] + 0.1, extent[3] - 0.1, title, color="#8a91a0", fontsize=14, va="top")
    fig.savefig(out, dpi=125, facecolor=bm.BG, bbox_inches="tight", pad_inches=0.1)
    print(f"saved {out}")


def area_has(area, a):
    return np.any(area == a)


def mnist_mlp():
    from torchvision import datasets, transforms
    from mnist_mlp_graph import load_model

    ds = datasets.MNIST(ROOT / "data", train=False, download=True, transform=transforms.ToTensor())
    return load_model(), torch.utils.data.DataLoader(ds, batch_size=500), [str(d) for d in range(10)], lambda y: y


def resnet18():
    from torchvision import datasets, models, transforms
    from resnet18_brainmap import CLASSES

    torch.set_num_threads(4)
    tf = transforms.Compose([
        transforms.Resize(160), transforms.CenterCrop(160), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(ROOT / "data" / "imagenette" / "imagenette2-160" / "val", tf)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
    return model, torch.utils.data.DataLoader(ds, batch_size=64, num_workers=2), CLASSES, lambda y: y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mnist_mlp", "resnet18"], default="resnet18")
    p.add_argument("--cls", default=None, help="class to light up (default: first class)")
    args = p.parse_args()
    model, loader, names, map_label = {"mnist_mlp": mnist_mlp, "resnet18": resnet18}[args.model]()
    cls = names.index(args.cls) if args.cls else 0

    cache = ROOT / "data" / f"brainmap_any_{args.model}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        prof, area, labels, edges = d["prof"], d["area"], list(d["labels"]), [tuple(e) for e in d["edges"]]
    else:
        prof, area, labels, edges = class_profiles(model.eval(), loader, len(names), map_label)
        np.savez(cache, prof=prof, area=area, labels=np.array(labels, dtype=object), edges=np.array(edges))
    out = ROOT / "assets" / f"brainmap_any_{args.model}_{names[cls].replace(' ', '_')}.png"
    draw(prof, area, labels, edges, cls, f"{args.model}: {names[cls]}", out)


if __name__ == "__main__":
    main()
