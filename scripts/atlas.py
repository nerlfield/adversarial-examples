"""Brain atlas of a classifier: parcellate units into regions, show what each region reacts to and
how much each region contributes to a chosen output. Generic over torch.fx-traceable models.

  regions      units (channels of every traced node except the final output) that fire together across
               images: z-scored per-image activations -> PCA -> 2-D UMAP -> k-means. Numbered early -> late.
  reacts to    the images that drive the region hardest, cropped where the region's activation peaks
  contributes  gradient x activation of the class logit, summed over a region's units, on that class's
               images; shown as the region's share of all evidence pushing toward the class
               (and, for the region arguing most against it, its share of the evidence against)
  generic      regions whose response the class explains little of (between-class variance / total
               variance of the region's response, eta^2, well below the other regions): the "default network"

    python scripts/atlas.py --cls springer
"""
import argparse
import colorsys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.fx
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from brainmap_any import reduce, resnet18
from circuit_map import record
from mnist_mlp_graph import ROOT
from resnet18_brainmap import CLASSES, IMAGENET_IDX

warnings.filterwarnings("ignore")
BG, FG, DIM = "#0b0d12", "#e8ecf4", "#8a91a0"
K = 16
PATCH = 72


class Keep(torch.fx.Interpreter):
    """Runs the traced graph and keeps every recorded node's full output tensor."""

    def run_node(self, n):
        out = super().run_node(n)
        if n.op != "output" and reduce(out) is not None:
            if out.requires_grad:
                out.retain_grad()
            self.keep[n.name] = out
        return out


def traced(model):
    for m in model.modules():  # in-place ops would overwrite tensors we need gradients for
        if hasattr(m, "inplace"):
            m.inplace = False
    return torch.fx.symbolic_trace(model.eval())


def attribution(gm, dataset, labels, logit_idx, n_classes, per_class=120, batch=16):
    """Mean gradient x activation of each unit for its own class logit, per class: (n_classes, units)."""
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False) for c in range(n_classes)])
    rec, total, t = Keep(gm), None, time.time()
    for s in range(0, len(pick), batch):
        idx = pick[s:s + batch]
        x = torch.stack([dataset[i][0] for i in idx]).requires_grad_(True)
        y = torch.as_tensor(labels[idx])
        rec.keep = {}
        logits = rec.run(x)
        logits[torch.arange(len(idx)), torch.as_tensor(logit_idx)[y]].sum().backward()
        parts = []
        for out in rec.keep.values():
            g = out * out.grad
            parts.append(g if g.dim() == 2 else g.sum(1) if g.dim() == 3 else g.sum((2, 3)))
        a = torch.cat(parts, 1).detach().double()
        onehot = F.one_hot(y, n_classes).double()
        total = onehot.T @ a if total is None else total + onehot.T @ a
    print(f"attribution over {len(pick)} images: {time.time() - t:.0f}s")
    return (total / per_class).numpy()


def region_maps(gm, dataset, images, units, unit_node, unit_chan, node_names, mean, sd):
    """Where in each image a set of units fires: channel-normalized activation, averaged, at image size."""
    x = torch.stack([dataset[i][0] for i in images])
    rec = Keep(gm)
    rec.keep = {}
    with torch.no_grad():
        rec.run(x)
    size = x.shape[-2:]
    acc, n = torch.zeros(len(images), *size), 0
    for node in np.unique(unit_node[units]):
        out = rec.keep[node_names[node]]
        if out.dim() != 4:
            continue
        u = units[unit_node[units] == node]
        t = (out[:, unit_chan[u]] - torch.as_tensor(mean[u])[:, None, None]) / torch.as_tensor(sd[u])[:, None, None]
        acc += F.interpolate(t.mean(1, keepdim=True).float(), size=size, mode="bilinear")[:, 0] * len(u)
        n += len(u)
    return acc / n if n else None


def crop(img, heat):
    h, w = img.shape[1:]
    if heat is None:
        return img.permute(1, 2, 0).numpy()
    cy, cx = np.unravel_index(heat.argmax().item(), heat.shape)
    y0 = int(np.clip(cy - PATCH // 2, 0, h - PATCH))
    x0 = int(np.clip(cx - PATCH // 2, 0, w - PATCH))
    return img[:, y0:y0 + PATCH, x0:x0 + PATCH].permute(1, 2, 0).numpy()


def palette(k):
    return [colorsys.hsv_to_rgb((i * 7 % k) / k, 0.5, 0.92) for i in range(k)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cls", default="springer", choices=CLASSES)
    args = p.parse_args()
    c = CLASSES.index(args.cls)

    from torchvision import datasets, transforms
    model, loader, _, _ = resnet18()
    norm_ds = loader.dataset
    show_ds = datasets.ImageFolder(norm_ds.root, transforms.Compose(
        [transforms.Resize(160), transforms.CenterCrop(160), transforms.ToTensor()]))
    gm = traced(model)

    cache = ROOT / "data" / "circuit_map_resnet18.npz"
    if cache.exists():
        d = np.load(cache)
        acts, y, unit_node, depth, top = d["acts"], d["y"], d["unit_node"], d["depth"], d["top"]
    else:
        acts, y, unit_node, depth, _, top = record(model, loader)
    top = top.copy()
    for i in range(1, len(top)):
        if not top[i]:
            top[i] = top[i - 1]
    top[top == ""] = "input"
    # recorded node order = execution order of nodes whose output reduce() accepts; recover it from a dry run
    rec = Keep(gm)
    rec.keep = {}
    with torch.no_grad():
        rec.run(norm_ds[0][0][None])
    node_names = list(rec.keep)
    widths = [t.shape[1] for t in rec.keep.values()]
    assert sum(widths) == acts.shape[1], "recorded units don't match the cached activations"
    unit_chan = np.concatenate([np.arange(w) for w in widths])

    acache = ROOT / "data" / f"atlas_attr_resnet18.npz"
    if acache.exists():
        attr = np.load(acache)["attr"]
    else:
        attr = attribution(gm, norm_ds, y, IMAGENET_IDX, len(CLASSES))
        np.savez(acache, attr=attr)

    a32 = acts.astype(np.float32)
    mean, sd = a32.mean(0), a32.std(0)
    out_node = unit_node.max()
    units = np.flatnonzero((sd > 1e-6 * (1 + np.abs(mean))) & (unit_node != out_node))
    Z = (a32[:, units] - mean[units]) / sd[units]
    del a32

    lcache = ROOT / "data" / "atlas_layout_resnet18.npz"
    if lcache.exists():
        d = np.load(lcache)
        pos, lab = d["pos"], d["lab"]
    else:
        import umap
        t = time.time()
        feats = PCA(50, random_state=0).fit_transform(Z.T)
        pos = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(feats)
        lab = KMeans(K, n_init=10, random_state=0).fit_predict(pos)
        order = np.argsort([np.median(depth[unit_node[units][lab == k]]) for k in range(K)])  # early -> late
        lab = np.argsort(order)[lab]
        np.savez(lcache, pos=pos, lab=lab)
        print(f"parcellation of {len(units)} units into {K} regions: {time.time() - t:.0f}s")

    # Region statistics
    net = np.stack([attr[:, units[lab == k]].sum(1) for k in range(K)], 1)  # (classes, regions), signed
    pos_total = np.clip(net, 0, None).sum(1, keepdims=True)
    neg_total = np.clip(-net, 0, None).sum(1, keepdims=True)
    share = np.where(net > 0, net / pos_total, -net / neg_total * -1)  # + share of evidence for, - share against
    score = np.stack([Z[:, lab == k].mean(1) for k in range(K)], 1)  # (images, regions)
    cls_mean = np.stack([score[y == cc].mean(0) for cc in range(len(CLASSES))])
    eta2 = (np.bincount(y, minlength=len(CLASSES))[:, None] * (cls_mean - score.mean(0)) ** 2).sum(0) \
        / ((score - score.mean(0)) ** 2).sum(0)
    generic = eta2 < 0.5 * np.median(eta2)
    print("eta^2 per region:", np.round(eta2, 2))
    first_at = {}
    for i, name in enumerate(top):
        first_at.setdefault(name, i)
    stages = []
    for k in range(K):
        names, counts = np.unique(top[unit_node[units][lab == k]], return_counts=True)
        keep = names[np.argsort(-counts)][: (np.cumsum(np.sort(counts)[::-1]) / counts.sum() < 0.8).sum() + 1]
        keep = sorted(keep, key=lambda n: first_at[n])
        stages.append(keep[0] if len(keep) == 1 else f"{keep[0]} → {keep[-1]}")
    print("region  units  stages            generic  biggest contribution")
    patches = []
    for k in range(K):
        best = np.argsort(-score[:, k])[:5]
        heat = region_maps(gm, norm_ds, best, units[lab == k], unit_node, unit_chan, node_names, mean, sd)
        patches.append([crop(show_ds[i][0], None if heat is None else heat[j]) for j, i in enumerate(best)])
        print(f"R{k + 1:<5d} {(lab == k).sum():6d}  {stages[k]:17s} {'yes' if generic[k] else '':8s} "
              f"{share[:, k].max():.0%} of the evidence for {CLASSES[share[:, k].argmax()]}")

    cols = palette(K)
    centers = np.array([np.median(pos[lab == k], 0) for k in range(K)])

    def draw_map(ax, colors, alphas):
        ax.set_facecolor(BG)
        ax.scatter(*pos.T, s=1.2, c=[colors[l] for l in lab], alpha=None, edgecolors="none",
                   linewidths=0) if alphas is None else None
        if alphas is not None:
            rgba = np.array([(*colors[l][:3], alphas[l]) for l in lab])
            ax.scatter(*pos.T, s=1.2, c=rgba, edgecolors="none")
        for k, (cx, cy) in enumerate(centers):
            ax.text(cx, cy, f"R{k + 1}", color=FG, fontsize=11, ha="center", va="center", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.6))
        ax.set_aspect("equal")
        ax.axis("off")

    # ---- Figure 1: the atlas -------------------------------------------------------------------
    fig = plt.figure(figsize=(26, 13), facecolor=BG)
    draw_map(fig.add_axes([0.0, 0.03, 0.36, 0.9]), cols, None)
    fig.text(0.01, 0.97, "ResNet18 atlas: regions of units that fire together, and what drives them",
             color=FG, fontsize=17, va="top")
    for k in range(K):
        r, cc = divmod(k, 4)
        x0, y0 = 0.38 + cc * 0.155, 0.70 - r * 0.225
        best_c = share[:, k].argmax()
        tag = "generic: barely depends on the class" if generic[k] else \
            f"{share[best_c, k]:.0%} of the evidence for {CLASSES[best_c]}"
        fig.text(x0, y0 + 0.155, f"R{k + 1}", color=cols[k], fontsize=13, weight="bold", va="top")
        fig.text(x0 + 0.024, y0 + 0.155, f"{stages[k]} · {(lab == k).sum()} units", color=FG, fontsize=10, va="top")
        fig.text(x0 + 0.024, y0 + 0.133, tag, color="#ffd27a" if not generic[k] else DIM, fontsize=9.5, va="top")
        for j, img in enumerate(patches[k][:4]):
            ax = fig.add_axes([x0 + j * 0.0375, y0 + 0.02, 0.035, 0.035 * 26 / 13])
            ax.imshow(img)
            ax.axis("off")
    out = ROOT / "assets" / "atlas_resnet18.png"
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"saved {out}")

    # ---- Figure 2: what drives one output ------------------------------------------------------
    s = share[c]
    ranked = [k for k in np.argsort(-s) if s[k] > 0][:3]
    against = int(np.argmin(s)) if s.min() < 0 else None
    fig = plt.figure(figsize=(22, 11), facecolor=BG)
    hot = plt.get_cmap("inferno")
    vmax = s.max()
    cool = (0.36, 0.62, 1.0)
    colors = [hot(0.25 + 0.75 * max(v, 0) / vmax) if v > 0 else cool if k == against else (0.35, 0.38, 0.45)
              for k, v in enumerate(s)]
    alphas = [0.9 if k in ranked or k == against else 0.15 for k in range(K)]
    draw_map(fig.add_axes([0.0, 0.03, 0.45, 0.88]), colors, alphas)
    fig.text(0.01, 0.97, f"What drives the '{args.cls}' output", color=FG, fontsize=19, va="top")
    fig.text(0.01, 0.925, "share of the evidence each region adds (gradient × activation, on this class's images)",
             color=DIM, fontsize=11, va="top")
    rows = [(k, hot(0.25 + 0.75 * s[k] / vmax), f"{s[k]:.0%} of the evidence for", s[k] / vmax) for k in ranked]
    if against is not None:
        rows.append((against, cool, f"{-s[against]:.0%} of the evidence against", -s[against]))
    for row, (k, colr, text, frac) in enumerate(rows):
        y0 = 0.72 - row * 0.225
        fig.text(0.48, y0 + 0.17, f"R{k + 1}", color=colr, fontsize=18, weight="bold", va="top")
        fig.text(0.52, y0 + 0.17, text, color=FG, fontsize=14, va="top")
        fig.text(0.52, y0 + 0.135, f"{stages[k]} · {(lab == k).sum()} units"
                 + (" · generic" if generic[k] else ""), color=DIM, fontsize=11, va="top")
        bar = fig.add_axes([0.48, y0 + 0.095, 0.2 * frac, 0.012])
        bar.set_facecolor(colr)
        bar.set_xticks([]), bar.set_yticks([])
        for sp in bar.spines.values():
            sp.set_visible(False)
        for j, img in enumerate(patches[k]):
            ax = fig.add_axes([0.70 + j * 0.058, y0 + 0.02, 0.055, 0.055 * 22 / 11])
            ax.imshow(img)
            ax.axis("off")
    out = ROOT / "assets" / f"atlas_resnet18_{args.cls.replace(' ', '_')}.png"
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
