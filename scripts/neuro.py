"""Find functional modules in any torch.fx-traceable network and operate on them.

Library:
  Probe(gm, edits)        run the traced graph, optionally record every node's channel activations and
                          apply edits to chosen channels on the fly
  discover(acts, k)       group units that fire together across inputs (no labels needed):
                          z-score per unit -> PCA -> L2-normalize -> k-means
  edit modes on the module's channels:
      "scale": x' = mean + factor * (x - mean)   factor 0 = off (mean-ablation), 1 = untouched, >1 = louder
               (a silent module stays silent: this sharpens what is there, it injects nothing)
      "boost": x' = x + factor * sd              pushes the module on even when the input doesn't drive it
      "blur":  Gaussian blur over space for spatial maps (falls back to scale 0.5 elsewhere)

Unit = one channel of one traced node (rank rule: (N,C,H,W) and (N,F) -> dim 1, (N,T,D) -> last dim).
The input and the final output are not editable.

Demo on ResNet18 / Imagenette (discovery on even images, evaluation on odd ones):
  1. what each module reacts to, and what breaks when it is switched off (accuracy drop per class)
  2. boosting the cleanest specialist module (most selective, and it reacts to the class it breaks)
  3. "keep only one class": greedily switch off every module the class can live without, while the
     network still tells that class apart from the rest (its F1 stays within 5 points)

    python scripts/neuro.py [--k 20] [--keep church]
"""
import argparse
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.fx
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from atlas import crop, region_maps, traced
from brainmap_any import reduce, resnet18
from circuit_map import record
from mnist_mlp_graph import ROOT
from resnet18_brainmap import CLASSES, IMAGENET_IDX

warnings.filterwarnings("ignore")
BG, FG, DIM = "#0b0d12", "#e8ecf4", "#8a91a0"


# ---------------------------------------------------------------------------------------- library
def channel_dim(t):
    return t.dim() - 1 if t.dim() == 3 else 1


def apply_edit(out, chans, mean, factor, mode, sd=None):
    d = channel_dim(out)
    shape = [1] * out.dim()
    shape[d] = len(chans)
    sel = out.index_select(d, chans)
    m = mean.view(shape).to(out.dtype)
    if mode == "blur" and out.dim() == 4:
        k = torch.exp(-0.5 * (torch.arange(-4, 5, dtype=out.dtype) / 2.0) ** 2)
        k = (k[:, None] * k[None, :]) / k.sum() ** 2
        new = F.conv2d(F.pad(sel, (4, 4, 4, 4), mode="replicate"), k.expand(len(chans), 1, 9, 9), groups=len(chans))
    elif mode == "boost":
        new = sel + factor * sd.view(shape).to(out.dtype)
    else:
        new = m + (0.5 if mode == "blur" else factor) * (sel - m)
    return out.index_copy(d, chans, new)


class Probe(torch.fx.Interpreter):
    """edits: {node_name: (channel LongTensor, mean FloatTensor, factor, mode, sd FloatTensor)}"""

    def __init__(self, gm, edits=None, record=False):
        super().__init__(gm)
        self.edits, self.recording, self.record = edits or {}, record, {}

    def run_node(self, n):
        out = super().run_node(n)
        if n.name in self.edits:
            out = apply_edit(out, *self.edits[n.name])
        if self.recording and n.op != "output":
            r = reduce(out)
            if r is not None:
                self.record[n.name] = r.detach()
        return out


def make_edits(units, unit_node, unit_chan, node_names, mean, factor=0.0, mode="scale", sd=None):
    edits = {}
    for node in np.unique(unit_node[units]):
        u = units[unit_node[units] == node]
        edits[node_names[node]] = (torch.as_tensor(unit_chan[u]), torch.as_tensor(mean[u]), factor, mode,
                                   None if sd is None else torch.as_tensor(sd[u]))
    return edits


def discover(acts, k, seed=0):
    """acts: (inputs, units), units already filtered to ones that vary. Returns a module id per unit."""
    z = (acts - acts.mean(0)) / acts.std(0)
    f = PCA(min(50, len(acts) - 1), random_state=seed).fit_transform(z.T)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return KMeans(k, n_init=10, random_state=seed).fit_predict(f)


# ------------------------------------------------------------------------------------------- demo
def predict(gm, ds, idx, edits=None, batch=100):
    preds = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            x = torch.stack([ds[i][0] for i in idx[s:s + batch]])
            preds.append(Probe(gm, edits).run(x)[:, IMAGENET_IDX].argmax(1))
    return torch.cat(preds).numpy()


def per_class_acc(pred, y):
    return np.array([(pred[y == c] == c).mean() for c in range(len(CLASSES))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--keep", default="church", choices=CLASSES)
    p.add_argument("--per-class", type=int, default=60, help="evaluation images per class")
    args = p.parse_args()

    from torchvision import datasets, transforms
    model, loader, _, _ = resnet18()
    ds = loader.dataset
    show = datasets.ImageFolder(ds.root, transforms.Compose(
        [transforms.Resize(160), transforms.CenterCrop(160), transforms.ToTensor()]))
    gm = traced(model)

    cache = ROOT / "data" / "circuit_map_resnet18.npz"
    if cache.exists():
        d = np.load(cache)
        acts, y = d["acts"], d["y"]
        unit_node = d["unit_node"]
    else:
        acts, y, unit_node, *_ = record(model, loader)
    rec = Probe(gm, record=True)
    with torch.no_grad():
        rec.run(ds[0][0][None])
    node_names, widths = list(rec.record), [t.shape[1] for t in rec.record.values()]
    assert sum(widths) == acts.shape[1]
    unit_chan = np.concatenate([np.arange(w) for w in widths])

    disc = np.arange(0, len(y), 2)
    rng = np.random.default_rng(0)
    ev = np.concatenate([rng.choice(np.flatnonzero(y[1::2] == c) * 2 + 1, args.per_class, replace=False)
                         for c in range(len(CLASSES))])
    y_ev = y[ev]

    a = acts[disc].astype(np.float32)
    mean_all = acts.astype(np.float32).mean(0)
    editable = (unit_node > 0) & (unit_node < unit_node.max())
    units = np.flatnonzero(editable & (a.std(0) > 1e-6 * (1 + np.abs(a.mean(0)))))
    t = time.time()
    mod = discover(a[:, units], args.k)
    print(f"discovered {args.k} modules over {len(units)} units from {len(disc)} images in {time.time() - t:.0f}s")

    # order modules by where they sit in the network, early -> late
    depth_rank = np.argsort([np.median(unit_node[units[mod == m]]) for m in range(args.k)])
    mod = np.argsort(depth_rank)[mod]
    members = [units[mod == m] for m in range(args.k)]
    z = (a[:, units] - a[:, units].mean(0)) / a[:, units].std(0)
    score = np.stack([z[:, mod == m].mean(1) for m in range(args.k)], 1)

    base_pred = predict(gm, ds, ev)
    base = per_class_acc(base_pred, y_ev)
    print(f"baseline accuracy {base.mean():.1%} on {len(ev)} held-out images")
    dcache = ROOT / "data" / f"neuro_modules_resnet18_k{args.k}.npz"
    if dcache.exists():
        drop = np.load(dcache)["drop"]
    else:
        t = time.time()
        drop = np.zeros((args.k, len(CLASSES)))
        for m in range(args.k):
            acc = per_class_acc(predict(gm, ds, ev, make_edits(members[m], unit_node, unit_chan, node_names, mean_all)), y_ev)
            drop[m] = base - acc
        np.savez(dcache, drop=drop)
        print(f"switched off each module in turn: {time.time() - t:.0f}s")

    patches = []
    for m in range(args.k):
        best = disc[np.argsort(-score[:, m])[:4]]
        heat = region_maps(gm, ds, best, members[m], unit_node, unit_chan, node_names, mean_all, acts.astype(np.float32).std(0))
        patches.append([crop(show[i][0], None if heat is None else heat[j]) for j, i in enumerate(best)])

    first_stage = []
    stage_of_node = {}
    for i, n in enumerate(node_names):
        mods = dict(gm.named_modules())
        tgt = next((nd.target for nd in gm.graph.nodes if nd.name == n), "")
        stage_of_node[i] = str(tgt).split(".")[0] if isinstance(tgt, str) and tgt in mods else None
    last = "stem"
    for i in range(len(node_names)):
        stage_of_node[i] = stage_of_node[i] if stage_of_node[i] not in (None, "conv1", "bn1", "relu", "maxpool") else (
            "stem" if stage_of_node[i] else last)
        last = stage_of_node[i]
    for m in range(args.k):
        st = [stage_of_node[n] for n in unit_node[members[m]]]
        names, counts = np.unique(st, return_counts=True)
        top2 = names[np.argsort(-counts)][:2]
        first_stage.append(" + ".join(top2))

    # ---- boost the cleanest specialist: breaks one class, and that class is what it reacts to most
    sd_all = acts.astype(np.float32).std(0)
    prefers = np.array([np.argmax([score[y[disc] == c, m].mean() for c in range(len(CLASSES))]) for m in range(args.k)])
    selectivity = drop.max(1) - (drop.sum(1) - drop.max(1)) / (len(CLASSES) - 1)
    selectivity[drop.argmax(1) != prefers] = -np.inf
    spec = int(np.argmax(selectivity))
    target = drop[spec].argmax()
    others = ev[y_ev != target]
    boost_res = []
    for b in (0.0, 1.0, 2.0, 3.0):
        e = make_edits(members[spec], unit_node, unit_chan, node_names, mean_all, factor=b, mode="boost", sd=sd_all)
        boost_res.append((b, np.mean(predict(gm, ds, others, e) == target)))
        print(f"M{spec + 1} boost +{b:g} sd: {boost_res[-1][1]:.0%} of non-{CLASSES[target]} images now called {CLASSES[target]}")

    # ---- keep only one class: switch off every module it can live without, as long as the network
    # still tells that class apart (F1 for the class within 5 points; recall alone is gamed by "everything is X")
    keep = CLASSES.index(args.keep)

    def f1(pred):
        tp = np.sum((pred == keep) & (y_ev == keep))
        return 2 * tp / max(np.sum(pred == keep) + np.sum(y_ev == keep), 1)

    base_f1, off = f1(base_pred), []
    for m in np.argsort(drop[:, keep]):
        trial = off + [m]
        edits = make_edits(np.concatenate([members[i] for i in trial]), unit_node, unit_chan, node_names, mean_all)
        if f1(predict(gm, ds, ev, edits)) >= base_f1 - 0.05:
            off = trial
    edits = make_edits(np.concatenate([members[i] for i in off]), unit_node, unit_chan, node_names, mean_all) if off else None
    spec_pred = predict(gm, ds, ev, edits)
    spec_acc = per_class_acc(spec_pred, y_ev)
    frac = sum(len(members[i]) for i in off) / len(units)
    keep_txt = (f"keep only '{args.keep}': {len(off)} of {args.k} modules off ({frac:.0%} of units), "
                f"{args.keep} F1 {base_f1:.0%} -> {f1(spec_pred):.0%}, other classes {np.delete(base, keep).mean():.0%} -> "
                f"{np.delete(spec_acc, keep).mean():.0%} accuracy; switched off: "
                + ", ".join(f"M{i + 1}" for i in sorted(off)))
    print(keep_txt)

    # ---- figure: one row per module
    H = 0.62 * args.k + 3.4
    fig = plt.figure(figsize=(16, H), facecolor=BG)
    row_h = 0.62 / H
    top = 1 - 1.5 / H
    fig.text(0.02, 1 - 0.35 / H, f"ResNet18: {args.k} modules found from activations alone, and what breaks when each is switched off",
             color=FG, fontsize=14, va="top")
    fig.text(0.02, 1 - 0.75 / H, "reacts to: images that drive the module hardest, cropped at its peak.   "
             "cells: accuracy lost on each class with the module off (mean-ablated), held-out images",
             color=DIM, fontsize=9.5, va="top")
    hm = fig.add_axes([0.47, top - args.k * row_h, 0.42, args.k * row_h])
    hm.imshow(drop * 100, cmap="magma", vmin=0, vmax=max(60, drop.max() * 100), aspect="auto")
    for m in range(args.k):
        for c in range(len(CLASSES)):
            v = drop[m, c] * 100
            if v >= 10:
                hm.text(c, m, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="black" if v > 35 else FG)
    hm.set_xticks(range(len(CLASSES)))
    hm.set_xticklabels(CLASSES, rotation=35, ha="left", color=DIM, fontsize=9)
    hm.xaxis.tick_top()
    hm.set_yticks([])
    for sp in hm.spines.values():
        sp.set_visible(False)
    hm.tick_params(length=0)
    for m in range(args.k):
        yc = top - (m + 0.5) * row_h
        fig.text(0.02, yc, f"M{m + 1}", color=FG, fontsize=11, weight="bold", va="center")
        fig.text(0.055, yc, f"{len(members[m])} units\n{first_stage[m]}", color=DIM, fontsize=7.5, va="center")
        for j, img in enumerate(patches[m]):
            ax = fig.add_axes([0.14 + j * 0.075, yc - row_h * 0.45, 0.07, row_h * 0.9])
            ax.imshow(img)
            ax.axis("off")
        fig.text(0.9, yc, f"{drop[m].mean() * 100:.0f}% avg", color=DIM, fontsize=8, va="center")
    yb = top - args.k * row_h - 0.25 / H
    best_b, best_v = max(boost_res[1:], key=lambda r: r[1])
    fig.text(0.02, yb, f"boost M{spec + 1} on non-{CLASSES[target]} images: at +{best_b:g} sd {best_v:.0%} are now called "
             f"{CLASSES[target]} (was {boost_res[0][1]:.0%}); harder pushes " + ", ".join(
                 f"+{b:g} sd {v:.0%}" for b, v in boost_res[1:] if b != best_b) + " break the network instead",
             color=FG, fontsize=10, va="top")
    fig.text(0.02, yb - 0.3 / H, keep_txt, color=FG, fontsize=10, va="top", wrap=True)
    out = ROOT / "assets" / "neuro_modules_resnet18.png"
    fig.savefig(out, dpi=110, facecolor=BG)
    print(f"saved {out}")
    np.savez(ROOT / "data" / "neuro_modules_resnet18.npz", units=units, mod=mod, drop=drop, base=base,
             unit_node=unit_node, unit_chan=unit_chan, node_names=np.array(node_names))


if __name__ == "__main__":
    main()
