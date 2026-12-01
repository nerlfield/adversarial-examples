"""Unit-level version of "keep only one class": mean-ablate the units least important for the class
(|gradient x activation|, from atlas.py) and see how far you can go. Needs neuro.py and atlas.py caches."""
import sys; sys.path.insert(0, ".")
import numpy as np, torch, warnings; warnings.filterwarnings("ignore")
from neuro import make_edits, predict, per_class_acc, traced
from brainmap_any import resnet18
from mnist_mlp_graph import ROOT
from resnet18_brainmap import CLASSES
model, loader, _, _ = resnet18(); ds = loader.dataset; gm = traced(model)
d = np.load(ROOT / "data" / "neuro_modules_resnet18.npz", allow_pickle=True)
units, unit_node, unit_chan, node_names = d["units"], d["unit_node"], d["unit_chan"], list(d["node_names"])
c = np.load(ROOT / "data" / "circuit_map_resnet18.npz"); acts, y = c["acts"], c["y"]
attr = np.load(ROOT / "data" / "atlas_attr_resnet18.npz")["attr"]
mean_all = acts.astype(np.float32).mean(0)
rng = np.random.default_rng(0)
ev = np.concatenate([rng.choice(np.flatnonzero(y[1::2] == k) * 2 + 1, 60, replace=False) for k in range(10)])
y_ev = y[ev]
for keep_name in ["church", "springer"]:
    keep = CLASSES.index(keep_name)
    imp = np.abs(attr[keep, units])
    order = units[np.argsort(imp)]          # least important for this class first
    def f1(pred):
        tp = np.sum((pred == keep) & (y_ev == keep)); return 2 * tp / max(np.sum(pred == keep) + np.sum(y_ev == keep), 1)
    print(keep_name, "baseline F1", round(f1(predict(gm, ds, ev)), 3))
    for frac in [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]:
        off = order[: int(frac * len(units))]
        pred = predict(gm, ds, ev, make_edits(off, unit_node, unit_chan, node_names, mean_all))
        acc = per_class_acc(pred, y_ev)
        print(f"  off {frac:.0%} least-important units: {keep_name} F1 {f1(pred):.0%}, recall {acc[keep]:.0%}, others acc {np.delete(acc, keep).mean():.0%}")
