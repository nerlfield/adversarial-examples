"""Functional brain map for ResNet18, same recipe as the MNIST MLP version.

Unit = one channel after each ReLU (spatially averaged, since a conv channel is one feature detector
replicated over the image), plus the 1000 output classes. Profiles = mean z-scored response to each
of the 10 Imagenette classes; layout = UMAP with correlation distance; color = contrast for one class.

Data: Imagenette validation set (3925 ImageNet images, 10 classes), expected at
data/imagenette/imagenette2-160 (https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz).
"""
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, models, transforms

import mnist_mlp_brainmap as bm
from mnist_mlp_graph import ROOT

warnings.filterwarnings("ignore")
CLASSES = ["tench", "springer", "cassette player", "chain saw", "church",
           "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]
IMAGENET_IDX = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
CACHE = ROOT / "data" / "resnet18_imagenette_acts.npz"
STAGES = ["stem", "layer1", "layer2", "layer3", "layer4", "outputs"]


def collect():
    if CACHE.exists():
        d = np.load(CACHE)
        return d["acts"], d["y"], d["depth"]
    torch.set_num_threads(4)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
    tf = transforms.Compose([
        transforms.Resize(160), transforms.CenterCrop(160), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(ROOT / "data" / "imagenette" / "imagenette2-160" / "val", tf)

    captured = []
    hook = lambda m, i, o: captured.append(o.mean((2, 3)))  # one value per channel
    relus = [model.relu] + [b.relu for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for b in layer]
    for r in relus:
        r.register_forward_hook(hook)  # block ReLUs fire twice per block (mid-block and after the residual add)

    feats, labels, correct = [], [], 0
    t = time.time()
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(ds, batch_size=64, num_workers=2):
            captured.clear()
            logits = model(x)
            correct += (logits[:, IMAGENET_IDX].argmax(1) == y).sum().item()
            feats.append(torch.cat(captured + [logits.softmax(1)], 1))
            labels.append(y)
    depth = np.concatenate([np.full(c.shape[1], i) for i, c in enumerate(captured)] + [np.full(1000, len(captured))])
    print(f"forward passes: {len(ds)} images in {time.time() - t:.0f}s on CPU, "
          f"{correct / len(ds):.1%} correct among the 10 classes")
    acts, y = torch.cat(feats).numpy(), torch.cat(labels).numpy()
    np.savez(CACHE, acts=acts, y=y, depth=depth)
    return acts, y, depth


def selectivity():
    """Per-class mean z-scored response of every unit that ever fires, and its ReLU-call depth."""
    acts, y, depth = collect()
    sd = acts.std(0)
    alive = sd > 1e-6
    z = (acts - acts.mean(0)) / np.where(alive, sd, 1)
    return np.stack([z[y == c].mean(0) for c in range(10)], 1)[alive], depth[alive], alive


def stage_of(depth: np.ndarray) -> np.ndarray:
    """ReLU-call depth -> stage index: 0 stem, 1-4 layer1..layer4 (4 ReLU calls each), 5 outputs."""
    return np.where(depth == 0, 0, np.minimum((depth - 1) // 4 + 1, 5))


def main():
    profiles, depth, alive = selectivity()
    print(f"{alive.sum()} units mapped ({(depth < depth.max()).sum()} channels + {(depth == depth.max()).sum()} outputs), "
          f"{(~alive).sum()} never fire")

    t = time.time()
    pos = bm.layout(profiles)
    print(f"UMAP layout: {time.time() - t:.0f}s")
    extent = 1.06
    density, smooth = bm.fields(pos, extent)

    fig, axs = plt.subplots(3, 4, figsize=(20, 15.6), facecolor=bm.BG)
    ax = axs.flat[0]
    ax.set_facecolor(bm.BG)
    ax.scatter(*pos.T, s=2, c=depth, cmap="viridis", edgecolors="none")
    ax.set_xlim(-extent, extent); ax.set_ylim(-extent, extent); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.04, 0.96, "depth: early → late", transform=ax.transAxes, color="#8a91a0", fontsize=15, va="top")
    for c, ax in enumerate(axs.flat[1:11]):
        bm.render(ax, pos, profiles[:, c], density, smooth, extent, dot_size=2)
        ax.text(0.04, 0.96, CLASSES[c], transform=ax.transAxes, color="#8a91a0", fontsize=15, va="top")
    axs.flat[11].set_visible(False)
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    out = ROOT / "assets" / "resnet18_brainmap.png"
    fig.savefig(out, dpi=110, facecolor=bm.BG)
    print(f"saved {out}")

    # Are areas coherent? Share of each unit's 10 nearest map neighbours that prefer the same class.
    from sklearn.neighbors import NearestNeighbors

    hot = profiles.argmax(1)
    early = depth <= np.quantile(depth, 0.5)
    nb = NearestNeighbors(n_neighbors=11).fit(pos).kneighbors(pos, return_distance=False)[:, 1:]
    print("neighbours preferring the same class:")
    agree = (hot[nb] == hot[:, None]).mean(1)
    print(f"  early half {agree[early].mean():.2f}, late half {agree[~early].mean():.2f}, chance 0.10")


if __name__ == "__main__":
    main()
