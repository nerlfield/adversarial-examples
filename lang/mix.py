"""Stage 2: an ecosystem. Saved per-char probabilities of each learner become traders in a Kelly market.
Exact and prequential: p_mix(x_i) = sum_k w_k p_k(x_i), weights depend only on the past.
Weights are regional (one wallet per previous char) with a small wealth tax (fixed share).
Also reports each learner's marginal value: how much worse the ecosystem gets without it."""
import json
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench import OUT, load, metrics  # noqa: E402


@njit(cache=True)
def kelly(P, region, nreg, tax):
    N, K = P.shape
    W = np.ones((nreg, K)) / K
    bits = np.zeros(N)
    for i in range(N):
        r = region[i]
        px = 0.0
        for k in range(K):
            px += W[r, k] * P[i, k]
        bits[i] = -np.log2(px)
        s = 0.0
        for k in range(K):
            W[r, k] *= P[i, k] / px
            s += W[r, k]
        for k in range(K):
            W[r, k] = (1 - tax) * W[r, k] / s + tax / K
    return bits


def ecosystem(names, X, A, tax=0.002):
    P = np.stack([2.0 ** -np.load(OUT / f"{n}_bits.npy").astype(np.float64) for n in names], 1)
    region = np.concatenate([[0], X[:-1]]).astype(np.int64)
    return kelly(P, region, A, tax)


if __name__ == "__main__":
    X, A, _ = load()
    names = sys.argv[1:] or sorted(p.stem[:-5] for p in OUT.glob("*_bits.npy"))
    names = [n for n in names if (OUT / f"{n}_bits.npy").exists()]
    full = ecosystem(names, X, A)
    m = metrics(full)
    print(f"ecosystem of {len(names)}: total {m['bpc_total']:.3f}  1M-2M {m['bpc_1000k-2000k']:.3f}  "
          f"reach1.8 {m['reach_1.8']}  reach1.6 {m['reach_1.6']}")
    rows = []
    for n in names:
        rest = [k for k in names if k != n]
        b = ecosystem(rest, X, A)
        rows.append((b.mean() - full.mean(), n))
    for d, n in sorted(rows, reverse=True):
        print(f"  without {n:24s} +{d:.4f} bpc")
    json.dump({"members": names, **m}, open(OUT / "ecosystem.json.txt", "w"), indent=1)
