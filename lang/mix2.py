"""Two-level market: regional exchanges keyed by previous char and by previous two chars, plus a global
one; an exchange of exchanges mixes them, also by Kelly betting."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench import OUT, load, metrics  # noqa: E402


@njit(cache=True)
def two_level(P, r1, r2, n1, n2, tax):
    N, K = P.shape
    W0 = np.ones(K) / K
    W1 = np.ones((n1, K)) / K
    W2 = np.ones((n2, K)) / K
    V = np.ones(3) / 3
    bits = np.zeros(N)
    q = np.zeros(3)
    for i in range(N):
        a, b = r1[i], r2[i]
        q[0] = (W0 * P[i]).sum() / W0.sum()
        q[1] = (W1[a] * P[i]).sum() / W1[a].sum()
        q[2] = (W2[b] * P[i]).sum() / W2[b].sum()
        px = (V * q).sum() / V.sum()
        bits[i] = -np.log2(px)
        V *= q / px
        V = 0.999 * V / V.sum() + 0.001 / 3
        for Wr in (W0, W1[a], W2[b]):
            s = 0.0
            pr = (Wr * P[i]).sum() / Wr.sum()
            for k in range(K):
                Wr[k] *= P[i, k] / pr
                s += Wr[k]
            for k in range(K):
                Wr[k] = (1 - tax) * Wr[k] / s + tax / K
    return bits


if __name__ == "__main__":
    X, A, _ = load()
    names = sys.argv[1:]
    P = np.stack([2.0 ** -np.load(OUT / f"{n}_bits.npy").astype(np.float64) for n in names], 1)
    r1 = np.concatenate([[0], X[:-1]]).astype(np.int64)
    r2 = (np.concatenate([[0, 0], X[:-2]]).astype(np.int64) * A + r1) % (A * A)
    from mix import kelly
    one = kelly(P, r1, A, 0.002)
    two = two_level(P, r1, r2, A, A * A, 0.002)
    for name, b in (("one-level (prev char)", one), ("two-level", two)):
        m = metrics(b)
        print(f"{name:24s} total {m['bpc_total']:.4f}  1M-2M {m['bpc_1000k-2000k']:.4f}")
