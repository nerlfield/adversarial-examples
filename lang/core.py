"""Shared numba primitives: hashed context tables over a compact alphabet."""
import numpy as np
from numba import njit

S_BITS = 20
S = 1 << S_BITS
MASK = S - 1
FLOOR = 1e-6


@njit(cache=True)
def ctx_slot(X, i, order, salt):
    h = np.int64(salt * 2654435761 + order * 97)
    for k in range(1, order + 1):
        c = X[i - k] if i - k >= 0 else 255
        h = (h * 1000003 + c + 1) & 0x7FFFFFFFFFFF
    h ^= h >> 17
    h = (h * 0x2545F491) & 0x7FFFFFFFFFFF
    return h & MASK


@njit(cache=True)
def wb_blend(T, tot, uniq, slots, maxo, A, out):
    """Witten-Bell interpolation from order 0 up to maxo; T[o, slot, A]."""
    for a in range(A):
        out[a] = 1.0 / A
    for o in range(maxo + 1):
        s = slots[o]
        n = tot[o, s]
        if n <= 0:
            continue
        u = uniq[o, s]
        lam = n / (n + u)
        for a in range(A):
            out[a] = lam * T[o, s, a] / n + (1 - lam) * out[a]


@njit(cache=True)
def safe_bits(p):
    return -np.log2(max(p, FLOOR))
