"""Immune-repertoire context store: each context slot keeps only K (symbol, strength) antibodies plus a
tag to detect hash collisions; the weakest antibody is replaced by a newcomer. Memory per order is
S*K*(4+4) bytes regardless of alphabet size, so the alphabet can be any Unicode set."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench import run  # noqa: E402


@njit(cache=True)
def rhash(X, i, o, salt):
    h = np.int64(salt * 2654435761 + o * 97)
    for k in range(1, o + 1):
        c = X[i - k] if i - k >= 0 else 65535
        h = (h * 1000003 + c + 1) & 0x7FFFFFFFFFFF
    h ^= h >> 21
    h = (h * 0x2545F491) & 0x7FFFFFFFFFFF
    return h


@njit(cache=True)
def rep_lookup(tag, tot, o, h, SB):
    """2-way set-associative: returns (slot, found). On miss returns the weaker way of the set."""
    S = 1 << SB
    s0 = h & (S - 1) & ~np.int64(1)
    t = np.int32((h >> SB) & 0x7FFFFFFF) | 1
    for w in range(2):
        if tag[o, s0 + w] == t:
            return s0 + w, True, t
    w = 0 if tot[o, s0] <= tot[o, s0 + 1] else 1
    return s0 + w, False, t


@njit(cache=True)
def rep_run(X, A, O, SB, K):
    N = len(X)
    S = 1 << SB
    sym = np.full((O + 1, S, K), -1, np.int32)
    cnt = np.zeros((O + 1, S, K), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    tag = np.zeros((O + 1, S), np.int32)
    DS = 1 << 18
    D1 = np.zeros((4, DS, A), np.float32)  # orders 0..3 stay dense (hashed)
    d1t = np.zeros((4, DS), np.float32)
    d1u = np.zeros((4, DS), np.float32)
    ds = np.zeros(4, np.int64)
    uni = np.ones(A)
    bits = np.zeros(N)
    p = np.zeros(A)
    slot = np.zeros(O + 1, np.int64)
    found = np.zeros(O + 1, np.bool_)
    tags = np.zeros(O + 1, np.int32)
    for i in range(N):
        us = uni.sum()
        for a in range(A):
            p[a] = uni[a] / us
        for o in range(4):
            c1 = rhash(X, i, o, 2) & (DS - 1)
            ds[o] = c1
            n = d1t[o, c1]
            if n > 0:
                lam = n / (n + d1u[o, c1])
                for a in range(A):
                    p[a] = (1 - lam) * p[a] + lam * D1[o, c1, a] / n
        for o in range(4, O + 1):
            h = rhash(X, i, o, 1)
            s, f, t = rep_lookup(tag, tot, o, h, SB)
            slot[o], found[o], tags[o] = s, f, t
            if not f:
                continue
            n, u = tot[o, s], 0.0
            for k in range(K):
                if sym[o, s, k] >= 0:
                    u += 1
            if n <= 0:
                continue
            lam = n / (n + u)
            for a in range(A):
                p[a] *= (1 - lam)
            for k in range(K):
                if sym[o, s, k] >= 0:
                    p[sym[o, s, k]] += lam * cnt[o, s, k] / n
        x = X[i]
        bits[i] = -np.log2(max(p[x], 1e-6))
        uni[x] += 1
        for o in range(4):
            c1 = ds[o]
            if D1[o, c1, x] == 0:
                d1u[o, c1] += 1
            D1[o, c1, x] += 1
            d1t[o, c1] += 1
        for o in range(4, O + 1):
            s = slot[o]
            if not found[o]:
                if tot[o, s] > 1.5:  # an established context resists: it only ages
                    tot[o, s] *= 0.5
                    for k in range(K):
                        cnt[o, s, k] *= 0.5
                    continue
                tag[o, s] = tags[o]
                tot[o, s] = 0
                for k in range(K):
                    sym[o, s, k] = -1
                    cnt[o, s, k] = 0
            hit, weak, wv = -1, 0, 1e30
            for k in range(K):
                if sym[o, s, k] == x:
                    hit = k
                if cnt[o, s, k] < wv:
                    wv, weak = cnt[o, s, k], k
            if hit >= 0:
                cnt[o, s, hit] += 1
            else:
                tot[o, s] -= cnt[o, s, weak]
                sym[o, s, weak] = x
                cnt[o, s, weak] = 1
            tot[o, s] += 1
    return bits


if __name__ == "__main__":
    for O, SB, K in [(5, 20, 12), (6, 21, 8), (7, 22, 8)]:
        mb = (O + 1) * (1 << SB) * K * 8 / 2 ** 20
        run(f"rep_o{O}_S{SB}_K{K}", lambda X, A: rep_run(X, A, O, SB, K), note=f"repertoire store, {mb:.0f} MB")
