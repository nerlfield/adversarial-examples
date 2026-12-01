"""Learning rules 11-20."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core import S, MASK, ctx_slot, safe_bits, wb_blend  # noqa: E402


@njit(cache=True)
def upd(T, tot, uniq, o, s, x, w):
    if T[o, s, x] == 0:
        uniq[o, s] += 1
    T[o, s, x] += w
    tot[o, s] += w


# 11. SURPRISE TAGGING (synaptic tagging / dopamine): memories are written harder the more surprising
#     the event was; boring, predicted events barely change the synapses.
@njit(cache=True)
def surprise(X, A):
    N, O = len(X), 6
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 29)
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        b = safe_bits(p[x])
        bits[i] = b
        w = 0.5 + min(b, 8.0) / 4.0
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, w)
    return bits


# 12. CONTAGION: recently used patterns are "infectious": a fast-decaying cache of context->char
#     events spreads to the prediction, on top of long-term memory.
@njit(cache=True)
def contagion(X, A):
    N, O = len(X), 6
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    F = np.zeros((4, S, A), np.float32)
    Ft = np.zeros((4, S), np.float32)
    Fl = np.zeros((4, S), np.int64)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    W = np.ones(2) * 0.5
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 31)
        wb_blend(T, tot, uniq, slots, O, A, p)
        # infection: orders 2..5 cache with half-life ~3000 chars
        q = np.zeros(A)
        qs = 0.0
        for k in range(4):
            s = slots[k + 2]
            f = 0.9998 ** (i - Fl[k, s])
            Fl[k, s] = i
            Ft[k, s] *= f
            for a in range(A):
                F[k, s, a] *= f
            if Ft[k, s] > 0.01:
                for a in range(A):
                    q[a] += (k + 1) * F[k, s, a] / Ft[k, s]
                qs += k + 1
        x = X[i]
        if qs > 0:
            mix = W[1] / W.sum()
            for a in range(A):
                p[a] = (1 - mix) * p[a] + mix * (0.9 * q[a] / qs + 0.1 / A)
            # wealth update for the mixing weight
            pq = 0.9 * q[x] / qs + 0.1 / A
            px = p[x]
            W[0] *= (p[x] - mix * pq) / (1 - mix) / px if mix < 1 else 1
            W[1] *= pq / px
            W /= W.sum()
            W = 0.99 * W + 0.005
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(4):
            F[k, slots[k + 2], x] += 1
            Ft[k, slots[k + 2]] += 1
    return bits


# 13. EVOLUTION OF SENSES: a population of 12 context "eyes" (bit masks over the last 12 positions,
#     i.e. which past chars to look at). Each eye has its own memory; every 50k chars the 3 least fit
#     eyes die and are replaced by mutated children of the fittest. Prediction: fitness-weighted vote.
@njit(cache=True)
def mask_slot(X, i, m, salt):
    h = np.int64(salt * 7919 + m)
    for k in range(1, 13):
        if (m >> (k - 1)) & 1:
            c = X[i - k] if i - k >= 0 else 255
            h = (h * 1000003 + c + 1 + k * 4099) & 0x7FFFFFFFFFFF
    h ^= h >> 17
    h = (h * 0x2545F491) & 0x7FFFFFFFFFFF
    return h & MASK


@njit(cache=True)
def evolution(X, A):
    N, P = len(X), 12
    np.random.seed(5)
    masks = np.array([1, 3, 7, 15, 31, 63, 5, 9, 2, 6, 13, 127], np.int64)
    T = np.zeros((P, S, A), np.float32)
    tot = np.zeros((P, S), np.float32)
    uniq = np.zeros((P, S), np.float32)
    fit = np.zeros(P)
    slots = np.zeros(P, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    pe = np.zeros((P, A))
    uni = np.ones(A)
    W = np.ones(P) / P
    for i in range(N):
        us = uni.sum()
        for e in range(P):
            s = mask_slot(X, i, masks[e], 37)
            slots[e] = s
            n = tot[e, s]
            lam = n / (n + uniq[e, s]) if n > 0 else 0.0
            for a in range(A):
                pe[e, a] = (lam * T[e, s, a] / n if n > 0 else 0.0) + (1 - lam) * uni[a] / us
        for a in range(A):
            v = 0.0
            for e in range(P):
                v += W[e] * pe[e, a]
            p[a] = v
        x = X[i]
        bits[i] = safe_bits(p[x])
        for e in range(P):
            W[e] *= pe[e, x] / p[x]
            fit[e] = 0.9999 * fit[e] + np.log(pe[e, x] + 1e-9)
        W /= W.sum()
        W = 0.98 * W + 0.02 / P
        uni[x] += 1
        for e in range(P):
            upd(T, tot, uniq, e, slots[e], x, 1.0)
        if (i + 1) % 50000 == 0:
            order = np.argsort(fit)
            for d in range(3):
                dead = order[d]
                parent = order[P - 1 - np.random.randint(0, 3)]
                m = masks[parent] ^ (1 << np.random.randint(0, 12))
                if m == 0:
                    m = 1
                masks[dead] = m
                T[dead] = 0
                tot[dead] = 0
                uniq[dead] = 0
                fit[dead] = fit[order[P // 2]]
                W[dead] = 1.0 / P
    return bits


# 14. DEJA VU (Lempel-Ziv): find the most recent time the last 5+ chars occurred, bet that history
#     repeats; how much to trust it is learned per match length. Falls back to order-2 counts.
@njit(cache=True)
def dejavu(X, A):
    N, MINL = len(X), 5
    hist = np.full(1 << 22, -1, np.int64)
    T = np.zeros((3, S, A), np.float32)
    tot = np.zeros((3, S), np.float32)
    uniq = np.zeros((3, S), np.float32)
    ok = np.ones((64, 2))
    slots = np.zeros(3, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    ptr = -1
    ln = 0
    for i in range(N):
        for o in range(3):
            slots[o] = ctx_slot(X, i, o, 41)
        wb_blend(T, tot, uniq, slots, 2, A, p)
        x = X[i]
        if ptr >= 0:
            L = min(ln, 63)
            conf = ok[L, 0] / (ok[L, 0] + ok[L, 1])
            g = X[ptr]
            for a in range(A):
                p[a] *= (1 - conf)
            p[g] += conf
            ok[L, 0 if g == x else 1] += 1
        bits[i] = safe_bits(p[x])
        for o in range(3):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if ptr >= 0 and X[ptr] == x:
            ptr += 1
            ln += 1
        else:
            ptr = -1
            ln = 0
        if i + 1 >= MINL:
            h = ctx_slot(X, i + 1, MINL, 43) & ((1 << 22) - 1)
            if ptr < 0 and hist[h] >= 0:
                ptr = hist[h]
                ln = MINL
            hist[h] = i + 1
    return bits


# 15. QUORUM SENSING: 32 bacteria, each watching a random pair of past positions; a bacterium only
#     speaks when it is confident; if a quorum agrees on a char, the colony commits to it.
@njit(cache=True)
def quorum(X, A):
    N, B = len(X), 32
    np.random.seed(6)
    pa = np.random.randint(1, 9, size=B)
    pb = np.random.randint(1, 9, size=B)
    T = np.zeros((B, S, A), np.float32)
    tot = np.zeros((B, S), np.float32)
    T2 = np.zeros((3, S, A), np.float32)
    tot2 = np.zeros((3, S), np.float32)
    uq2 = np.zeros((3, S), np.float32)
    slots = np.zeros(B, np.int64)
    s2 = np.zeros(3, np.int64)
    votes = np.zeros(A)
    commit = np.ones((B + 1, 2))
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        for o in range(3):
            s2[o] = ctx_slot(X, i, o, 47)
        wb_blend(T2, tot2, uq2, s2, 2, A, p)
        for a in range(A):
            votes[a] = 0
        for b in range(B):
            c1 = X[i - pa[b]] if i - pa[b] >= 0 else 255
            c2 = X[i - pb[b]] if i - pb[b] >= 0 else 255
            s = ((c1 * 131 + c2) * 977 + b * 7919 + pa[b] * 31 + pb[b]) & MASK
            slots[b] = s
            n = tot[b, s]
            if n >= 3:
                best, bv = 0, 0.0
                for a in range(A):
                    if T[b, s, a] > bv:
                        bv, best = T[b, s, a], a
                if bv / n > 0.6:
                    votes[best] += 1
        top = np.argmax(votes)
        q = int(votes[top])
        x = X[i]
        if q > 0:
            conf = commit[q, 0] / (commit[q, 0] + commit[q, 1])
            for a in range(A):
                p[a] *= (1 - conf)
            p[top] += conf
            commit[q, 0 if top == x else 1] += 1
        bits[i] = safe_bits(p[x])
        for b in range(B):
            T[b, slots[b], x] += 1
            tot[b, slots[b]] += 1
        for o in range(3):
            upd(T2, tot2, uq2, o, s2[o], x, 1.0)
    return bits


# 16. SPECIES (taxonomy): chars are grouped into species by what tends to follow them (re-clustered
#     every 100k chars); long contexts are remembered in species space (coarse, so they generalize) and
#     blended with exact short contexts.
@njit(cache=True)
def species(X, A):
    N, O, OS, K = len(X), 4, 8, 12
    T = np.zeros((O + OS + 2, S, A), np.float32)
    tot = np.zeros((O + OS + 2, S), np.float32)
    uniq = np.zeros((O + OS + 2, S), np.float32)
    big = np.ones((A, A))
    cls = np.zeros(A, np.int64)
    for a in range(A):
        cls[a] = a % K
    Y = np.zeros(N, np.uint8)
    slots = np.zeros(O + OS + 2, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 53)
        for o in range(1, OS + 1):
            # species context of length o, plus the exact last char
            h = np.int64(X[i - 1] if i > 0 else 255) * 131 + o
            for k in range(2, o + 2):
                h = (h * 1000003 + (Y[i - k] if i - k >= 0 else 255) + 1) & 0x7FFFFFFFFFFF
            h ^= h >> 17
            slots[O + o] = (h * 0x2545F491) & MASK
        # order: exact 0..O, then species O+1..O+OS (longer, coarser)
        wb_blend(T, tot, uniq, slots, O + OS, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        Y[i] = cls[x]
        if i > 0:
            big[X[i - 1], x] += 1
        for o in range(O + OS + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if (i + 1) % 100000 == 0:
            # k-means on normalized successor distributions
            F = big / big.sum(axis=1).reshape(-1, 1)
            Cn = np.zeros((K, A))
            for a in range(A):
                Cn[cls[a]] += F[a]
            for it in range(8):
                for a in range(A):
                    bd, bc = 1e30, 0
                    for k in range(K):
                        d = ((F[a] - Cn[k] / max(Cn[k].sum(), 1e-9)) ** 2).sum()
                        if d < bd:
                            bd, bc = d, k
                    cls[a] = bc
                Cn[:] = 0
                for a in range(A):
                    Cn[cls[a]] += F[a]
    return bits


# 17. CIRCADIAN RHYTHM: the learner knows "where it is in time": position in word, word length so far,
#     words since sentence start; these clocks become part of the context.
@njit(cache=True)
def rhythm(X, A, space, dot):
    N, O = len(X), 5
    NO = O + 1 + 3
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    pw = 0
    ws = 0
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 59)
        c1 = X[i - 1] if i > 0 else 255
        c2 = X[i - 2] if i > 1 else 255
        slots[O + 1] = ((min(pw, 15) * 256 + c1) * 2654435761 + 1) & MASK
        slots[O + 2] = ((min(ws, 15) * 65536 + c1 * 256 + c2) * 2654435761 + 2) & MASK
        slots[O + 3] = ((min(pw, 15) * 16 + min(ws, 15)) * 2654435761 * 3 + c1 * 7) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == space:
            pw = 0
            ws += 1
        else:
            pw += 1
        if x == dot:
            ws = 0
    return bits


# 18. SPACED REPETITION (Ebbinghaus): every memory decays along a forgetting curve; recalling it at a
#     spaced interval strengthens it more than cramming. Counts are memory strengths, not tallies.
@njit(cache=True)
def ebbinghaus(X, A):
    N, O = len(X), 6
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    last = np.zeros((O + 1, S), np.int64)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 61)
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            s = slots[o]
            gap = i - last[o, s]
            last[o, s] = i
            # power-law forgetting, and spacing bonus that grows with the gap
            if tot[o, s] > 0:
                f = (1.0 + gap / 50000.0) ** -0.3
                for a in range(A):
                    T[o, s, a] *= f
                tot[o, s] *= f
            w = 1.0 + 0.5 * np.log1p(gap / 1000.0)
            upd(T, tot, uniq, o, s, x, w)
    return bits


# 19. WORDS AS ORGANISMS: the learner also sees text as a sequence of whole words: contexts made of the
#     previous one or two words plus the part of the current word typed so far.
@njit(cache=True)
def words(X, A, space):
    N, O = len(X), 5
    NO = O + 1 + 2
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    w1 = np.int64(0)
    w2 = np.int64(0)
    cur = np.int64(0)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 67)
        h1 = ((w1 * 1000003) ^ (cur * 7919 + 11)) & 0x7FFFFFFFFFFF
        h2 = ((w2 * 998244353 + w1 * 1000003) ^ (cur * 7919 + 13)) & 0x7FFFFFFFFFFF
        slots[O + 1] = ((h1 ^ (h1 >> 17)) * 0x2545F491) & MASK
        slots[O + 2] = ((h2 ^ (h2 >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == space or x == 0:
            if cur != 0:
                w2 = w1
                w1 = cur
            cur = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 20. REGIONAL MARKETS: (see ideas_a.market_regional) wealth of traders is local to the previous char.


# 21. SOCIAL ROLES: a word is known by the company it keeps. Words get a role (class) from what follows
#     them, re-clustered every 100k chars; contexts made of the roles of the last two words generalize
#     "the cat sat" to "the dog sat" before "the dog" was ever seen with "sat".
@njit(cache=True)
def wordclass(X, A, space, K):
    N, O, NB, VW = len(X), 5, 64, 1 << 16
    NO = O + 1 + 4
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    sig = np.zeros((VW, NB), np.float32)
    freq = np.zeros(VW, np.float32)
    cls = np.zeros(VW, np.int64)
    for v in range(VW):
        cls[v] = v % K
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    w1 = np.int64(0)
    w2 = np.int64(0)
    cur = np.int64(0)
    np.random.seed(7)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 71)
        c1, c2 = cls[w1 & (VW - 1)], cls[w2 & (VW - 1)]
        keys = (w1 * 1000003 + 1, c1 * 7919 + 2, (c1 * 131 + c2) * 7919 + 3, (w1 * 1000003 + c2 * 31) + 4)
        for j in range(4):
            h = ((keys[j] * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            slots[O + 1 + j] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == space or x == 0:
            if cur != 0:
                v = cur & (VW - 1)
                sig[w1 & (VW - 1), v % NB] += 1  # what follows w1
                freq[v] += 1
                w2 = w1
                w1 = cur
            cur = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
        if (i + 1) % 100000 == 0:
            idx = np.flatnonzero(freq >= 3)
            if len(idx) > K:
                F = np.zeros((len(idx), NB))
                for r in range(len(idx)):
                    s = sig[idx[r]].sum()
                    if s > 0:
                        F[r] = sig[idx[r]] / s
                C = F[np.random.choice(len(idx), K, replace=False)].copy()
                lab = np.zeros(len(idx), np.int64)
                for it in range(6):
                    for r in range(len(idx)):
                        bd, bc = 1e30, 0
                        for k in range(K):
                            d = 0.0
                            for b in range(NB):
                                t = F[r, b] - C[k, b]
                                d += t * t
                            if d < bd:
                                bd, bc = d, k
                        lab[r] = bc
                    C[:] = 0
                    cnt = np.zeros(K)
                    for r in range(len(idx)):
                        C[lab[r]] += F[r]
                        cnt[lab[r]] += 1
                    for k in range(K):
                        if cnt[k] > 0:
                            C[k] /= cnt[k]
                for r in range(len(idx)):
                    cls[idx[r]] = lab[r] + 1
    return bits
