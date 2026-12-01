"""Round 2: mechanisms aimed at generalizing to contexts never seen exactly (what the LSTM adds)."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core import S, MASK, ctx_slot, safe_bits, wb_blend  # noqa: E402
from ideas_b import upd  # noqa: E402


@njit(cache=True)
def wild_slot(X, i, L, k, salt):
    """hash of the last L chars with position k (1..L) replaced by a wildcard"""
    h = np.int64(salt * 7919 + L * 131 + k)
    for j in range(1, L + 1):
        c = 254 if j == k else (X[i - j] if i - j >= 0 else 255)
        h = (h * 1000003 + c + 1) & 0x7FFFFFFFFFFF
    h ^= h >> 17
    return (h * 0x2545F491) & MASK


# 22. CROSS-REACTIVITY: antibodies recognize epitopes with one mismatch. Each long context is also
#     looked up with one position blurred; all near-matches vote, weighted by their confidence.
@njit(cache=True)
def cross(X, A):
    N, L, O = len(X), 6, 4
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    W = np.zeros((L, S, A), np.float32)
    wt = np.zeros((L, S), np.float32)
    wu = np.zeros((L, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    ws = np.zeros(L, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    q = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 73)
        wb_blend(T, tot, uniq, slots, O, A, p)
        for a in range(A):
            q[a] = 0.0
        conf = 0.0
        for k in range(L):
            s = wild_slot(X, i, L, k + 1, 79)
            ws[k] = s
            n = wt[k, s]
            if n > 0:
                c = n / (n + wu[k, s])
                for a in range(A):
                    q[a] += c * W[k, s, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(L):
            upd(W, wt, wu, k, ws[k], x, 1.0)
    return bits


# 23. STORY MEMORY (topic): words already said in this story change how the next word is spelled.
#     Context = (one of the last 6 distinct words of the story, the current partial word).
@njit(cache=True)
def story(X, A, space, eot):
    N, O, R = len(X), 5, 6
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    M = np.zeros((1, S, A), np.float32)
    mt = np.zeros((1, S), np.float32)
    mu = np.zeros((1, S), np.float32)
    recent = np.zeros(R, np.int64)
    nrec = 0
    slots = np.zeros(O + 1, np.int64)
    ms = np.zeros(R, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    q = np.zeros(A)
    cur = np.int64(0)
    plen = 0
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 83)
        wb_blend(T, tot, uniq, slots, O, A, p)
        for a in range(A):
            q[a] = 0.0
        conf = 0.0
        for r in range(nrec):
            h = ((recent[r] * 1000003) ^ (cur * 2654435761 + 17)) & 0x7FFFFFFFFFFF
            s = ((h ^ (h >> 17)) * 0x2545F491) & MASK
            ms[r] = s
            n = mt[0, s]
            if n > 0:
                c = n / (n + mu[0, s] + 1.0)
                for a in range(A):
                    q[a] += c * M[0, s, a] / n
                conf += c
        if conf > 0:
            lam = 0.5 * conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for r in range(nrec):
            upd(M, mt, mu, 0, ms[r], x, 1.0)
        if x == eot:
            nrec = 0
            cur = 0
            plen = 0
        elif x == space or x < 0:
            if cur != 0 and plen >= 3:
                dup = False
                for r in range(nrec):
                    if recent[r] == cur:
                        dup = True
                if not dup:
                    if nrec < R:
                        recent[nrec] = cur
                        nrec += 1
                    else:
                        for r in range(R - 1):
                            recent[r] = recent[r + 1]
                        recent[R - 1] = cur
            cur = 0
            plen = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            plen += 1
    return bits


# 24. MULTI-SPEED CONTAGION: three infection speeds (half-lives ~300, ~3k, ~30k chars), wiped when a new
#     story starts for the fastest one; each speed is a trader with its own wealth.
@njit(cache=True)
def contagion3(X, A, eot):
    N, O = len(X), 5
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    NS, KO = 3, 4
    decay = np.array([0.998, 0.9998, 0.99998])
    F = np.zeros((NS * KO, S, A), np.float32)
    Ft = np.zeros((NS * KO, S), np.float32)
    Fl = np.zeros((NS * KO, S), np.int64)
    story_start = 0
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    P = np.zeros((NS + 1, A))
    p = np.zeros(A)
    W = np.ones(NS + 1) / (NS + 1)
    W[0] = 0.7
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 89)
        wb_blend(T, tot, uniq, slots, O, A, P[0])
        for sp in range(NS):
            qs = 0.0
            for a in range(A):
                P[sp + 1, a] = 0.0
            for k in range(KO):
                tb = sp * KO + k
                s = ctx_slot(X, i, k + 2, 97 + sp)
                f = decay[sp] ** (i - Fl[tb, s])
                if sp == 0 and Fl[tb, s] < story_start:
                    f = 0.0
                Fl[tb, s] = i
                Ft[tb, s] *= f
                for a in range(A):
                    F[tb, s, a] *= f
                if Ft[tb, s] > 0.01:
                    for a in range(A):
                        P[sp + 1, a] += (k + 1) * F[tb, s, a] / Ft[tb, s]
                    qs += k + 1
            for a in range(A):
                P[sp + 1, a] = 0.85 * P[sp + 1, a] / qs + 0.15 * P[0, a] if qs > 0 else P[0, a]
        ws = W.sum()
        for a in range(A):
            v = 0.0
            for t in range(NS + 1):
                v += W[t] * P[t, a]
            p[a] = v / ws
        x = X[i]
        bits[i] = safe_bits(p[x])
        for t in range(NS + 1):
            W[t] *= P[t, x] / p[x]
        W = 0.998 * W / W.sum() + 0.002 / (NS + 1)
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for sp in range(NS):
            for k in range(KO):
                s = ctx_slot(X, i, k + 2, 97 + sp)
                F[sp * KO + k, s, x] += 1
                Ft[sp * KO + k, s] += 1
        if x == eot:
            story_start = i + 1
    return bits


# 25. GRAVITY-64: particles in 64-D; a context is the superposition (centre of mass) of the particles of
#     all its pieces (orders 1..5, previous word, partial word), so unseen combinations still land
#     somewhere meaningful. Learning = the same pull/push forces.
@njit(cache=True)
def gravity64(X, A, space):
    N, Dm, NF = len(X), 64, 7
    np.random.seed(9)
    E = np.random.randn(A, Dm) * 0.05
    C = np.random.randn(NF, S, Dm).astype(np.float32) * 0.0
    bE = np.zeros(A)
    bits = np.zeros(N)
    p = np.zeros(A)
    g = np.zeros(Dm)
    slots = np.zeros(NF, np.int64)
    eta = 0.01
    w1 = np.int64(0)
    cur = np.int64(0)
    for i in range(N):
        for o in range(1, 6):
            slots[o - 1] = ctx_slot(X, i, o, 101)
        h = ((w1 * 1000003) ^ (cur * 7919 + 5)) & 0x7FFFFFFFFFFF
        slots[5] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        h = (cur * 2654435761 + 7) & 0x7FFFFFFFFFFF
        slots[6] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        for d in range(Dm):
            v = 0.0
            for f in range(NF):
                v += C[f, slots[f], d]
            g[d] = v
        best = -1e30
        for a in range(A):
            v = bE[a]
            for d in range(Dm):
                v += g[d] * E[a, d]
            p[a] = v
            if v > best:
                best = v
        z = 0.0
        for a in range(A):
            p[a] = np.exp(p[a] - best)
            z += p[a]
        for a in range(A):
            p[a] /= z
        x = X[i]
        bits[i] = safe_bits(p[x])
        for a in range(A):
            err = (1.0 if a == x else 0.0) - p[a]
            if abs(err) > 1e-4:
                bE[a] += eta * 0.1 * err
                for d in range(Dm):
                    E[a, d] += eta * 0.2 * err * g[d] / NF
        for d in range(Dm):
            force = E[x, d]
            for a in range(A):
                force -= p[a] * E[a, d]
            for f in range(NF):
                v = C[f, slots[f], d] + eta * force
                C[f, slots[f], d] = min(3.0, max(-3.0, v))
        if x == space or x == 0:
            w1 = cur
            cur = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 26. STORY TEMPLATES: word-level cross-reactivity. Contexts made of earlier words with one word blurred,
#     plus the partial current word, so "named Lily . She" teaches "named Tom . She".
@njit(cache=True)
def wordskip(X, A, space):
    N, O = len(X), 2
    NO = O + 1 + 3
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    w = np.zeros(4, np.int64)
    cur = np.int64(0)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 103)
        keys = ((w[1] * 31 + 1) * 1000003 + 11, ((w[2] * 31 + w[1]) * 1000003) + 12,
                ((w[2] * 1000003 + 7) * 31 + w[0]) * 1000003 + 13)
        for j in range(3):
            h = ((keys[j] * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            slots[O + 1 + j] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == space or x == 0:
            if cur != 0:
                w[3], w[2], w[1], w[0] = w[2], w[1], w[0], cur
            cur = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 27. ANALOGY OF SITUATIONS: the situation = the set of the last 12 content words of the story. Similar
#     situations are found by MinHash fingerprints (random "min" signatures that collide for sets that
#     overlap a lot); what came next in similar situations predicts what comes next now.
@njit(cache=True)
def situation(X, A, space, eot):
    N, O, NBND, R, WIN = len(X), 2, 4, 2, 12
    NO = O + 1 + NBND
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    win = np.zeros(WIN, np.int64)
    nw = 0
    cur = np.int64(0)
    plen = 0
    keys = np.zeros(NBND, np.int64)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 107)
        for b in range(NBND):
            h = ((keys[b] * 1000003) ^ (cur * 2654435761 + b)) & 0x7FFFFFFFFFFF
            slots[O + 1 + b] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, O, A, p)
        q = np.zeros(A)
        conf = 0.0
        for b in range(NBND):
            s_ = slots[O + 1 + b]
            n = tot[O + 1 + b, s_]
            if n > 0 and nw >= 3:
                c = n / (n + uniq[O + 1 + b, s_] + 2.0)
                for a in range(A):
                    q[a] += c * T[O + 1 + b, s_, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == eot:
            for b in range(NBND):
                keys[b] = 0
            nw = 0
            cur = 0
            plen = 0
        elif x == space:
            if plen >= 3:
                for k in range(WIN - 1, 0, -1):
                    win[k] = win[k - 1]
                win[0] = cur
                nw = min(nw + 1, WIN)
                for b in range(NBND):  # band key = combination of R min-hashes over the word set
                    key = np.int64(b + 1)
                    for r in range(R):
                        mn = np.int64(0x7FFFFFFFFFFF)
                        salt = (b * R + r + 1) * 0x9E3779B1
                        for k in range(nw):
                            hv = ((win[k] ^ salt) * 0x2545F491) & 0x7FFFFFFFFFFF
                            hv ^= hv >> 23
                            if hv < mn:
                                mn = hv
                        key = (key * 1000003 + mn) & 0x7FFFFFFFFFFF
                    keys[b] = key
            cur = 0
            plen = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            plen += 1
    return bits
