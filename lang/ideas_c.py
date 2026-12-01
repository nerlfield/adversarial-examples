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


@njit(cache=True)
def word_id(vocab, h):
    """open-addressing word table; returns slot id for word hash h"""
    m = len(vocab) - 1
    s = (h * 0x9E3779B1) & m
    while vocab[s] != 0 and vocab[s] != h:
        s = (s + 1) & m
    vocab[s] = h
    return s


# 28. COMMUTATION TEST (structural linguistics): two words that fill the same frame (same word before and
#     after) are substitutable. Each word's strongest substitution partner becomes its class; contexts made of
#     classes let "Lily went" borrow from "Tim went". `use_classes=False` gives the same learner without it.
@njit(cache=True)
def commutation(X, A, space, eot, use_classes, theta):
    N, O = len(X), 2
    NO = O + 1 + 4
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    VB = 1 << 17
    vocab = np.zeros(VB, np.int64)
    FB, K = 1 << 20, 6
    frame_f = np.full((FB, K), -1, np.int64)
    frame_p = np.zeros(FB, np.int64)
    PB = 1 << 22
    pair_key = np.zeros(PB, np.int64)
    pair_cnt = np.zeros(PB, np.float32)
    best = np.arange(VB).astype(np.int64)
    bestc = np.zeros(VB, np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    w = np.zeros(4, np.int64) - 1  # word ids: w[0] most recent
    cur = np.int64(0)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 109)
        c1 = w[0]
        c2 = w[1]
        k1 = c1 if (not use_classes or c1 < 0 or bestc[c1] < theta) else best[c1]
        k2 = c2 if (not use_classes or c2 < 0 or bestc[c2] < theta) else best[c2]
        keys = (c1 * 7 + 1, (c2 * 131071 + c1) * 7 + 2, k1 * 7 + 3, (k2 * 131071 + k1) * 7 + 4)
        for j in range(4):
            h = (((keys[j] + 5) * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            slots[O + 1 + j] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == eot:
            w[:] = -1
            cur = 0
        elif x == space:
            if cur != 0:
                nid = word_id(vocab, cur)
                # the frame (w[1] _ new) is now complete for filler w[0]
                if w[0] >= 0 and w[1] >= 0:
                    f = ((w[1] * 1000003 + nid) * 0x2545F491 & 0x7FFFFFFFFFFF) & (FB - 1)
                    X0 = w[0]
                    for k in range(K):
                        Y = frame_f[f, k]
                        if Y >= 0 and Y != X0:
                            a, b = (X0, Y) if X0 < Y else (Y, X0)
                            key = a * VB + b + 1
                            s = (key * 0x9E3779B1) & (PB - 1)
                            while pair_key[s] != 0 and pair_key[s] != key:
                                s = (s + 1) & (PB - 1)
                            pair_key[s] = key
                            pair_cnt[s] += 1
                            c = pair_cnt[s]
                            if c > bestc[a]:
                                bestc[a], best[a] = c, b
                            if c > bestc[b]:
                                bestc[b], best[b] = c, a
                    dup = False
                    for k in range(K):
                        if frame_f[f, k] == X0:
                            dup = True
                    if not dup:
                        frame_f[f, frame_p[f] % K] = X0
                        frame_p[f] += 1
                w[3], w[2], w[1], w[0] = w[2], w[1], w[0], nid
            cur = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 29. ECHOLOCATION: the learner hears how far away the last '.', ',', '"', newline and end of story are,
#     and whether a quote is open; these distances (log-bucketed) plus the last chars form contexts.
@njit(cache=True)
def echo(X, A, space, dot, comma, quote, nl):
    N, O = len(X), 2
    NO = O + 1 + 3
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    last = np.zeros(4, np.int64) - 1000
    marks = np.array([dot, comma, quote, nl])
    qopen = 0
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 113)
        b = np.zeros(4, np.int64)
        for k in range(4):
            d = i - last[k]
            b[k] = min(int(np.log2(d + 1)), 9)
        c1 = X[i - 1] if i > 0 else 255
        c2 = X[i - 2] if i > 1 else 255
        keys = ((qopen * 16 + b[0]) * 256 + c1, ((qopen * 16 + b[1]) * 16 + b[2]) * 65536 + c1 * 256 + c2,
                ((b[0] * 16 + b[1]) * 16 + b[3]) * 2 + qopen)
        for j in range(3):
            h = ((keys[j] + 7) * 2654435761 + j * 1000003) & 0x7FFFFFFFFFFF
            slots[O + 1 + j] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(4):
            if x == marks[k]:
                last[k] = i
        if x == quote:
            qopen = 1 - qopen
        if x == nl:
            qopen = 0
    return bits


# 30. MORPHOLOGY RHYME: the ending of the previous word (last 2 and 3 letters) with the start of the
#     current word: agreement of forms ("-ed ... -ly", "they ... were").
@njit(cache=True)
def morph(X, A, space):
    N, O = len(X), 2
    NO = O + 1 + 2
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    slots = np.zeros(NO, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    e2 = np.int64(0)
    e3 = np.int64(0)
    cur = np.int64(0)
    l1, l2, l3 = 0, 0, 0
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 127)
        for j, e in enumerate((e2, e3)):
            h = (((e + 11) * 1000003) ^ (cur * 2654435761 + j + 1)) & 0x7FFFFFFFFFFF
            slots[O + 1 + j] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, NO - 1, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == space:
            if cur != 0:
                e2 = l2 * 256 + l1
                e3 = (l3 * 256 + l2) * 256 + l1
            cur = 0
            l1, l2, l3 = 0, 0, 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            l3, l2, l1 = l2, l1, x + 1
    return bits


# 31. CREDIT RATING: every context keeps a credit score = how much it is trusted over its parent (the
#     shorter context). The score is updated by Bayes on its own track record: did it predict the actual
#     char better than the parent? Replaces the fixed Witten-Bell escape formula with a learned one.
@njit(cache=True)
def credit(X, A, maxo, share):
    N = len(X)
    T = np.zeros((maxo + 1, S, A), np.float32)
    tot = np.zeros((maxo + 1, S), np.float32)
    uniq = np.zeros((maxo + 1, S), np.float32)
    cr = np.full((maxo + 1, S), -1.0, np.float32)
    slots = np.zeros(maxo + 1, np.int64)
    bits = np.zeros(N)
    chain = np.zeros((maxo + 2, A))
    own = np.zeros(A)
    for i in range(N):
        for a in range(A):
            chain[0, a] = 1.0 / A
        for o in range(maxo + 1):
            s = ctx_slot(X, i, o, 131)
            slots[o] = s
            n = tot[o, s]
            if n <= 0:
                for a in range(A):
                    chain[o + 1, a] = chain[o, a]
                continue
            c = cr[o, s]
            if c < 0:  # first opinion of a context: start from Witten-Bell
                c = n / (n + uniq[o, s])
            for a in range(A):
                chain[o + 1, a] = c * T[o, s, a] / n + (1 - c) * chain[o, a]
        x = X[i]
        bits[i] = safe_bits(chain[maxo + 1, x])
        for o in range(maxo + 1):
            s = slots[o]
            n = tot[o, s]
            if n > 0:
                c = cr[o, s]
                if c < 0:
                    c = n / (n + uniq[o, s])
                po = T[o, s, x] / n
                pp = chain[o, x]
                nc = c * po / (c * po + (1 - c) * pp + 1e-12)
                cr[o, s] = (1 - share) * nc + share * (n / (n + uniq[o, s]))
            if T[o, s, x] == 0:
                uniq[o, s] += 1
            T[o, s, x] += 1
            tot[o, s] += 1
    return bits


# 32. JURY OF WITNESSES (naive Bayes): many weak, separately counted witnesses, each seeing one clue
#     (previous word, the word before it, the word three back, a topic word of the story, the ending of the
#     previous word) together with the part of the current word typed so far. Their testimonies are
#     multiplied as if independent, so a combination of clues never seen together still gets a verdict.
@njit(cache=True)
def jury(X, A, space, eot, alpha):
    N, NWIT = len(X), 6
    T = np.zeros((NWIT, S, A), np.float32)
    tot = np.zeros((NWIT, S), np.float32)
    P2 = np.zeros((1, S, A), np.float32)  # prior: partial word only (spelling)
    t2 = np.zeros((1, S), np.float32)
    bits = np.zeros(N)
    p = np.zeros(A)
    lp = np.zeros(A)
    w = np.zeros(4, np.int64)
    topic = np.zeros(3, np.int64)
    cur = np.int64(0)
    plen = 0
    l1, l2 = 0, 0
    slots = np.zeros(NWIT, np.int64)
    for i in range(N):
        clues = (w[0] * 7 + 1, w[1] * 7 + 2, w[2] * 7 + 3, topic[0] * 7 + 4, topic[1] * 7 + 5, (l2 * 256 + l1) * 7 + 6)
        hp = ((cur * 2654435761 + 99) ^ ((cur >> 13) * 0x9E3779B1)) & 0x7FFFFFFFFFFF
        sp_ = ((hp ^ (hp >> 17)) * 0x2545F491) & MASK
        n0 = t2[0, sp_]
        for a in range(A):
            prior = (P2[0, sp_, a] + 0.05) / (n0 + 0.05 * A)
            lp[a] = np.log(prior)
        for j in range(NWIT):
            h = (((clues[j] + 3) * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            s = ((h ^ (h >> 17)) * 0x2545F491) & MASK
            slots[j] = s
            n = tot[j, s]
            if n > 0:
                for a in range(A):
                    prior = (P2[0, sp_, a] + 0.05) / (n0 + 0.05 * A)
                    pj = (T[j, s, a] + 4.0 * prior) / (n + 4.0)  # a witness that saw little stays near the prior
                    lp[a] += alpha * (np.log(pj) - np.log(prior))
        best = lp.max()
        z = 0.0
        for a in range(A):
            p[a] = np.exp(lp[a] - best)
            z += p[a]
        for a in range(A):
            p[a] = 0.995 * p[a] / z + 0.005 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        P2[0, sp_, x] += 1
        t2[0, sp_] += 1
        for j in range(NWIT):
            T[j, slots[j], x] += 1
            tot[j, slots[j]] += 1
        if x == eot:
            w[:] = 0
            topic[:] = 0
            cur = 0
            plen = 0
        elif x == space:
            if cur != 0:
                if plen >= 4:
                    topic[1] = topic[0]
                    topic[0] = cur
                w[3], w[2], w[1], w[0] = w[2], w[1], w[0], cur
            cur = 0
            plen = 0
            l1 = 0
            l2 = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            plen += 1
            l2, l1 = l1, x + 1
    return bits


@njit(cache=True)
def jury_credit(X, A, space, eot, alpha):
    N, NWIT = len(X), 6
    T = np.zeros((NWIT, S, A), np.float32)
    tot = np.zeros((NWIT, S), np.float32)
    P2 = np.zeros((1, S, A), np.float32)  # prior: partial word only (spelling)
    t2 = np.zeros((1, S), np.float32)
    bits = np.zeros(N)
    p = np.zeros(A)
    lp = np.zeros(A)
    w = np.zeros(4, np.int64)
    topic = np.zeros(3, np.int64)
    cur = np.int64(0)
    plen = 0
    l1, l2 = 0, 0
    slots = np.zeros(NWIT, np.int64)
    cred = np.full((NWIT, S), 0.5, np.float32)
    pjx = np.zeros(NWIT)
    prx = 0.0
    for i in range(N):
        clues = (w[0] * 7 + 1, w[1] * 7 + 2, w[2] * 7 + 3, topic[0] * 7 + 4, topic[1] * 7 + 5, (l2 * 256 + l1) * 7 + 6)
        hp = ((cur * 2654435761 + 99) ^ ((cur >> 13) * 0x9E3779B1)) & 0x7FFFFFFFFFFF
        sp_ = ((hp ^ (hp >> 17)) * 0x2545F491) & MASK
        n0 = t2[0, sp_]
        for a in range(A):
            prior = (P2[0, sp_, a] + 0.05) / (n0 + 0.05 * A)
            lp[a] = np.log(prior)
        for j in range(NWIT):
            h = (((clues[j] + 3) * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            s = ((h ^ (h >> 17)) * 0x2545F491) & MASK
            slots[j] = s
            n = tot[j, s]
            pjx[j] = -1.0
            if n > 0:
                wgt = 2.0 * alpha * cred[j, s]  # credibility learned per witness and situation
                for a in range(A):
                    prior = (P2[0, sp_, a] + 0.05) / (n0 + 0.05 * A)
                    pj = (T[j, s, a] + 4.0 * prior) / (n + 4.0)  # a witness that saw little stays near the prior
                    lp[a] += wgt * (np.log(pj) - np.log(prior))
        best = lp.max()
        z = 0.0
        for a in range(A):
            p[a] = np.exp(lp[a] - best)
            z += p[a]
        for a in range(A):
            p[a] = 0.995 * p[a] / z + 0.005 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        prx = (P2[0, sp_, x] + 0.05) / (n0 + 0.05 * A)
        for j in range(NWIT):
            s = slots[j]
            n = tot[j, s]
            if n > 0:
                pj = (T[j, s, x] + 4.0 * prx) / (n + 4.0)
                c = cred[j, s]
                nc = c * pj / (c * pj + (1 - c) * prx)
                cred[j, s] = 0.9 * nc + 0.05
        P2[0, sp_, x] += 1
        t2[0, sp_] += 1
        for j in range(NWIT):
            T[j, slots[j], x] += 1
            tot[j, slots[j]] += 1
        if x == eot:
            w[:] = 0
            topic[:] = 0
            cur = 0
            plen = 0
        elif x == space:
            if cur != 0:
                if plen >= 4:
                    topic[1] = topic[0]
                    topic[0] = cur
                w[3], w[2], w[1], w[0] = w[2], w[1], w[0], cur
            cur = 0
            plen = 0
            l1 = 0
            l2 = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            plen += 1
            l2, l1 = l1, x + 1
    return bits


@njit(cache=True)
def jury8(X, A, space, eot, alpha):
    N, NWIT = len(X), 8
    T = np.zeros((NWIT, S, A), np.float32)
    tot = np.zeros((NWIT, S), np.float32)
    P2 = np.zeros((1, S, A), np.float32)  # prior: partial word only (spelling)
    t2 = np.zeros((1, S), np.float32)
    bits = np.zeros(N)
    p = np.zeros(A)
    lp = np.zeros(A)
    w = np.zeros(4, np.int64)
    topic = np.zeros(3, np.int64)
    cur = np.int64(0)
    plen = 0
    l1, l2 = 0, 0
    slots = np.zeros(NWIT, np.int64)
    cred = np.full((NWIT, S), 0.5, np.float32)
    pjx = np.zeros(NWIT)
    prx = 0.0
    for i in range(N):
        clues = (w[0] * 7 + 1, w[1] * 7 + 2, w[2] * 7 + 3, topic[0] * 7 + 4, topic[1] * 7 + 5, (l2 * 256 + l1) * 7 + 6,
                 (w[1] * 1000003 + w[0]) * 11 + 7, (topic[0] * 1000003 + w[0]) * 11 + 8)
        hp = ((cur * 2654435761 + 99) ^ ((cur >> 13) * 0x9E3779B1)) & 0x7FFFFFFFFFFF
        sp_ = ((hp ^ (hp >> 17)) * 0x2545F491) & MASK
        n0 = t2[0, sp_]
        for a in range(A):
            prior = (P2[0, sp_, a] + 0.05) / (n0 + 0.05 * A)
            lp[a] = np.log(prior)
        for j in range(NWIT):
            h = (((clues[j] + 3) * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            s = ((h ^ (h >> 17)) * 0x2545F491) & MASK
            slots[j] = s
            n = tot[j, s]
            pjx[j] = -1.0
            if n > 0:
                wgt = 2.0 * alpha * cred[j, s]  # credibility learned per witness and situation
                for a in range(A):
                    prior = (P2[0, sp_, a] + 0.05) / (n0 + 0.05 * A)
                    pj = (T[j, s, a] + 4.0 * prior) / (n + 4.0)  # a witness that saw little stays near the prior
                    lp[a] += wgt * (np.log(pj) - np.log(prior))
        best = lp.max()
        z = 0.0
        for a in range(A):
            p[a] = np.exp(lp[a] - best)
            z += p[a]
        for a in range(A):
            p[a] = 0.995 * p[a] / z + 0.005 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        prx = (P2[0, sp_, x] + 0.05) / (n0 + 0.05 * A)
        for j in range(NWIT):
            s = slots[j]
            n = tot[j, s]
            if n > 0:
                pj = (T[j, s, x] + 4.0 * prx) / (n + 4.0)
                c = cred[j, s]
                nc = c * pj / (c * pj + (1 - c) * prx)
                cred[j, s] = 0.9 * nc + 0.05
        P2[0, sp_, x] += 1
        t2[0, sp_] += 1
        for j in range(NWIT):
            T[j, slots[j], x] += 1
            tot[j, slots[j]] += 1
        if x == eot:
            w[:] = 0
            topic[:] = 0
            cur = 0
            plen = 0
        elif x == space:
            if cur != 0:
                if plen >= 4:
                    topic[1] = topic[0]
                    topic[0] = cur
                w[3], w[2], w[1], w[0] = w[2], w[1], w[0], cur
            cur = 0
            plen = 0
            l1 = 0
            l2 = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            plen += 1
            l2, l1 = l1, x + 1
    return bits


@njit(cache=True)
def vote_core(X, A, keyfn_id, chars_vowel, space):
    """Shared confidence-vote learner: base orders 0..2 + up to 3 extra keyed contexts mixed by confidence."""
    N, O, NK = len(X), 2, 3
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    K = np.zeros((NK, S, A), np.float32)
    kt = np.zeros((NK, S), np.float32)
    ku = np.zeros((NK, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    ks = np.zeros(NK, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    shape = np.int64(0)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 137)
        c1 = X[i - 1] if i > 0 else 255
        for k in range(NK):
            if keyfn_id == 0:  # bag of the last 3+k chars (order-free) + last char
                L = 3 + k
                bag = np.int64(0)
                for j in range(1, L + 1):
                    c = X[i - j] if i - j >= 0 else 255
                    bag += (np.int64(c) * 0x9E3779B1 + 7) ** 2 & 0xFFFFFFFF
                key = (bag * 131 + c1) * 7 + k
            else:  # vowel/consonant skeleton of the current word, with the last 0..2 real chars
                key = shape * 7 + k
                for j in range(1, k + 1):
                    c = X[i - j] if i - j >= 0 else 255
                    key = key * 257 + c
            h = (key * 2654435761 + 12345) & 0x7FFFFFFFFFFF
            ks[k] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, O, A, p)
        q = np.zeros(A)
        conf = 0.0
        for k in range(NK):
            s = ks[k]
            n = kt[k, s]
            if n > 0:
                c = n / (n + ku[k, s] + 2.0)
                for a in range(A):
                    q[a] += c * K[k, s, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(NK):
            upd(K, kt, ku, k, ks[k], x, 1.0)
        if x == space:
            shape = 0
        else:
            shape = (shape * 3 + (2 if chars_vowel[x] else 1)) & 0xFFFFFFFFF
    return bits


# 37. INFANT SEGMENTATION (Saffran's statistical learning): cut the stream into chunks wherever the next
#     char was surprising (low transitional probability); previous chunks + the partial chunk become context.
#     Units of variable length, discovered without spaces or a dictionary.
@njit(cache=True)
def infant(X, A, thr):
    N, O = len(X), 3
    NO = O + 1
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    NK = 3
    K = np.zeros((NK, S, A), np.float32)
    kt = np.zeros((NK, S), np.float32)
    ku = np.zeros((NK, S), np.float32)
    slots = np.zeros(NO, np.int64)
    ks = np.zeros(NK, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    ch = np.zeros(3, np.int64)
    cur = np.int64(0)
    for i in range(N):
        for o in range(NO):
            slots[o] = ctx_slot(X, i, o, 139)
        keys = (ch[0] * 7 + 1, (ch[1] * 1000003 + ch[0]) * 7 + 2, ((ch[2] * 1000003 + ch[1]) * 1000003 + ch[0]) * 7 + 3)
        for k in range(NK):
            h = (((keys[k] + 9) * 1000003) ^ (cur * 2654435761 + k)) & 0x7FFFFFFFFFFF
            ks[k] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        surprise = -np.log2(max(p[x], 1e-9))
        q = np.zeros(A)
        conf = 0.0
        for k in range(NK):
            s = ks[k]
            n = kt[k, s]
            if n > 0:
                c = n / (n + ku[k, s] + 2.0)
                for a in range(A):
                    q[a] += c * K[k, s, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(NK):
            upd(K, kt, ku, k, ks[k], x, 1.0)
        if surprise > thr and cur != 0:  # a dip in transitional probability: the chunk ends before x
            ch[2], ch[1], ch[0] = ch[1], ch[0], cur
            cur = np.int64(x + 1)
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 38. JURY OF CHUNKS: the jury of witnesses, but its clues are the organism's own surprise-cut chunks
#     instead of space-separated words, so nothing depends on the writing system having spaces.
@njit(cache=True)
def jury_chunks(X, A, thr, alpha):
    N, NWIT, O = len(X), 4, 3
    T0 = np.zeros((O + 1, S, A), np.float32)
    t0 = np.zeros((O + 1, S), np.float32)
    u0 = np.zeros((O + 1, S), np.float32)
    T = np.zeros((NWIT, S, A), np.float32)
    tot = np.zeros((NWIT, S), np.float32)
    P2 = np.zeros((S, A), np.float32)
    t2 = np.zeros(S, np.float32)
    bits = np.zeros(N)
    p = np.zeros(A)
    base = np.zeros(A)
    lp = np.zeros(A)
    ch = np.zeros(4, np.int64)
    cur = np.int64(0)
    s0 = np.zeros(O + 1, np.int64)
    slots = np.zeros(NWIT, np.int64)
    for i in range(N):
        for o in range(O + 1):
            s0[o] = ctx_slot(X, i, o, 149)
        wb_blend(T0, t0, u0, s0, O, A, base)
        clues = (ch[0] * 7 + 1, ch[1] * 7 + 2, ch[2] * 7 + 3, (ch[1] * 1000003 + ch[0]) * 7 + 4)
        hp = ((cur * 2654435761 + 99) ^ ((cur >> 13) * 0x9E3779B1)) & 0x7FFFFFFFFFFF
        sp_ = ((hp ^ (hp >> 17)) * 0x2545F491) & MASK
        n0 = t2[sp_]
        for a in range(A):
            prior = (P2[sp_, a] + 2.0 * base[a]) / (n0 + 2.0)
            lp[a] = np.log(prior)
        for j in range(NWIT):
            h = (((clues[j] + 3) * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            s = ((h ^ (h >> 17)) * 0x2545F491) & MASK
            slots[j] = s
            n = tot[j, s]
            if n > 0:
                for a in range(A):
                    prior = (P2[sp_, a] + 2.0 * base[a]) / (n0 + 2.0)
                    pj = (T[j, s, a] + 4.0 * prior) / (n + 4.0)
                    lp[a] += alpha * (np.log(pj) - np.log(prior))
        best = lp.max()
        z = 0.0
        for a in range(A):
            p[a] = np.exp(lp[a] - best)
            z += p[a]
        for a in range(A):
            p[a] = 0.995 * p[a] / z + 0.005 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        surprise = -np.log2(max(base[x], 1e-9))
        for o in range(O + 1):
            upd(T0, t0, u0, o, s0[o], x, 1.0)
        P2[sp_, x] += 1
        t2[sp_] += 1
        for j in range(NWIT):
            T[j, slots[j], x] += 1
            tot[j, slots[j]] += 1
        if surprise > thr and cur != 0:
            ch[3], ch[2], ch[1], ch[0] = ch[2], ch[1], ch[0], cur
            cur = np.int64(x + 1)
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 39. MEMORY OF EXCEPTIONS: short contexts give the rule; a long-context record is created only where the
#     learner was confidently wrong (top guess > 50% and it missed). Memory grows from its own failures.
@njit(cache=True)
def exceptions(X, A, L):
    N, O = len(X), 3
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    E = np.zeros((S, A), np.float32)
    et = np.zeros(S, np.float32)
    eu = np.zeros(S, np.float32)
    live = np.zeros(S, np.bool_)
    trust = np.ones((2, 2))
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 151)
        wb_blend(T, tot, uniq, slots, O, A, p)
        top = 0
        for a in range(A):
            if p[a] > p[top]:
                top = a
        conf_top = p[top]
        es = ctx_slot(X, i, L, 157)
        used = False
        if live[es] and et[es] > 0:
            used = True
            c = trust[0, 0] / (trust[0, 0] + trust[0, 1])
            for a in range(A):
                p[a] = (1 - c) * p[a] + c * E[es, a] / et[es]
        x = X[i]
        bits[i] = safe_bits(p[x])
        if used:
            best = 0
            for a in range(A):
                if E[es, a] > E[es, best]:
                    best = a
            trust[0, 0 if best == x else 1] += 1
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if live[es]:
            if E[es, x] == 0:
                eu[es] += 1
            E[es, x] += 1
            et[es] += 1
        elif conf_top > 0.5 and top != x:  # a confident mistake: remember the exception
            live[es] = True
            E[es, x] = 1
            et[es] = 1
            eu[es] = 1
    return bits


# 40. MEMORY OF ORIGINS (generative, time-reversed): for every char x remember what tends to stand k places
#     before it. Predict by Bayes: p(x | past) ~ p(x) * prod_k p(past[k] | x, k)^alpha. The future char is the
#     class and each past position an independent witness about it.
@njit(cache=True)
def origins(X, A, K, alpha):
    N = len(X)
    C = np.ones((K, A, A + 1), np.float32) * 0.1  # C[k, x, c]: char c stood k+1 before x
    cx = np.ones(A, np.float32)
    ck = np.ones((K, A + 1), np.float32)
    T2 = np.zeros((S, A), np.float32)
    t2 = np.zeros(S, np.float32)
    bits = np.zeros(N)
    lp = np.zeros(A)
    p = np.zeros(A)
    for i in range(N):
        s2 = ctx_slot(X, i, 2, 163)
        n2 = t2[s2]
        for a in range(A):
            prior = (T2[s2, a] + 1.0 * cx[a] / cx.sum()) / (n2 + 1.0)  # order-2 prior
            lp[a] = np.log(prior)
        for k in range(2, K):  # offsets beyond the order-2 prior
            c = X[i - k - 1] if i - k - 1 >= 0 else A
            for a in range(A):
                lp[a] += alpha * (np.log(C[k, a, c] / (cx[a] + 0.1 * (A + 1))) - np.log(ck[k, c] / cx.sum()))
        best = lp.max()
        z = 0.0
        for a in range(A):
            p[a] = np.exp(lp[a] - best)
            z += p[a]
        for a in range(A):
            p[a] = 0.995 * p[a] / z + 0.005 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        T2[s2, x] += 1
        t2[s2] += 1
        cx[x] += 1
        for k in range(K):
            c = X[i - k - 1] if i - k - 1 >= 0 else A
            C[k, x, c] += 1
            ck[k, c] += 1
    return bits


# 41. HIERARCHICAL SEGMENTATION: chunks cut by char-level surprise (as in 37), then the stream of chunks is
#     cut into phrases wherever the next chunk was surprising given the previous chunk. Contexts: last phrase,
#     last chunks, partial chunk.
@njit(cache=True)
def infant2(X, A, thr, thr2):
    N, O = len(X), 3
    NO = O + 1
    T = np.zeros((NO, S, A), np.float32)
    tot = np.zeros((NO, S), np.float32)
    uniq = np.zeros((NO, S), np.float32)
    NK = 4
    K = np.zeros((NK, S, A), np.float32)
    kt = np.zeros((NK, S), np.float32)
    ku = np.zeros((NK, S), np.float32)
    CB2 = 1 << 20
    cbig = np.zeros(CB2, np.float32)  # count of (prev chunk -> chunk) transitions
    cuni = np.zeros(CB2, np.float32)  # count of prev chunk
    slots = np.zeros(NO, np.int64)
    ks = np.zeros(NK, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    ch = np.zeros(3, np.int64)
    ph = np.zeros(2, np.int64)
    curph = np.int64(0)
    cur = np.int64(0)
    for i in range(N):
        for o in range(NO):
            slots[o] = ctx_slot(X, i, o, 167)
        keys = (ch[0] * 7 + 1, (ch[1] * 1000003 + ch[0]) * 7 + 2, (ph[0] * 1000003 + curph) * 7 + 3,
                (curph * 1000003 + ch[0]) * 7 + 4)
        for k in range(NK):
            h = (((keys[k] + 9) * 1000003) ^ (cur * 2654435761 + k)) & 0x7FFFFFFFFFFF
            ks[k] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        surprise = -np.log2(max(p[x], 1e-9))
        q = np.zeros(A)
        conf = 0.0
        for k in range(NK):
            s = ks[k]
            n = kt[k, s]
            if n > 0:
                c = n / (n + ku[k, s] + 2.0)
                for a in range(A):
                    q[a] += c * K[k, s, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        bits[i] = safe_bits(p[x])
        for o in range(NO):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(NK):
            upd(K, kt, ku, k, ks[k], x, 1.0)
        if surprise > thr and cur != 0:
            # chunk ends: how surprising was this chunk after the previous one?
            hb = ((ch[0] * 1000003 + cur) * 0x2545F491) & 0x7FFFFFFFFFFF
            bi = (hb ^ (hb >> 17)) & (CB2 - 1)
            ui = ((ch[0] * 0x9E3779B1) ^ ((ch[0] * 0x9E3779B1) >> 17)) & (CB2 - 1)
            pc = (cbig[bi] + 0.1) / (cuni[ui] + 1.0)
            cbig[bi] += 1
            cuni[ui] += 1
            if -np.log2(pc) > thr2:
                ph[1] = ph[0]
                ph[0] = curph
                curph = 0
            curph = (curph * 1000003 + cur) & 0x7FFFFFFFFFFF
            ch[2], ch[1], ch[0] = ch[1], ch[0], cur
            cur = np.int64(x + 1)
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
    return bits


# 42. EVOLVING AUTOMATA: a population of random finite-state machines (256 states each). Each machine reads
#     the text, moves between its states and counts what follows in each state: its state is its own private
#     definition of "context". Machines bet in a Kelly market; every 100k chars the poorest are replaced by
#     mutants of the richest (a few transitions rewired, memory reset).
@njit(cache=True)
def automata(X, A, P, Q):
    N = len(X)
    np.random.seed(11)
    tr = np.random.randint(0, Q, size=(P, Q, A)).astype(np.int32)
    # half of the machines are seeded as "last-2-chars"-like machines to start from something sensible
    for m in range(P // 2):
        for q in range(Q):
            for a in range(A):
                tr[m, q, a] = (q * 7 + a * 13 + m) % Q
    em = np.zeros((P, Q, A), np.float32)
    et = np.zeros((P, Q), np.float32)
    st = np.zeros(P, np.int32)
    W = np.ones(P) / P
    fit = np.zeros(P)
    T2 = np.zeros((S, A), np.float32)
    t2 = np.zeros(S, np.float32)
    bits = np.zeros(N)
    pm = np.zeros((P, A))
    p = np.zeros(A)
    for i in range(N):
        s2 = ctx_slot(X, i, 2, 173)
        n2 = t2[s2]
        for m in range(P):
            q = st[m]
            n = et[m, q]
            for a in range(A):
                b = (T2[s2, a] + 1.0 / A) / (n2 + 1.0)
                pm[m, a] = (em[m, q, a] + 2.0 * b) / (n + 2.0)
        for a in range(A):
            v = 0.0
            for m in range(P):
                v += W[m] * pm[m, a]
            p[a] = v
        x = X[i]
        bits[i] = safe_bits(p[x])
        for m in range(P):
            W[m] *= (pm[m, x] / p[x]) ** 0.5
            fit[m] = 0.99998 * fit[m] + np.log(pm[m, x])
        W /= W.sum()
        W = 0.98 * W + 0.02 / P
        T2[s2, x] += 1
        t2[s2] += 1
        for m in range(P):
            q = st[m]
            em[m, q, x] += 1
            et[m, q] += 1
            st[m] = tr[m, q, x]
        if (i + 1) % 100000 == 0:
            order = np.argsort(fit)
            for d in range(P // 4):
                dead = order[d]
                par = order[P - 1 - np.random.randint(0, P // 4)]
                tr[dead] = tr[par]
                for r in range(Q * A // 50):
                    tr[dead, np.random.randint(0, Q), np.random.randint(0, A)] = np.random.randint(0, Q)
                em[dead] = em[par]
                et[dead] = et[par]
                st[dead] = st[par]
                fit[dead] = fit[par]
                W[dead] = 1.0 / P
            W /= W.sum()
    return bits


# 43. SPREADING ACTIVATION: a semantic network learned across stories: for each word, which word most often
#     appears later in the same story. Words of the current story activate their strongest associates, and
#     those expected-but-not-yet-said words become extra witnesses of the jury.
@njit(cache=True)
def spread(X, A, space, eot, alpha):
    N, NWIT = len(X), 6
    VB = 1 << 18
    assoc = np.zeros(VB, np.int64)      # strongest associate (word hash) of a word slot
    assoc_c = np.zeros(VB, np.float32)
    pair_c = np.zeros(1 << 22, np.float32)
    T = np.zeros((NWIT, S, A), np.float32)
    tot = np.zeros((NWIT, S), np.float32)
    P2 = np.zeros((S, A), np.float32)
    t2 = np.zeros(S, np.float32)
    bits = np.zeros(N)
    p = np.zeros(A)
    lp = np.zeros(A)
    story = np.zeros(24, np.int64)
    ns = 0
    w = np.zeros(3, np.int64)
    cur = np.int64(0)
    plen = 0
    slots = np.zeros(NWIT, np.int64)
    for i in range(N):
        a0 = assoc[(story[ns - 1] * 0x9E3779B1 >> 7) & (VB - 1)] if ns > 0 else 0
        a1 = assoc[(story[ns - 2] * 0x9E3779B1 >> 7) & (VB - 1)] if ns > 1 else 0
        a2 = assoc[(story[0] * 0x9E3779B1 >> 7) & (VB - 1)] if ns > 0 else 0
        clues = (w[0] * 7 + 1, w[1] * 7 + 2, (story[ns - 1] if ns > 0 else 0) * 7 + 3, a0 * 7 + 4, a1 * 7 + 5, a2 * 7 + 6)
        hp = ((cur * 2654435761 + 99) ^ ((cur >> 13) * 0x9E3779B1)) & 0x7FFFFFFFFFFF
        sp_ = ((hp ^ (hp >> 17)) * 0x2545F491) & MASK
        n0 = t2[sp_]
        for a in range(A):
            lp[a] = np.log((P2[sp_, a] + 0.05) / (n0 + 0.05 * A))
        for j in range(NWIT):
            h = (((clues[j] + 3) * 1000003) ^ (cur * 2654435761 + j)) & 0x7FFFFFFFFFFF
            s = ((h ^ (h >> 17)) * 0x2545F491) & MASK
            slots[j] = s
            n = tot[j, s]
            if n > 0:
                for a in range(A):
                    prior = (P2[sp_, a] + 0.05) / (n0 + 0.05 * A)
                    pj = (T[j, s, a] + 4.0 * prior) / (n + 4.0)
                    lp[a] += alpha * (np.log(pj) - np.log(prior))
        best = lp.max()
        z = 0.0
        for a in range(A):
            p[a] = np.exp(lp[a] - best)
            z += p[a]
        for a in range(A):
            p[a] = 0.995 * p[a] / z + 0.005 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        P2[sp_, x] += 1
        t2[sp_] += 1
        for j in range(NWIT):
            T[j, slots[j], x] += 1
            tot[j, slots[j]] += 1
        if x == eot:
            ns = 0
            w[:] = 0
            cur = 0
            plen = 0
        elif x == space:
            if cur != 0:
                if plen >= 4:
                    for k in range(ns):  # every earlier story word now "predicts" this one
                        u = story[k]
                        key = ((u * 1000003 + cur) * 0x2545F491) & 0x7FFFFFFFFFFF
                        pi = (key ^ (key >> 19)) & ((1 << 22) - 1)
                        pair_c[pi] += 1
                        ui = (u * 0x9E3779B1 >> 7) & (VB - 1)
                        if pair_c[pi] > assoc_c[ui] and cur != u:
                            assoc_c[ui] = pair_c[pi]
                            assoc[ui] = cur
                    if ns < 24:
                        story[ns] = cur
                        ns += 1
                w[2], w[1], w[0] = w[1], w[0], cur
            cur = 0
            plen = 0
        else:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
            plen += 1
    return bits


# 44. REVERSE LEARNING IN DREAMS (Crick & Mitchison 1983): every 20k chars the learner dreams text from its own
#     model and UNLEARNS a little of what it dreamed (anti-Hebbian), weakening associations it produces more
#     often than reality confirms.
@njit(cache=True)
def unlearn(X, A, w_neg):
    N, O, DAY, DREAM = len(X), 5, 20000, 4000
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    np.random.seed(12)
    buf = np.zeros(DREAM + 16, np.uint8)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 179)
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if (i + 1) % DAY == 0 and i > 16:
            for k in range(16):
                buf[k] = X[i - 15 + k]
            for j in range(16, DREAM + 16):
                for o in range(O + 1):
                    slots[o] = ctx_slot(buf, j, o, 179)
                wb_blend(T, tot, uniq, slots, O, A, p)
                r = np.random.rand()
                acc = 0.0
                y = A - 1
                for a in range(A):
                    acc += p[a]
                    if acc >= r:
                        y = a
                        break
                buf[j] = y
                for o in range(2, O + 1):
                    s = slots[o]
                    if T[o, s, y] > w_neg:  # never erase a memory completely
                        T[o, s, y] -= w_neg
                        tot[o, s] -= w_neg
    return bits


# 45. CAST LIST: an explicit story-local lexicon. Every word said in the current story is kept; while a word is
#     being typed, the lexicon proposes continuations of the already-typed prefix in proportion to how often each
#     matching word was said in this story. How much to trust it is learned per prefix length (hit/miss counts).
@njit(cache=True)
def cast(X, A, space, eot):
    N, O = len(X), 5
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    MAXW, MAXL = 512, 24
    lex = np.zeros((MAXW, MAXL), np.int16)
    lexlen = np.zeros(MAXW, np.int64)
    lexcnt = np.zeros(MAXW, np.float64)
    nlex = 0
    cur = np.zeros(MAXL, np.int16)
    clen = 0
    trust = np.ones((MAXL + 1, 2))
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    q = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 181)
        wb_blend(T, tot, uniq, slots, O, A, p)
        # lexicon proposal
        for a in range(A):
            q[a] = 0.0
        qs = 0.0
        prev = X[i - 1] if i > 0 else space
        at_word = clen > 0 or prev == space or prev == eot or prev < 0
        if at_word and clen < MAXL:
            for w in range(nlex):
                L = lexlen[w]
                if L < clen:
                    continue
                ok = True
                for j in range(clen):
                    if lex[w, j] != cur[j]:
                        ok = False
                        break
                if ok:
                    nxt = lex[w, clen] if clen < L else space
                    q[nxt] += lexcnt[w]
                    qs += lexcnt[w]
        x = X[i]
        if qs > 0:
            c = trust[min(clen, MAXL), 0] / (trust[min(clen, MAXL), 0] + trust[min(clen, MAXL), 1])
            px = 0.0
            for a in range(A):
                p[a] = (1 - c) * p[a] + c * q[a] / qs
            best = 0
            for a in range(A):
                if q[a] > q[best]:
                    best = a
            trust[min(clen, MAXL), 0 if q[x] > 0 else 1] += 1
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == eot:
            nlex = 0
            clen = 0
        elif x == space or x < 0 or not (x != space):
            pass
        is_letter_like = x != space and x != eot
        if not is_letter_like:
            if clen > 0:
                found = -1
                for w in range(nlex):
                    if lexlen[w] == clen:
                        same = True
                        for j in range(clen):
                            if lex[w, j] != cur[j]:
                                same = False
                                break
                        if same:
                            found = w
                            break
                if found < 0 and nlex < MAXW:
                    found = nlex
                    nlex += 1
                    for j in range(clen):
                        lex[found, j] = cur[j]
                    lexlen[found] = clen
                if found >= 0:
                    lexcnt[found] += 1
            clen = 0
        else:
            if clen < MAXL:
                cur[clen] = x
            clen += 1
    return bits


@njit(cache=True)
def cast2(X, A, space, eot, letter):
    N, O = len(X), 5
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    MAXW, MAXL = 512, 24
    lex = np.zeros((MAXW, MAXL), np.int16)
    lexlen = np.zeros(MAXW, np.int64)
    lexcnt = np.zeros(MAXW, np.float64)
    nlex = 0
    cur = np.zeros(MAXL, np.int16)
    clen = 0
    trust = np.ones((MAXL + 1, 2))
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    q = np.zeros(A)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 181)
        wb_blend(T, tot, uniq, slots, O, A, p)
        # lexicon proposal
        for a in range(A):
            q[a] = 0.0
        qs = 0.0
        prev = X[i - 1] if i > 0 else space
        at_word = clen > 0 or not letter[prev]
        if at_word and clen < MAXL:
            for w in range(nlex):
                L = lexlen[w]
                if L < clen:
                    continue
                ok = True
                for j in range(clen):
                    if lex[w, j] != cur[j]:
                        ok = False
                        break
                if ok:
                    nxt = lex[w, clen] if clen < L else space
                    q[nxt] += lexcnt[w]
                    qs += lexcnt[w]
        x = X[i]
        if qs > 0:
            c = trust[min(clen, MAXL), 0] / (trust[min(clen, MAXL), 0] + trust[min(clen, MAXL), 1])
            px = 0.0
            for a in range(A):
                p[a] = (1 - c) * p[a] + c * q[a] / qs
            best = 0
            for a in range(A):
                if q[a] > q[best]:
                    best = a
            trust[min(clen, MAXL), 0 if q[x] > 0 else 1] += 1
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        if x == eot:
            nlex = 0
            clen = 0
        elif x == space or x < 0 or not (x != space):
            pass
        is_letter_like = letter[x]
        if not is_letter_like:
            if clen > 0:
                found = -1
                for w in range(nlex):
                    if lexlen[w] == clen:
                        same = True
                        for j in range(clen):
                            if lex[w, j] != cur[j]:
                                same = False
                                break
                        if same:
                            found = w
                            break
                if found < 0 and nlex < MAXW:
                    found = nlex
                    nlex += 1
                    for j in range(clen):
                        lex[found, j] = cur[j]
                    lexlen[found] = clen
                if found >= 0:
                    lexcnt[found] += 1
            clen = 0
        else:
            if clen < MAXL:
                cur[clen] = x
            clen += 1
    return bits


# 46. STRUCTURE SENSE (echolocation done right): coarse structural state -- quote open or not, words since the
#     last sentence end (bucketed), sentences so far in the story (bucketed) -- combined with the last 1-2 chars,
#     voted by confidence on top of short exact contexts (not chained into them).
@njit(cache=True)
def structure(X, A, space, dot, quote, eot, letter):
    N, O, NK = len(X), 2, 4
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    K = np.zeros((NK, S, A), np.float32)
    kt = np.zeros((NK, S), np.float32)
    ku = np.zeros((NK, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    ks = np.zeros(NK, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    qopen, wsince, nsent, inword = 0, 0, 0, False
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 191)
        c1 = X[i - 1] if i > 0 else 255
        c2 = X[i - 2] if i > 1 else 255
        wb = min(wsince, 15)
        sb = min(nsent, 7) if nsent < 8 else 8 + min((nsent - 8) // 4, 7)
        keys = ((qopen * 16 + wb) * 256 + c1, ((qopen * 16 + wb) * 256 + c1) * 256 + c2,
                (sb * 2 + qopen) * 256 + c1, ((sb * 16 + wb) * 2 + qopen) * 256 + c1)
        for k in range(NK):
            h = ((keys[k] + 1) * 2654435761 + k * 1000003) & 0x7FFFFFFFFFFF
            ks[k] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, O, A, p)
        q = np.zeros(A)
        conf = 0.0
        for k in range(NK):
            s = ks[k]
            n = kt[k, s]
            if n > 0:
                c = n / (n + ku[k, s] + 2.0)
                for a in range(A):
                    q[a] += c * K[k, s, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(NK):
            upd(K, kt, ku, k, ks[k], x, 1.0)
        if x == eot:
            qopen, wsince, nsent, inword = 0, 0, 0, False
            continue
        if x == quote:
            qopen = 1 - qopen
        if letter[x]:
            if not inword:
                wsince += 1
            inword = True
        else:
            inword = False
        if x == dot:
            nsent += 1
            wsince = 0
    return bits


# 47. SENTENCE OPENER: the first word of the current sentence (Do / What / Can / He / They / One ...) shapes how
#     the sentence ends ('?' vs '.') and when; contexts: opener + last word, opener + words-so-far + last char.
@njit(cache=True)
def opener(X, A, space, dot, qm, excl, quote, eot, letter):
    N, O, NK = len(X), 2, 3
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    K = np.zeros((NK, S, A), np.float32)
    kt = np.zeros((NK, S), np.float32)
    ku = np.zeros((NK, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    ks = np.zeros(NK, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    first = np.int64(0)
    lastw = np.int64(0)
    cur = np.int64(0)
    nw = 0
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 193)
        c1 = X[i - 1] if i > 0 else 255
        keys = ((first * 1000003 + lastw) * 7 + 1, (first * 256 + c1) * 7 + 2,
                (first * 1000003 + cur) * 7 + 3)
        for k in range(NK):
            h = ((keys[k] + 1) * 2654435761 + k * 1000003) & 0x7FFFFFFFFFFF
            ks[k] = ((h ^ (h >> 17)) * 0x2545F491) & MASK
        wb_blend(T, tot, uniq, slots, O, A, p)
        q = np.zeros(A)
        conf = 0.0
        for k in range(NK):
            s = ks[k]
            n = kt[k, s]
            if n > 0:
                c = n / (n + ku[k, s] + 2.0)
                for a in range(A):
                    q[a] += c * K[k, s, a] / n
                conf += c
        if conf > 0:
            lam = conf / (conf + 1.0)
            for a in range(A):
                p[a] = (1 - lam) * p[a] + lam * q[a] / conf
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            upd(T, tot, uniq, o, slots[o], x, 1.0)
        for k in range(NK):
            upd(K, kt, ku, k, ks[k], x, 1.0)
        if letter[x]:
            cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF
        else:
            if cur != 0:
                if nw == 0:
                    first = cur
                lastw = cur
                nw += 1
            cur = 0
            if x == dot or x == qm or x == excl or x == eot or x == quote:
                first, lastw, nw = 0, 0, 0
    return bits
