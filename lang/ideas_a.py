"""Learning rules 1-10, each a mechanism borrowed from another field. f(X, A) -> bits per char (prequential)."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core import S, ctx_slot, safe_bits, wb_blend  # noqa: E402


@njit(cache=True)
def norm_into(v, out, A, eps):
    s = 0.0
    for a in range(A):
        s += v[a] + eps
    for a in range(A):
        out[a] = (v[a] + eps) / s


# 1. ANT COLONY: pheromone on context->char edges, deposit on use, evaporation in time;
#    ants pick which trail (context length) to follow in proportion to its total pheromone.
@njit(cache=True)
def ant(X, A):
    N, O = len(X), 6
    tau = np.zeros((O + 1, S, A), np.float32)
    total = np.zeros((O + 1, S), np.float32)
    last = np.zeros((O + 1, S), np.int64)
    rho = 1e-5  # evaporation per char
    bits = np.zeros(N)
    p = np.zeros(A)
    po = np.zeros(A)
    slots = np.zeros(O + 1, np.int64)
    for i in range(N):
        for a in range(A):
            p[a] = 0.0
        wsum = 0.0
        for o in range(O + 1):
            s = ctx_slot(X, i, o, 3)
            slots[o] = s
            f = (1 - rho) ** (i - last[o, s])  # lazy evaporation
            for a in range(A):
                tau[o, s, a] *= f
            total[o, s] *= f
            last[o, s] = i
            w = (total[o, s] ** 0.5) * (o + 1)  # trail attractiveness
            if total[o, s] > 0:
                norm_into(tau[o, s], po, A, 0.02)
                for a in range(A):
                    p[a] += w * po[a]
                wsum += w
        if wsum == 0:
            for a in range(A):
                p[a] = 1.0 / A
        else:
            for a in range(A):
                p[a] = 0.99 * p[a] / wsum + 0.01 / A
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            tau[o, slots[o], x] += 1.0
            total[o, slots[o]] += 1.0
    return bits


# 2. IMMUNE SYSTEM (clonal selection): each context "epitope" holds a tiny repertoire of K antibodies
#    (predicted char, strength). Correct binders are cloned (strength up, affinity ~ context length),
#    wrong ones decay, and a successful antibody matures into the longer context (affinity maturation).
@njit(cache=True)
def immune(X, A):
    N, O, K = len(X), 8, 4
    ab_c = np.full((O + 1, S, K), -1, np.int16)
    ab_s = np.zeros((O + 1, S, K), np.float32)
    bits = np.zeros(N)
    uni = np.ones(A)
    p = np.zeros(A)
    slots = np.zeros(O + 1, np.int64)
    for i in range(N):
        for a in range(A):
            p[a] = 0.0
        for o in range(O + 1):
            s = ctx_slot(X, i, o, 5)
            slots[o] = s
            aff = 1.0 + o * o * 0.5
            for k in range(K):
                c = ab_c[o, s, k]
                if c >= 0:
                    p[c] += aff * ab_s[o, s, k]
        tot = p.sum()
        us = uni.sum()
        for a in range(A):
            p[a] = 0.9 * p[a] / tot + 0.1 * uni[a] / us if tot > 0 else uni[a] / us
        x = X[i]
        bits[i] = safe_bits(p[x])
        uni[x] += 1
        for o in range(O + 1):
            s = slots[o]
            hit = -1
            weakest, wv = 0, 1e30
            for k in range(K):
                if ab_c[o, s, k] == x:
                    hit = k
                elif ab_c[o, s, k] >= 0:
                    ab_s[o, s, k] *= 0.8  # non-binding clones fade
                if ab_s[o, s, k] < wv:
                    wv, weakest = ab_s[o, s, k], k
            if hit >= 0:
                ab_s[o, s, hit] += 1.0  # clonal expansion
            else:
                parent_ok = o == 0
                if o > 0:
                    for k in range(K):  # matures only from a parent context that already knows x
                        if ab_c[o - 1, slots[o - 1], k] == x and ab_s[o - 1, slots[o - 1], k] >= 1.0:
                            parent_ok = True
                if parent_ok or ab_c[o, s, weakest] < 0:
                    ab_c[o, s, weakest] = x
                    ab_s[o, s, weakest] = 1.0
    return bits


# 3. MARKET: traders = context models of length 0..7 plus a pattern-matcher; each bets its wealth
#    (Kelly) on its distribution; price = wealth-weighted mixture; a small tax redistributes wealth.
@njit(cache=True)
def market_core(X, A, regional, O):
    N = len(X)
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    nreg = A if regional else 1
    W = np.ones((nreg, O + 2)) / (O + 2)
    hist = np.zeros(1 << 20, np.int64) - 1
    bits = np.zeros(N)
    P = np.zeros((O + 2, A))
    p = np.zeros(A)
    slots = np.zeros(O + 1, np.int64)
    mlen = 0
    mptr = -1
    for i in range(N):
        for o in range(O + 1):
            s = ctx_slot(X, i, o, 7)
            slots[o] = s
            n = tot[o, s]
            for a in range(A):
                P[o, a] = (T[o, s, a] + 0.05) / (n + 0.05 * A)
        # pattern-matcher trader: continue the most recent identical 6-char past
        for a in range(A):
            P[O + 1, a] = 1.0 / A
        if mptr >= 0:
            conf = min(0.97, 0.5 + 0.04 * mlen)
            for a in range(A):
                P[O + 1, a] = (1 - conf) / A
            P[O + 1, X[mptr]] += conf
        r = X[i - 1] if (regional and i > 0) else 0
        ws = W[r].sum()
        for a in range(A):
            v = 0.0
            for t in range(O + 2):
                v += W[r, t] * P[t, a]
            p[a] = v / ws
        x = X[i]
        px = p[x]
        bits[i] = safe_bits(px)
        for t in range(O + 2):
            W[r, t] *= P[t, x] / px
        ws = W[r].sum()
        for t in range(O + 2):
            W[r, t] = 0.995 * W[r, t] / ws + 0.005 / (O + 2)  # tax and redistribute
        for o in range(O + 1):
            T[o, slots[o], x] += 1
            tot[o, slots[o]] += 1
        # update matcher
        if mptr >= 0 and X[mptr] == x:
            mlen += 1
            mptr += 1
        else:
            mlen = 0
            mptr = -1
        if i >= 6:
            h = ctx_slot(X, i + 1, 6, 11) & ((1 << 20) - 1)
            if mptr < 0 and hist[h] >= 0:
                mptr = hist[h]
            hist[h] = i + 1
    return bits


def market(X, A):
    return market_core(X, A, False, 7)


def market_regional(X, A):
    return market_core(X, A, True, 7)


# 4. CRYSTAL NUCLEATION: a context only "crystallizes" its own statistics once it is supersaturated
#    (seen >= theta times); until then its observations are dissolved into the parent context.
@njit(cache=True)
def crystal(X, A):
    N, O, theta = len(X), 7, 3.0
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    seen = np.zeros((O + 1, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        top = 0
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 13)
            if o == 0 or seen[o, slots[o]] >= theta:
                top = o
            else:
                break
        wb_blend(T, tot, uniq, slots, top, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            s = slots[o]
            seen[o, s] += 1
            if o <= top + 1:
                if T[o, s, x] == 0:
                    uniq[o, s] += 1
                T[o, s, x] += 1
                tot[o, s] += 1
    return bits


# 5. HYPERDIMENSIONAL MEMORY: context = bundle of position-bound random hypervectors of the last
#    chars; one prototype accumulator per next char; predict by similarity. Pure superposition, no tables.
@njit(cache=True)
def hdc(X, A):
    N, D, L = len(X), 512, 6
    np.random.seed(0)
    CV = np.sign(np.random.randn(A + 1, D))
    M = np.zeros((A, D))
    cnt = np.ones(A)
    ctx = np.zeros(D)
    bits = np.zeros(N)
    p = np.zeros(A)
    sim = np.zeros(A)
    betas = np.array([2.0, 6.0, 15.0, 40.0])
    pt = np.zeros((4, A))
    wt = np.ones(4) / 4
    for i in range(N):
        for d in range(D):
            ctx[d] = 0.0
        for k in range(1, L + 1):
            c = X[i - k] if i - k >= 0 else A
            w = 1.0 / k
            # bind position by rotation, bind pairs (k, k+1) by elementwise product for order info
            c2 = X[i - k - 1] if i - k - 1 >= 0 else A
            for d in range(D):
                ctx[d] += w * CV[c, (d + k * 7) % D] * (1.0 + 0.5 * CV[c2, (d + k * 13) % D])
        cn = 0.0
        for d in range(D):
            cn += ctx[d] * ctx[d]
        cn = np.sqrt(cn) + 1e-9
        for a in range(A):
            s = 0.0
            mn = 0.0
            for d in range(D):
                s += M[a, d] * ctx[d]
                mn += M[a, d] * M[a, d]
            sim[a] = s / (np.sqrt(mn) + 1e-9) / cn
        # four temperatures compete as traders (Kelly wealth)
        for a in range(A):
            p[a] = 0.0
        for t in range(4):
            z = 0.0
            for a in range(A):
                pt[t, a] = cnt[a] * np.exp(betas[t] * sim[a])
                z += pt[t, a]
            for a in range(A):
                pt[t, a] = 0.99 * pt[t, a] / z + 0.01 / A
                p[a] += wt[t] * pt[t, a]
        x = X[i]
        bits[i] = safe_bits(p[x])
        for t in range(4):
            wt[t] *= pt[t, x] / p[x]
        wt /= wt.sum()
        for d in range(D):
            M[x, d] += ctx[d]
        cnt[x] += 1
    return bits


# 6. SPARSE DISTRIBUTED MEMORY (Kanerva): context hypervector thresholded to a binary address;
#    write next-char counts into the k nearest of many random hard locations; read the same way.
@njit(cache=True)
def sdm(X, A):
    N, D, L, NL, K = len(X), 256, 5, 8192, 24
    W64 = D // 64
    np.random.seed(1)
    CV = np.sign(np.random.randn(A + 1, D))
    loc = np.random.randint(0, 2 ** 31, size=(NL, W64 * 2)).astype(np.uint64)
    locw = np.zeros((NL, W64), np.uint64)
    for l in range(NL):
        for w in range(W64):
            locw[l, w] = (loc[l, 2 * w] << np.uint64(32)) ^ loc[l, 2 * w + 1]
    C = np.zeros((NL, A), np.float32)
    ctx = np.zeros(D)
    addr = np.zeros(W64, np.uint64)
    dist = np.zeros(NL, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    uni = np.ones(A)
    for i in range(N):
        for d in range(D):
            ctx[d] = 0.0
        for k in range(1, L + 1):
            c = X[i - k] if i - k >= 0 else A
            for d in range(D):
                ctx[d] += CV[c, (d + k * 31) % D] * (L + 1 - k)
        for w in range(W64):
            v = np.uint64(0)
            for b in range(64):
                if ctx[w * 64 + b] > 0:
                    v |= np.uint64(1) << np.uint64(b)
            addr[w] = v
        for l in range(NL):
            h = 0
            for w in range(W64):
                y = addr[w] ^ locw[l, w]
                # popcount
                y = y - ((y >> np.uint64(1)) & np.uint64(0x5555555555555555))
                y = (y & np.uint64(0x3333333333333333)) + ((y >> np.uint64(2)) & np.uint64(0x3333333333333333))
                y = (y + (y >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
                h += int((y * np.uint64(0x0101010101010101)) >> np.uint64(56))
            dist[l] = h
        near = np.argsort(dist)[:K]
        for a in range(A):
            p[a] = 0.0
        tot = 0.0
        for j in near:
            for a in range(A):
                p[a] += C[j, a]
                tot += C[j, a]
        us = uni.sum()
        for a in range(A):
            p[a] = (p[a] + 2.0 * uni[a] / us) / (tot + 2.0)
        x = X[i]
        bits[i] = safe_bits(p[x])
        uni[x] += 1
        for j in near:
            C[j, x] += 1
    return bits


# 7. ECHO RESERVOIR + HASHED READOUT: a fixed random recurrent network listens to the text; its state is
#    cut by random hyperplanes into buckets (locality-sensitive hashing); each bucket counts next chars.
@njit(cache=True)
def reservoir(X, A):
    N, H, NB, BITS = len(X), 256, 6, 16
    np.random.seed(2)
    Win = np.random.randn(A, H) * 0.8
    Wr = np.random.randn(H, H) * (0.95 / np.sqrt(H))
    for a in range(H):
        for b in range(H):
            if np.random.rand() > 0.1:
                Wr[a, b] = 0.0
    Wr *= np.sqrt(10.0)
    P = np.random.randn(NB, BITS, H)
    T = np.zeros((NB, 1 << BITS, A), np.float32)
    tot = np.zeros((NB, 1 << BITS), np.float32)
    uniq = np.zeros((NB, 1 << BITS), np.float32)
    h = np.zeros(H)
    hn = np.zeros(H)
    b_idx = np.zeros(NB, np.int64)
    uni = np.ones(A)
    bits = np.zeros(N)
    p = np.zeros(A)
    for i in range(N):
        if i > 0:
            c = X[i - 1]
            for a in range(H):
                s = Win[c, a]
                for b in range(H):
                    s += Wr[a, b] * h[b]
                hn[a] = np.tanh(s)
            h[:] = hn
        us = uni.sum()
        for a in range(A):
            p[a] = uni[a] / us
        for t in range(NB):
            key = 0
            for k in range(BITS):
                s = 0.0
                for b in range(H):
                    s += P[t, k, b] * h[b]
                if s > 0:
                    key |= 1 << k
            b_idx[t] = key
            n = tot[t, key]
            if n > 0:
                lam = n / (n + uniq[t, key])
                for a in range(A):
                    p[a] = (1 - lam / NB) * p[a] + (lam / NB) * T[t, key, a] / n
        x = X[i]
        bits[i] = safe_bits(p[x])
        uni[x] += 1
        for t in range(NB):
            k = b_idx[t]
            if T[t, k, x] == 0:
                uniq[t, k] += 1
            T[t, k, x] += 1
            tot[t, k] += 1
    return bits


# 8. GRAVITY: every context and every char is a particle in 16-D space; the observed next char pulls
#    its context particle (and is pulled), mispredicted chars are pushed away; p ~ exp(-distance^2).
@njit(cache=True)
def gravity(X, A):
    N, Dm, O = len(X), 16, 3
    np.random.seed(3)
    E = np.random.randn(A, Dm) * 0.1
    C = np.random.randn(O + 1, S, Dm) * 0.1
    bits = np.zeros(N)
    p = np.zeros(A)
    g = np.zeros(Dm)
    slots = np.zeros(O + 1, np.int64)
    eta = 0.05
    for i in range(N):
        for d in range(Dm):
            g[d] = 0.0
        for o in range(O + 1):
            s = ctx_slot(X, i, o, 17)
            slots[o] = s
            for d in range(Dm):
                g[d] += C[o, s, d]
        best = -1e30
        for a in range(A):
            dd = 0.0
            for d in range(Dm):
                t = g[d] - E[a, d]
                dd += t * t
            p[a] = -dd
            if p[a] > best:
                best = p[a]
        z = 0.0
        for a in range(A):
            p[a] = np.exp(p[a] - best)
            z += p[a]
        for a in range(A):
            p[a] /= z
        x = X[i]
        bits[i] = safe_bits(max(p[x], 1e-6))
        # forces: attraction to the true char, repulsion from expected position
        for d in range(Dm):
            mean = 0.0
            for a in range(A):
                mean += p[a] * E[a, d]
            force = (E[x, d] - mean)
            for o in range(O + 1):
                C[o, slots[o], d] += eta * force
            E[x, d] += eta * 0.1 * (g[d] - E[x, d])
    return bits


# 9. SLEEP CONSOLIDATION: a hippocampus (long exact contexts) learns instantly; the cortex (short
#    contexts) only learns during "sleep" every 20k chars, by replaying the day twice.
@njit(cache=True)
def sleep(X, A):
    N, O, DAY = len(X), 7, 20000
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    day_start = 0
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 19)
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(4, O + 1):  # hippocampus: immediate
            s = slots[o]
            if T[o, s, x] == 0:
                uniq[o, s] += 1
            T[o, s, x] += 1
            tot[o, s] += 1
        if (i + 1) % DAY == 0:  # sleep: replay into cortex (orders 0..3)
            for rep in range(2):
                for j in range(day_start, i + 1):
                    for o in range(4):
                        s = ctx_slot(X, j, o, 19)
                        y = X[j]
                        if T[o, s, y] == 0:
                            uniq[o, s] += 1
                        T[o, s, y] += 0.5
                        tot[o, s] += 0.5
            day_start = i + 1
    return bits


# 10. DREAMING: like the base learner, but every 20k chars it dreams 4k chars from its own model and
#     learns from the dream at low weight (self-rehearsal of what it believes).
@njit(cache=True)
def dream(X, A):
    N, O, DAY, DREAM = len(X), 6, 20000, 4000
    T = np.zeros((O + 1, S, A), np.float32)
    tot = np.zeros((O + 1, S), np.float32)
    uniq = np.zeros((O + 1, S), np.float32)
    slots = np.zeros(O + 1, np.int64)
    bits = np.zeros(N)
    p = np.zeros(A)
    np.random.seed(4)
    buf = np.zeros(DREAM + 16, np.uint8)
    for i in range(N):
        for o in range(O + 1):
            slots[o] = ctx_slot(X, i, o, 23)
        wb_blend(T, tot, uniq, slots, O, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(O + 1):
            s = slots[o]
            if T[o, s, x] == 0:
                uniq[o, s] += 1
            T[o, s, x] += 1
            tot[o, s] += 1
        if (i + 1) % DAY == 0 and i > 16:
            for k in range(16):
                buf[k] = X[i - 15 + k]
            for j in range(16, DREAM + 16):
                for o in range(O + 1):
                    slots[o] = ctx_slot(buf, j, o, 23)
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
                for o in range(1, O + 1):
                    s = slots[o]
                    T[o, s, y] += 0.2
                    tot[o, s] += 0.2
    return bits
