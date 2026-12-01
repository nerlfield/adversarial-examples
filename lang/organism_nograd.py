"""The organism: an online language learner assembled from the mechanisms that survived the overnight
tournament. It learns from every character it is fed, instantly (no epochs, no backprop through time),
and can write text.

Traders (each outputs a full next-char distribution):
  0 crystal   context memory of orders 0..6; a context gets its own statistics only after 3 sightings
  1 words     previous word / previous two words + the part of the current word typed so far
  2 contagion three infection speeds (fast one wiped at each new story) over recent 2..4-char patterns
  3 deja vu   continue the longest recent repeat of the last 5+ chars, trust learned per match length
  4 story     words already used in this story shape how the next word is spelled
  5 gravity   64-D particles; a context is the centre of mass of its pieces, so unseen contexts still land
  6 cortex    a small online LSTM: slow to learn, but generalizes; the market decides how much it is trusted
Market: one wallet per previous char; traders bet (Kelly), wealth moves to whoever predicted better,
a 0.2% tax keeps every trader alive.

Writing: sample from the market's distribution (temperature); working memory (story words, current word)
follows the text being written, long-term memory does not change.
"""
import time
from pathlib import Path

import numpy as np
from numba import njit

ACAP = 128            # alphabet capacity (ids); the last id is "unknown"
NT = 10               # traders (6 = cortex or jury, 7 = infant chunks, 8 = cast list, 9 = structure sense)
SB2, NSK = 20, 4       # structure tables
MAXW, MAXL = 512, 24  # cast list: words per story, letters per word
KB, NCH = 20, 3        # chunk tables
CUT = 2.0              # bits of surprise at which the stream is cut into a new chunk
O = 8                 # crystal orders 0..O
ORD_BITS = np.array([0, 7, 14, 20, 21, 21, 21, 21, 21])
ORD_OFF = np.concatenate([[0], np.cumsum(1 << ORD_BITS)])
WB, SB, GB = 20, 20, 18   # word / story / gravity table bits
CB, NS, CO = 16, 3, 3     # contagion: table bits, speeds, orders (2,3,4)
DIM = 64
GRAVITY = False       # the only gradient-trained mechanism; False = a fully gradient-free organism
NGF = 8               # gravity features
HB = 22               # deja vu hash table bits
# running state indices
R_CUR, R_W1, R_W2, R_PLEN, R_NREC, R_STORY, R_MPTR, R_MLEN = range(8)
R_REC = 8             # 6 recent story words
R_W3 = 14
R_L1, R_L2, R_END = 15, 16, 17   # last two letters of the current word, ending of the previous word
R_K0, R_K1, R_K2, R_KC = 18, 19, 20, 21  # last three self-found chunks and the current one
R_QO, R_WS, R_NS, R_IW = 22, 23, 24, 25  # quote open, words since sentence end, sentences in story, inside a word
NR = 26
JB = 20                # jury witness table bits
NJ = 6                 # witnesses
JALPHA = 0.4
JCRED = False          # learned witness credibility: helps a bare ensemble, not under the market


# ------------------------------------------------------------------------------------------ hashing
@njit(cache=True)
def hctx(H, n, o, salt):
    h = np.int64(salt * 2654435761 + o * 97)
    for k in range(1, o + 1):
        c = H[n - k] if n - k >= 0 else 255
        h = (h * 1000003 + c + 1) & 0x7FFFFFFFFFFF
    h ^= h >> 17
    return (h * 0x2545F491) & 0x7FFFFFFFFFFF


@njit(cache=True)
def mix64(a, b):
    h = ((a * 1000003) ^ (b * 2654435761 + 12345)) & 0x7FFFFFFFFFFF
    h ^= h >> 17
    return (h * 0x2545F491) & 0x7FFFFFFFFFFF


# --------------------------------------------------------------------------------------- prediction
@njit(cache=True)
def tagof(h):
    return np.uint16(((h >> 40) & 0xFFFF) | 1)


@njit(cache=True)
def wb_add(T, tot, uq, s, A, p):
    n = tot[s]
    if n > 0:
        lam = n / (n + uq[s])
        for a in range(A):
            p[a] = lam * T[s, a] / n + (1 - lam) * p[a]


@njit(cache=True)
def predict(H, n, rs, A, eot, space, cT, ctot, cuq, cseen, wT, wtot, wuq, fT, ftot, flast, sT, stot, suq,
            gC, gE, gb, hist, mok, P, slots, wsl, fsl, ssl, gsl, decay, uni, ctag, wtag, stag, tg, ccr, chainx):
    """Fill P[NT, A] with each trader's distribution for the char at position n."""
    us = 0.0
    for a in range(A):
        us += uni[a]
    # 0 crystal
    top = 0
    for o in range(O + 1):
        h = hctx(H, n, o, 1)
        s = ORD_OFF[o] + (h & ((1 << ORD_BITS[o]) - 1))
        slots[o] = s
        tg[o] = tagof(h)
        if o == 0 or (cseen[s] >= 1 and ctag[s] == tg[o]):
            top = o
    for a in range(A):
        P[0, a] = uni[a] / us
    for o in range(top + 1):
        s = slots[o]
        for a in range(A):
            chainx[o, a] = P[0, a]  # the parent's distribution before this context speaks
        if ctag[s] == tg[o] and ctot[s] > 0:
            # credit rating: trust in this context over its parent, learned from its own track record
            c = ccr[s] if ccr[s] >= 0 else ctot[s] / (ctot[s] + cuq[s])
            cn = ctot[s]
            for a in range(A):
                P[0, a] = c * cT[s, a] / cn + (1 - c) * P[0, a]
    # shared low-order distribution (orders 0..2), used as fallback by other traders
    base = np.empty(A)
    for a in range(A):
        base[a] = uni[a] / us
    for o in range(3):
        if ctag[slots[o]] == tg[o]:
            wb_add(cT, ctot, cuq, slots[o], A, base)
    # 1 words
    for a in range(A):
        P[1, a] = base[a]
    h = mix64(rs[R_W1], rs[R_CUR] + 1)
    wsl[0] = h & ((1 << WB) - 1)
    tg[O + 1] = tagof(h)
    h = mix64(rs[R_W2] * 31 + rs[R_W1], rs[R_CUR] + 2)
    wsl[1] = (1 << WB) + (h & ((1 << WB) - 1))
    tg[O + 2] = tagof(h)
    h = mix64((rs[R_W3] * 31 + rs[R_W2]) * 31 + rs[R_W1], rs[R_CUR] + 3)
    wsl[2] = (2 << WB) + (h & ((1 << WB) - 1))
    tg[O + 9] = tagof(h)
    for j in range(3):
        if wtag[wsl[j]] == tg[O + 1 + j if j < 2 else O + 9]:
            wb_add(wT, wtot, wuq, wsl[j], A, P[1])
    # 2 contagion: three speeds, each a weighted vote of orders 2..4, blended with crystal
    for a in range(A):
        P[2, a] = 0.0
    for sp in range(NS):
        q = np.zeros(A)
        qs = 0.0
        for k in range(CO):
            tb = sp * CO + k
            s = tb * (1 << CB) + (hctx(H, n, k + 2, 97 + sp) & ((1 << CB) - 1))
            fsl[tb] = s
            f = decay[sp] ** (n - flast[s])
            if sp == 0 and flast[s] < rs[R_STORY]:
                f = 0.0
            flast[s] = n
            ftot[s] *= f
            if ftot[s] > 0.01:
                for a in range(A):
                    fT[s, a] *= f
                    q[a] += (k + 1) * fT[s, a] / ftot[s]
                qs += k + 1
            else:
                ftot[s] = 0.0
                for a in range(A):
                    fT[s, a] = 0.0
        for a in range(A):
            P[2, a] += (0.95 * q[a] / qs + 0.05 * P[0, a]) / NS if qs > 0 else P[0, a] / NS
    # 3 deja vu
    for a in range(A):
        P[3, a] = base[a]
    if rs[R_MPTR] >= 0:
        L = min(rs[R_MLEN], 63)
        conf = mok[L, 0] / (mok[L, 0] + mok[L, 1])
        g = H[rs[R_MPTR]]
        for a in range(A):
            P[3, a] *= (1 - conf)
        P[3, g] += conf
    # 4 story
    for a in range(A):
        P[4, a] = P[0, a]
    q = np.zeros(A)
    conf = 0.0
    for r in range(rs[R_NREC]):
        h = mix64(rs[R_REC + r], rs[R_CUR] + 17)
        s = h & ((1 << SB) - 1)
        ssl[r] = s
        tg[O + 3 + r] = tagof(h)
        m = stot[s] if stag[s] == tg[O + 3 + r] else 0.0
        if m > 0:
            c = m / (m + suq[s] + 1.0)
            for a in range(A):
                q[a] += c * sT[s, a] / m
            conf += c
    if conf > 0:
        lam = conf / (conf + 1.0)
        for a in range(A):
            P[4, a] = (1 - lam) * P[4, a] + lam * q[a] / conf
    # 5 gravity
    g = np.zeros(DIM)
    for o in range(1, 6):
        gsl[o - 1] = (o - 1) * (1 << GB) + (hctx(H, n, o, 101) & ((1 << GB) - 1))
    gsl[5] = 5 * (1 << GB) + (mix64(rs[R_W1], rs[R_CUR] + 5) & ((1 << GB) - 1))
    gsl[6] = 6 * (1 << GB) + (mix64(0, rs[R_CUR] + 7) & ((1 << GB) - 1))
    gsl[7] = 7 * (1 << GB) + (mix64(rs[R_W2] * 31 + rs[R_W1], rs[R_CUR] + 9) & ((1 << GB) - 1))
    for f in range(NGF):
        for d in range(DIM):
            g[d] += gC[gsl[f], d]
    best = -1e30
    for a in range(A):
        v = gb[a]
        for d in range(DIM):
            v += g[d] * gE[a, d]
        P[5, a] = v
        if v > best:
            best = v
    z = 0.0
    for a in range(A):
        P[5, a] = np.exp(P[5, a] - best)
        z += P[5, a]
    for a in range(A):
        P[5, a] = 0.97 * P[5, a] / z + 0.03 * base[a] if GRAVITY else P[0, a]
    return g


@njit(cache=True)
def jury_slots(rs, js):
    """slot of each witness: its clue + the partial current word; js[NJ] = the spelling prior's slot"""
    t0 = rs[R_REC + rs[R_NREC] - 1] if rs[R_NREC] > 0 else 0
    t1 = rs[R_REC + rs[R_NREC] - 2] if rs[R_NREC] > 1 else 0
    clues = (rs[R_W1] * 7 + 1, rs[R_W2] * 7 + 2, rs[R_W3] * 7 + 3, t0 * 7 + 4, t1 * 7 + 5, rs[R_END] * 7 + 6)
    for j in range(NJ):
        h = (((clues[j] + 3) * 1000003) ^ (rs[R_CUR] * 2654435761 + j)) & 0x7FFFFFFFFFFF
        js[j] = j * (1 << JB) + (((h ^ (h >> 17)) * 0x2545F491) & ((1 << JB) - 1))
    h = ((rs[R_CUR] * 2654435761 + 99) ^ ((rs[R_CUR] >> 13) * 0x9E3779B1)) & 0x7FFFFFFFFFFF
    js[NJ] = NJ * (1 << JB) + (((h ^ (h >> 17)) * 0x2545F491) & ((1 << JB) - 1))


@njit(cache=True)
def jury_predict(rs, A, jT, jtot, jcr, js, out):
    """Jury of witnesses (naive Bayes): each witness's testimony, smoothed toward the spelling prior,
    is multiplied in as independent evidence (tempered by JALPHA)."""
    jury_slots(rs, js)
    sp = js[NJ]
    n0 = jtot[sp]
    prior = np.empty(A)
    for a in range(A):
        prior[a] = (jT[sp, a] + 0.05) / (n0 + 0.05 * A)
        out[a] = np.log(prior[a])
    for j in range(NJ):
        s = js[j]
        n = jtot[s]
        if n > 0:
            wgt = 2.0 * JALPHA * jcr[s] if JCRED else JALPHA
            for a in range(A):
                pj = (jT[s, a] + 4.0 * prior[a]) / (n + 4.0)
                out[a] += wgt * (np.log(pj) - np.log(prior[a]))
    best = -1e30
    for a in range(A):
        if out[a] > best:
            best = out[a]
    z = 0.0
    for a in range(A):
        out[a] = np.exp(out[a] - best)
        z += out[a]
    for a in range(A):
        out[a] = 0.995 * out[a] / z + 0.005 / A


@njit(cache=True)
def jury_learn(jT, jtot, jcr, js, x):
    sp = js[NJ]
    prx = (jT[sp, x] + 0.05) / (jtot[sp] + 0.05 * jT.shape[1])
    for j in range(NJ if JCRED else 0):  # witnesses whose testimony beat the prior gain credibility
        s = js[j]
        n = jtot[s]
        if n > 0:
            pj = (jT[s, x] + 4.0 * prx) / (n + 4.0)
            c = jcr[s]
            nc = c * pj / (c * pj + (1 - c) * prx)
            jcr[s] = 0.9 * nc + 0.05
    for j in range(NJ + 1):
        s = js[j]
        if jT[s, x] >= 255:
            t = 0.0
            for a in range(jT.shape[1]):
                jT[s, a] = jT[s, a] // 2
                t += jT[s, a]
            jtot[s] = t
        jT[s, x] += 1
        jtot[s] += 1


@njit(cache=True)
def chunk_predict(rs, A, kT, ktot, kuq, ktag, ks, tgk, base, out):
    """Infant segmentation: contexts are the last 1..3 chunks the organism cut for itself + the partial chunk."""
    keys = (rs[R_K0] * 7 + 1, (rs[R_K1] * 1000003 + rs[R_K0]) * 7 + 2,
            ((rs[R_K2] * 1000003 + rs[R_K1]) * 1000003 + rs[R_K0]) * 7 + 3)
    q = np.zeros(A)
    conf = 0.0
    for k in range(NCH):
        h = (((keys[k] + 9) * 1000003) ^ (rs[R_KC] * 2654435761 + k)) & 0x7FFFFFFFFFFF
        h = ((h ^ (h >> 17)) * 0x2545F491) & 0x7FFFFFFFFFFF
        s = k * (1 << KB) + (h & ((1 << KB) - 1))
        ks[k] = s
        tgk[k] = tagof(h)
        m = ktot[s] if ktag[s] == tgk[k] else 0.0
        if m > 0:
            c = m / (m + kuq[s] + 2.0)
            for a in range(A):
                q[a] += c * kT[s, a] / m
            conf += c
    lam = conf / (conf + 1.0)
    for a in range(A):
        out[a] = (1 - lam) * base[a] + (lam * q[a] / conf if conf > 0 else 0.0)


@njit(cache=True)
def chunk_advance(rs, x, surprise):
    if surprise > CUT and rs[R_KC] != 0:
        rs[R_K2] = rs[R_K1]
        rs[R_K1] = rs[R_K0]
        rs[R_K0] = rs[R_KC]
        rs[R_KC] = x + 1
    else:
        rs[R_KC] = (rs[R_KC] * 131 + x + 1) & 0x7FFFFFFFFFFF


@njit(cache=True)
def cast_predict(lex, lexlen, lexcnt, nlex, cur, clen, at_word, ctrust, base, A, space, out):
    """Cast list: the words already said in this story propose continuations of the typed prefix."""
    for a in range(A):
        out[a] = base[a]
    if not at_word or clen >= MAXL:
        return
    q = np.zeros(A)
    qs = 0.0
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
    if qs > 0:
        c = ctrust[clen, 0] / (ctrust[clen, 0] + ctrust[clen, 1])
        for a in range(A):
            out[a] = (1 - c) * base[a] + c * q[a] / qs


@njit(cache=True)
def cast_learn(lex, lexlen, lexcnt, cs, cur, x, letter, ctrust, eot, A, space):
    """cs = [nlex, clen, last_had_proposal]; update trust and the story lexicon after char x."""
    nlex, clen = cs[0], cs[1]
    if cs[2] == 1:
        # did the lexicon contain x as a proposal? recompute cheaply: any matching word continues with x
        hit = False
        for w in range(nlex):
            L = lexlen[w]
            if L < clen:
                continue
            ok = True
            for j in range(clen):
                if lex[w, j] != cur[j]:
                    ok = False
                    break
            if ok and ((lex[w, clen] if clen < L else space) == x):
                hit = True
                break
        ctrust[min(clen, MAXL - 1), 0 if hit else 1] += 1
    if x == eot:
        cs[0] = 0
        cs[1] = 0
        return
    if not letter[x]:
        if clen > 0 and clen <= MAXL:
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
                cs[0] = nlex + 1
                for j in range(clen):
                    lex[found, j] = cur[j]
                lexlen[found] = clen
                lexcnt[found] = 0
            if found >= 0:
                lexcnt[found] += 1
        cs[1] = 0
    else:
        if clen < MAXL:
            cur[clen] = x
        cs[1] = clen + 1


@njit(cache=True)
def structure_predict(H, n, rs, A, xT, xtot, xuq, xtag, xs, tgx, base, out):
    """Structure sense: quote open?, words since the sentence ended, sentences in the story, with the last chars."""
    c1 = H[n - 1] if n > 0 else 255
    c2 = H[n - 2] if n > 1 else 255
    qo, wb, ns = rs[R_QO], min(rs[R_WS], 15), rs[R_NS]
    sb = min(ns, 7) if ns < 8 else 8 + min((ns - 8) // 4, 7)
    keys = ((qo * 16 + wb) * 256 + c1, ((qo * 16 + wb) * 256 + c1) * 256 + c2,
            (sb * 2 + qo) * 256 + c1, ((sb * 16 + wb) * 2 + qo) * 256 + c1)
    q = np.zeros(A)
    conf = 0.0
    for k in range(NSK):
        h = ((keys[k] + 1) * 2654435761 + k * 1000003) & 0x7FFFFFFFFFFF
        h = ((h ^ (h >> 17)) * 0x2545F491) & 0x7FFFFFFFFFFF
        s = k * (1 << SB2) + (h & ((1 << SB2) - 1))
        xs[k] = s
        tgx[k] = tagof(h)
        m = xtot[s] if xtag[s] == tgx[k] else 0.0
        if m > 0:
            c = m / (m + xuq[s] + 2.0)
            for a in range(A):
                q[a] += c * xT[s, a] / m
            conf += c
    lam = conf / (conf + 1.0)
    for a in range(A):
        out[a] = (1 - lam) * base[a] + (lam * q[a] / conf if conf > 0 else 0.0)


@njit(cache=True)
def structure_advance(rs, x, eot, dot, quote, letter):
    if x == eot:
        rs[R_QO] = 0
        rs[R_WS] = 0
        rs[R_NS] = 0
        rs[R_IW] = 0
        return
    if x == quote:
        rs[R_QO] = 1 - rs[R_QO]
    if letter[x]:
        if rs[R_IW] == 0:
            rs[R_WS] += 1
        rs[R_IW] = 1
    else:
        rs[R_IW] = 0
    if x == dot:
        rs[R_NS] += 1
        rs[R_WS] = 0


@njit(cache=True)
def market_mix(P, W, H, n, A, p, Q, mlen):
    """Exchange of exchanges. Linear exchanges (wealth-weighted average of traders): global, by previous char,
    by previous two chars, by length of the current deja-vu match. Plus one geometric exchange (traders'
    probabilities multiplied, like independent evidence, weighted by the previous-char wallets, sharpened 1.4x).
    The top row's first 5 wallets weigh the 5 exchanges.
    Rows: 0 global | 1..A+1 by prev char | then by prev two chars | then 32 rows by match length | top."""
    c1 = H[n - 1] if n > 0 else A
    c2 = H[n - 2] if n > 1 else A
    rows = (0, 1 + c1, A + 2 + c2 * (A + 1) + c1, A + 2 + (A + 1) ** 2 + min(mlen, 31))
    top = W.shape[0] - 1
    vs = 0.0
    for m in range(6):
        vs += W[top, m]
    for a in range(A):
        p[a] = 0.0
    for m in range(4):
        r = rows[m]
        ws = 0.0
        for t in range(NT):
            ws += W[r, t]
        for a in range(A):
            v = 0.0
            for t in range(NT):
                v += W[r, t] * P[t, a]
            Q[m, a] = v / ws
            p[a] += W[top, m] / vs * Q[m, a]
    # amplitude exchange: traders add square roots of probabilities, the result is squared (interference)
    r = rows[1]
    ws = 0.0
    for t in range(NT):
        ws += W[r, t]
    z = 0.0
    for a in range(A):
        v = 0.0
        for t in range(NT):
            v += (W[r, t] / ws) * np.sqrt(P[t, a])
        Q[5, a] = v * v
        z += Q[5, a]
    for a in range(A):
        Q[5, a] = Q[5, a] / z * 0.999 + 0.001 / A
        p[a] += W[top, 5] / vs * Q[5, a]
    for g in range(1):  # geometric exchange: (wallet row, sharpening); more variants did not pay off
        r = rows[1] if g != 1 else rows[2]
        sharp = 1.4 if g < 2 else 2.2
        ws = 0.0
        for t in range(NT):
            ws += W[r, t]
        best = -1e30
        for a in range(A):
            v = 0.0
            for t in range(NT):
                v += (W[r, t] / ws) * np.log(P[t, a] + 1e-12)
            Q[4 + g, a] = sharp * v
            if Q[4 + g, a] > best:
                best = Q[4 + g, a]
        z = 0.0
        for a in range(A):
            Q[4 + g, a] = np.exp(Q[4 + g, a] - best)
            z += Q[4 + g, a]
        for a in range(A):
            Q[4 + g, a] = Q[4 + g, a] / z * 0.999 + 0.001 / A
            p[a] += W[top, 4 + g] / vs * Q[4 + g, a]
    return rows


NBK = 33


@njit(cache=True)
def bucket(q):
    """log-spaced confidence bucket 0..32"""
    if q <= 1e-6:
        return 0
    b = int(32 + 2.3 * np.log2(q))  # q=1 -> 32, q=2^-14 -> ~0
    return min(NBK - 1, max(0, b))


@njit(cache=True)
def metacog(p, A, c1, mh, mt, out):
    """Replace each probability by how often this situation (previous char, confidence bucket) was right,
    then average with the original. Returns the calibrated distribution in out."""
    z = 0.0
    for a in range(A):
        b = bucket(p[a])
        r = (mh[c1, b] + 0.5) / (mt[c1, b] + 1.0) if mt[c1, b] > 0 else p[a]
        out[a] = r
        z += r
    for a in range(A):
        out[a] = 0.5 * p[a] + 0.5 * out[a] / z


@njit(cache=True)
def metacog_learn(p, A, c1, x, mh, mt):
    for a in range(A):
        b = bucket(p[a])
        mt[c1, b] += 1.0
        if a == x:
            mh[c1, b] += 1.0
    if mt[c1, NBK - 1] > 60000:
        for b in range(NBK):
            mt[c1, b] *= 0.5
            mh[c1, b] *= 0.5


@njit(cache=True)
def market_learn(P, W, rows, x, p, Q):
    top = W.shape[0] - 1
    vs = 0.0
    for m in range(6):
        W[top, m] *= Q[m, x] / p[x]
        vs += W[top, m]
    for m in range(6):
        W[top, m] = 0.999 * W[top, m] / vs + 0.001 / 6
    for m in range(4):
        r = rows[m]
        s = 0.0
        for t in range(NT):
            W[r, t] *= (P[t, x] / Q[m, x]) ** 0.25
            s += W[r, t]
        for t in range(NT):
            W[r, t] = 0.98 * W[r, t] / s + 0.02 / NT


# ---------------------------------------------------------------------------------- state advance
@njit(cache=True)
def advance_running(H, n, x, rs, eot, space, hist, learn_matcher):
    """Update running state after char x was placed at H[n]."""
    if x == eot:
        rs[R_NREC] = 0
        rs[R_STORY] = n + 1
        rs[R_CUR] = 0
        rs[R_PLEN] = 0
    elif x == space:
        if rs[R_CUR] != 0:
            if rs[R_PLEN] >= 3:
                dup = False
                for r in range(rs[R_NREC]):
                    if rs[R_REC + r] == rs[R_CUR]:
                        dup = True
                if not dup:
                    if rs[R_NREC] < 6:
                        rs[R_REC + rs[R_NREC]] = rs[R_CUR]
                        rs[R_NREC] += 1
                    else:
                        for r in range(5):
                            rs[R_REC + r] = rs[R_REC + r + 1]
                        rs[R_REC + 5] = rs[R_CUR]
            rs[R_W3] = rs[R_W2]
            rs[R_W2] = rs[R_W1]
            rs[R_W1] = rs[R_CUR]
            rs[R_END] = rs[R_L2] * 256 + rs[R_L1]
        rs[R_CUR] = 0
        rs[R_PLEN] = 0
        rs[R_L1] = 0
        rs[R_L2] = 0
    else:
        rs[R_CUR] = (rs[R_CUR] * 131 + x + 1) & 0x7FFFFFFFFFFF
        rs[R_PLEN] += 1
        rs[R_L2] = rs[R_L1]
        rs[R_L1] = x + 1
    # matcher
    if rs[R_MPTR] >= 0 and H[rs[R_MPTR]] == x:
        rs[R_MPTR] += 1
        rs[R_MLEN] += 1
    else:
        rs[R_MPTR] = -1
        rs[R_MLEN] = 0
    if n + 1 >= 5:
        h = hctx(H, n + 1, 5, 43) & ((1 << HB) - 1)
        if rs[R_MPTR] < 0 and hist[h] >= 0 and hist[h] < n + 1:
            rs[R_MPTR] = hist[h]
            rs[R_MLEN] = 5
        if learn_matcher:
            hist[h] = n + 1


@njit(cache=True)
def wb_upd(T, tot, uq, s, x, w):
    if T[s, x] >= 255:  # byte counters: halve the whole row (gentle forgetting)
        u = 0
        t = 0.0
        for a in range(T.shape[1]):
            T[s, a] = T[s, a] // 2
            if T[s, a] > 0:
                u += 1
                t += T[s, a]
        uq[s] = u
        tot[s] = t
    if T[s, x] == 0:
        uq[s] += 1
    T[s, x] += 1
    tot[s] += 1


@njit(cache=True)
def claim(tags, T, tot, uq, s, t):
    """Tagged slot: returns True if the slot belongs (or now belongs) to context tag t."""
    if tags[s] == t:
        return True
    if tot[s] < 2.0:
        tags[s] = t
        for a in range(T.shape[1]):
            T[s, a] = 0
        tot[s] = 0.0
        uq[s] = 0.0
        return True
    return False


@njit(cache=True)
def run_feed(H, n0, n1, rs, A, eot, space, cT, ctot, cuq, cseen, wT, wtot, wuq, fT, ftot, flast, sT, stot,
             suq, gC, gE, gb, hist, mok, ctag, wtag, stag, mh, mt, ccr, jT, jtot, jcr, kT, ktot, kuq, ktag, lex, lexlen, lexcnt, cs, ccur, ctrust, letter, xT, xtot, xuq, xtag, dot, quote, W, uni, decay, ext, record=True):
    """Predict-then-learn over H[n0:n1]. Returns bits per char (prequential)."""
    P = np.zeros((NT, A))
    Q = np.zeros((8, A))
    p = np.zeros(A)
    slots = np.zeros(O + 1, np.int64)
    wsl = np.zeros(3, np.int64)
    fsl = np.zeros(NS * CO, np.int64)
    ssl = np.zeros(6, np.int64)
    gsl = np.zeros(NGF, np.int64)
    tg = np.zeros(O + 10, np.uint16)
    chainx = np.zeros((O + 1, A))
    js = np.zeros(NJ + 1, np.int64)
    ks = np.zeros(NCH, np.int64)
    tgk = np.zeros(NCH, np.uint16)
    xs = np.zeros(NSK, np.int64)
    tgx = np.zeros(NSK, np.uint16)
    pc = np.zeros(A)
    bits = np.zeros(n1 - n0)
    eta = 0.03
    for n in range(n0, n1):
        g = predict(H, n, rs, A, eot, space, cT, ctot, cuq, cseen, wT, wtot, wuq, fT, ftot, flast, sT, stot,
                    suq, gC, gE, gb, hist, mok, P, slots, wsl, fsl, ssl, gsl, decay, uni, ctag, wtag, stag, tg, ccr, chainx)
        if ext[n - n0, 0] >= 0:
            for a in range(A):
                P[6, a] = 0.97 * ext[n - n0, a] + 0.03 * P[0, a]
        else:  # no cortex: slot 6 holds the jury of witnesses
            jury_predict(rs, A, jT, jtot, jcr, js, P[6])
        chunk_predict(rs, A, kT, ktot, kuq, ktag, ks, tgk, P[0], P[7])
        prevc = H[n - 1] if n > 0 else eot
        at_word = cs[1] > 0 or not letter[prevc]
        cast_predict(lex, lexlen, lexcnt, cs[0], ccur, cs[1], at_word, ctrust, P[0], A, space, P[8])
        cs[2] = 1 if at_word else 0
        structure_predict(H, n, rs, A, xT, xtot, xuq, xtag, xs, tgx, P[0], P[9])
        rows = market_mix(P, W, H, n, A, p, Q, rs[R_MLEN] if rs[R_MPTR] >= 0 else 0)
        c1 = H[n - 1] if n > 0 else A
        metacog(p, A, c1, mh, mt, pc)
        x = H[n]
        bits[n - n0] = -np.log2(max(pc[x], 1e-9))
        metacog_learn(p, A, c1, x, mh, mt)
        market_learn(P, W, rows, x, p, Q)
        # crystal (nucleation: write only up to one order above the deepest crystallized context)
        top = 0
        for o in range(O + 1):
            if o == 0 or (cseen[slots[o]] >= 1 and ctag[slots[o]] == tg[o]):
                top = o
        for o in range(top + 1):
            s = slots[o]
            if ctag[s] == tg[o] and ctot[s] > 0:
                cn = ctot[s]
                wbc = cn / (cn + cuq[s])
                c = ccr[s] if ccr[s] >= 0 else wbc
                po = cT[s, x] / cn
                pp = chainx[o, x]
                nc = c * po / (c * po + (1 - c) * pp + 1e-12)
                ccr[s] = 0.8 * nc + 0.2 * wbc
        for o in range(O + 1):
            if ctag[slots[o]] != tg[o]:
                if cseen[slots[o]] > 0 and ctot[slots[o]] >= 2.0:
                    continue  # slot owned by another context
                cseen[slots[o]] = 0
            if o <= top + 1 or ctot[slots[o]] < 2.0:
                fresh = ctag[slots[o]] != tg[o]
                if claim(ctag, cT, ctot, cuq, slots[o], tg[o]):
                    if fresh:
                        ccr[slots[o]] = -1.0
                    cseen[slots[o]] += 1
                    if o <= top + 1:
                        wb_upd(cT, ctot, cuq, slots[o], x, 1.0)
            else:
                cseen[slots[o]] += 1
        for j in range(3):
            if claim(wtag, wT, wtot, wuq, wsl[j], tg[O + 1 + j if j < 2 else O + 9]):
                wb_upd(wT, wtot, wuq, wsl[j], x, 1.0)
        for tb in range(NS * CO):
            fT[fsl[tb], x] += 1
            ftot[fsl[tb]] += 1
        if rs[R_MPTR] >= 0:
            mok[min(rs[R_MLEN], 63), 0 if H[rs[R_MPTR]] == x else 1] += 1
        for r in range(rs[R_NREC]):
            if claim(stag, sT, stot, suq, ssl[r], tg[O + 3 + r]):
                wb_upd(sT, stot, suq, ssl[r], x, 1.0)
        # gravity forces
        for a in range(A if GRAVITY else 0):
            err = (1.0 if a == x else 0.0) - (P[5, a] - 0.03 * 0) 
            if abs(err) > 1e-4:
                gb[a] += eta * 0.1 * err
                for d in range(DIM):
                    gE[a, d] += eta * 0.2 * err * g[d] / NGF
        for d in range(DIM if GRAVITY else 0):
            force = gE[x, d]
            for a in range(A):
                force -= P[5, a] * gE[a, d]
            for f in range(NGF):
                v = gC[gsl[f], d] + eta * force
                gC[gsl[f], d] = min(3.0, max(-3.0, v))
        if ext[n - n0, 0] < 0:
            jury_learn(jT, jtot, jcr, js, x)
        for k in range(NCH):
            if claim(ktag, kT, ktot, kuq, ks[k], tgk[k]):
                wb_upd(kT, ktot, kuq, ks[k], x, 1.0)
        chunk_advance(rs, x, bits[n - n0])
        cast_learn(lex, lexlen, lexcnt, cs, ccur, x, letter, ctrust, eot, A, space)
        for k in range(NSK):
            if claim(xtag, xT, xtot, xuq, xs[k], tgx[k]):
                wb_upd(xT, xtot, xuq, xs[k], x, 1.0)
        structure_advance(rs, x, eot, dot, quote, letter)
        uni[x] += 1
        advance_running(H, n, x, rs, eot, space, hist, record)
    return bits


@njit(cache=True)
def step_dist(H, n, rs, A, eot, space, cT, ctot, cuq, cseen, wT, wtot, wuq, fT, ftot, flast, sT, stot, suq,
              gC, gE, gb, hist, mok, ctag, wtag, stag, mh, mt, ccr, jT, jtot, jcr, kT, ktot, kuq, ktag, lex, lexlen, lexcnt, cs, ccur, ctrust, letter, xT, xtot, xuq, xtag, dot, quote, W, uni, decay, ext_row, p):
    """Market distribution for the char at position n (no learning)."""
    P = np.zeros((NT, A))
    Q = np.zeros((8, A))
    slots = np.zeros(O + 1, np.int64)
    wsl = np.zeros(3, np.int64)
    fsl = np.zeros(NS * CO, np.int64)
    ssl = np.zeros(6, np.int64)
    gsl = np.zeros(NGF, np.int64)
    tg = np.zeros(O + 10, np.uint16)
    chainx = np.zeros((O + 1, A))
    flast_copy = flast  # contagion decay is lazy and idempotent; reading is safe
    predict(H, n, rs, A, eot, space, cT, ctot, cuq, cseen, wT, wtot, wuq, fT, ftot, flast_copy, sT, stot, suq,
            gC, gE, gb, hist, mok, P, slots, wsl, fsl, ssl, gsl, decay, uni, ctag, wtag, stag, tg, ccr, chainx)
    if ext_row[0] >= 0:
        for a in range(A):
            P[6, a] = 0.97 * ext_row[a] + 0.03 * P[0, a]
    else:
        js = np.zeros(NJ + 1, np.int64)
        jury_predict(rs, A, jT, jtot, jcr, js, P[6])
    ks = np.zeros(NCH, np.int64)
    tgk = np.zeros(NCH, np.uint16)
    chunk_predict(rs, A, kT, ktot, kuq, ktag, ks, tgk, P[0], P[7])
    prevc = H[n - 1] if n > 0 else eot
    at_word = cs[1] > 0 or not letter[prevc]
    cast_predict(lex, lexlen, lexcnt, cs[0], ccur, cs[1], at_word, ctrust, P[0], A, space, P[8])
    xs = np.zeros(NSK, np.int64)
    tgx = np.zeros(NSK, np.uint16)
    structure_predict(H, n, rs, A, xT, xtot, xuq, xtag, xs, tgx, P[0], P[9])
    market_mix(P, W, H, n, A, p, Q, rs[R_MLEN] if rs[R_MPTR] >= 0 else 0)
    pc = np.zeros(A)
    metacog(p, A, H[n - 1] if n > 0 else A, mh, mt, pc)
    for a in range(A):
        p[a] = pc[a]


@njit(cache=True)
def wm_learn(H, n, x, rs, fT, ftot, flast, decay):
    """Working memory while writing: the contagion caches learn the char just written."""
    for sp in range(NS):
        for k in range(CO):
            tb = sp * CO + k
            s = tb * (1 << CB) + (hctx(H, n, k + 2, 97 + sp) & ((1 << CB) - 1))
            f = decay[sp] ** (n - flast[s])
            flast[s] = n
            ftot[s] *= f
            for a in range(fT.shape[1]):
                fT[s, a] *= f
            fT[s, x] += 1
            ftot[s] += 1


@njit(cache=True)
def run_sleep(H, n0, n1, A, eot, space, gC, gE, gb, eta, seed):
    """Sleep: replay H[n0:n1] through the gravity learner only (the one mechanism that learns by small
    steps and so benefits from a second pass), in random order of short episodes."""
    np.random.seed(seed)
    g = np.zeros(DIM)
    gsl = np.zeros(NGF, np.int64)
    p = np.zeros(A)
    L = 256
    nep = (n1 - n0) // L
    for e in range(nep):
        s0 = n0 + np.random.randint(0, max(1, n1 - n0 - L))
        w1 = np.int64(0)
        w2 = np.int64(0)
        cur = np.int64(0)
        for n in range(s0, s0 + L):
            x = H[n]
            if n - s0 >= 24:  # let the word state warm up before learning
                for o in range(1, 6):
                    gsl[o - 1] = (o - 1) * (1 << GB) + (hctx(H, n, o, 101) & ((1 << GB) - 1))
                gsl[5] = 5 * (1 << GB) + (mix64(w1, cur + 5) & ((1 << GB) - 1))
                gsl[6] = 6 * (1 << GB) + (mix64(0, cur + 7) & ((1 << GB) - 1))
                gsl[7] = 7 * (1 << GB) + (mix64(w2 * 31 + w1, cur + 9) & ((1 << GB) - 1))
                for d in range(DIM):
                    v = 0.0
                    for f in range(NGF):
                        v += gC[gsl[f], d]
                    g[d] = v
                best = -1e30
                for a in range(A):
                    v = gb[a]
                    for d in range(DIM):
                        v += g[d] * gE[a, d]
                    p[a] = v
                    if v > best:
                        best = v
                z = 0.0
                for a in range(A):
                    p[a] = np.exp(p[a] - best)
                    z += p[a]
                for a in range(A):
                    p[a] /= z
                for a in range(A):
                    err = (1.0 if a == x else 0.0) - p[a]
                    if abs(err) > 1e-4:
                        gb[a] += eta * 0.1 * err
                        for d in range(DIM):
                            gE[a, d] += eta * 0.2 * err * g[d] / NGF
                for d in range(DIM):
                    force = gE[x, d]
                    for a in range(A):
                        force -= p[a] * gE[a, d]
                    for f in range(NGF):
                        v = gC[gsl[f], d] + eta * force
                        gC[gsl[f], d] = min(3.0, max(-3.0, v))
            if x == eot:
                w1, w2, cur = 0, 0, 0
            elif x == space:
                if cur != 0:
                    w2 = w1
                    w1 = cur
                cur = 0
            else:
                cur = (cur * 131 + x + 1) & 0x7FFFFFFFFFFF


@njit(cache=True)
def run_unlearn(H, k0, k1, cT, ctot, cuq, ctag):
    """Reverse learning (Crick & Mitchison): for every char of a dream written at H[k0:k1], weaken that
    char in the context memory of orders 2..O, never below one sighting."""
    for n in range(k0, k1):
        y = H[n]
        for o in range(2, O + 1):
            h = hctx(H, n, o, 1)
            s = ORD_OFF[o] + (h & ((1 << ORD_BITS[o]) - 1))
            if ctag[s] == tagof(h) and cT[s, y] > 1:
                cT[s, y] -= 1
                ctot[s] -= 1


# ------------------------------------------------------------------------------------------- class
class Organism:
    def __init__(self, alphabet="", capacity=1 << 26, cortex=False, sleep_every=1 << 16):
        self.use_cortex = cortex
        self.sleep_every = sleep_every
        self.chars = ["\x00unk"]  # id 0 reserved placeholder, replaced below
        self.chars = list(dict.fromkeys(["\x01", " "] + list(alphabet)))[: ACAP - 1]
        self.A = ACAP
        A = ACAP
        nslots = int(ORD_OFF[-1])
        self.cT = np.zeros((nslots, A), np.uint8)
        self.ctag = np.zeros(nslots, np.uint16)
        self.ccr = np.full(nslots, -1.0, np.float32)
        self.ctot = np.zeros(nslots, np.float32)
        self.cuq = np.zeros(nslots, np.float32)
        self.cseen = np.zeros(nslots, np.float32)
        self.wT = np.zeros((3 << WB, A), np.uint8)
        self.wtag = np.zeros(3 << WB, np.uint16)
        self.wtot = np.zeros(3 << WB, np.float32)
        self.wuq = np.zeros(3 << WB, np.float32)
        nf = NS * CO * (1 << CB)
        self.fT = np.zeros((nf, A), np.float32)
        self.ftot = np.zeros(nf, np.float32)
        self.flast = np.zeros(nf, np.int64)
        self.sT = np.zeros((1 << SB, A), np.uint8)
        self.stag = np.zeros(1 << SB, np.uint16)
        self.stot = np.zeros(1 << SB, np.float32)
        self.suq = np.zeros(1 << SB, np.float32)
        self.gC = np.zeros((NGF << GB, DIM), np.float32)
        self.gE = np.random.RandomState(9).randn(A, DIM) * 0.05
        self.gb = np.zeros(A)
        self.hist = np.full(1 << HB, -1, np.int64)
        self.mok = np.ones((64, 2))
        self.jT = np.zeros(((NJ + 1) << JB, A), np.uint8)
        self.jtot = np.zeros((NJ + 1) << JB, np.float32)
        self.jcr = np.full((NJ + 1) << JB, 0.5, np.float32)
        self.xT = np.zeros((NSK << SB2, A), np.uint8)
        self.xtot = np.zeros(NSK << SB2, np.float32)
        self.xuq = np.zeros(NSK << SB2, np.float32)
        self.xtag = np.zeros(NSK << SB2, np.uint16)
        self.lex = np.zeros((MAXW, MAXL), np.int16)
        self.lexlen = np.zeros(MAXW, np.int64)
        self.lexcnt = np.zeros(MAXW, np.float64)
        self.cs = np.zeros(3, np.int64)
        self.ccur = np.zeros(MAXL, np.int16)
        self.ctrust = np.ones((MAXL, 2))
        self.kT = np.zeros((NCH << KB, A), np.uint8)
        self.ktot = np.zeros(NCH << KB, np.float32)
        self.kuq = np.zeros(NCH << KB, np.float32)
        self.ktag = np.zeros(NCH << KB, np.uint16)
        self.mh = np.zeros((A + 1, 33))
        self.mt = np.zeros((A + 1, 33))
        self.W = np.ones((1 + (A + 1) + (A + 1) ** 2 + 32 + 1, NT)) / NT
        self.uni = np.ones(A)
        self.decay = np.array([0.998, 0.9998, 0.99998])
        self.H = np.zeros(capacity, np.uint8)
        self.n = 0
        self.rs = np.zeros(NR, np.int64)
        self.rs[R_MPTR] = -1
        self.seen_chars = 0
        if cortex:
            self._make_cortex()

    def _make_cortex(self, hidden=384):
        import torch
        torch.manual_seed(0)
        self.cortex = torch.nn.ModuleDict({"emb": torch.nn.Embedding(ACAP, 64),
                                           "rnn": torch.nn.LSTM(64, hidden, batch_first=True),
                                           "head": torch.nn.Linear(hidden, ACAP)})
        self.copt = torch.optim.Adam(self.cortex.parameters(), lr=2e-3)
        self.cstate = None

    def _cortex_probs(self, inp, state):
        import torch
        out, state = self.cortex["rnn"](self.cortex["emb"](inp), state)
        logits = self.cortex["head"](out)[0]
        return logits, state

    # alphabet
    def _ci(self, c):
        return self.chars.index(c) if c in self.chars else ACAP - 1

    def letter_mask(self):
        m = np.zeros(ACAP, np.bool_)
        for i, c in enumerate(self.chars):
            m[i] = c.isalpha() or c == "'"
        return m

    @property
    def eot(self):
        return self.chars.index("\x01")

    @property
    def space(self):
        return self.chars.index(" ")

    def encode(self, text):
        ids = []
        for c in text.replace("<|endoftext|>", "\x01"):
            if c not in self._index():
                if len(self.chars) < ACAP - 1:
                    self.chars.append(c)
                    self._idx = None
            ids.append(self._index().get(c, ACAP - 1))
        return np.array(ids, np.uint8)

    def _index(self):
        if getattr(self, "_idx", None) is None:
            self._idx = {c: i for i, c in enumerate(self.chars)}
        return self._idx

    def decode(self, ids):
        return "".join(self.chars[i] if i < len(self.chars) else "?" for i in ids).replace("\x01", "\n\n")

    def _state(self):
        return (self.cT, self.ctot, self.cuq, self.cseen, self.wT, self.wtot, self.wuq, self.fT, self.ftot,
                self.flast, self.sT, self.stot, self.suq, self.gC, self.gE, self.gb, self.hist, self.mok,
                self.ctag, self.wtag, self.stag, self.mh, self.mt, self.ccr, self.jT, self.jtot, self.jcr, self.kT, self.ktot, self.kuq, self.ktag,
                self.lex, self.lexlen, self.lexcnt, self.cs, self.ccur, self.ctrust, self.letter_mask(),
                self.xT, self.xtot, self.xuq, self.xtag, self._ci('.'), self._ci('"'))

    # learning
    def feed(self, text, chunk=None, learn_cortex=True):
        chunk = chunk or (128 if self.use_cortex else 1 << 16)
        """Learn from text. Returns bits per char it needed (how surprised it was). The cortex predicts each
        chunk before it is trained on it, so every number here is an honest prediction."""
        import torch
        ids = self.encode(text) if isinstance(text, str) else text
        if self.n + len(ids) + 100_000 > len(self.H):
            self.H = np.concatenate([self.H, np.zeros(max(len(ids) * 2, len(self.H)), np.uint8)])
        bits = []
        for s in range(0, len(ids), chunk):
            part = ids[s:s + chunk]
            n0 = self.n
            self.H[n0:n0 + len(part)] = part
            if not self.use_cortex:
                ext = np.full((len(part), self.A), -1.0)
                bits.append(run_feed(self.H, n0, n0 + len(part), self.rs, self.A, self.eot, self.space,
                                     *self._state(), self.W, self.uni, self.decay, ext))
                self.n += len(part)
                self._since_sleep = getattr(self, "_since_sleep", 0) + len(part)
                if self.sleep_every and self._since_sleep >= self.sleep_every:
                    run_sleep(self.H, max(0, self.n - self.sleep_every), self.n, self.A, self.eot, self.space,
                              self.gC, self.gE, self.gb, 0.03, self.n)
                    self._dream_and_unlearn()
                    self._since_sleep = 0
                continue
            prev = self.H[n0 - 1] if n0 > 0 else self.eot
            inp = torch.as_tensor(np.concatenate([[prev], part[:-1]]).astype(np.int64))[None]
            tgt = torch.as_tensor(part.astype(np.int64))
            logits, state = self._cortex_probs(inp, self.cstate)
            ext = torch.softmax(logits.detach(), -1).double().numpy()
            bits.append(run_feed(self.H, n0, n0 + len(part), self.rs, self.A, self.eot, self.space,
                                 *self._state(), self.W, self.uni, self.decay, ext))
            if learn_cortex:
                loss = torch.nn.functional.cross_entropy(logits, tgt)
                self.copt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.cortex.parameters(), 1.0)
                self.copt.step()
            self.cstate = tuple(h.detach() for h in state)
            self.n += len(part)
        self.seen_chars += len(ids)
        return np.concatenate(bits) if bits else np.zeros(0)

    def _dream_and_unlearn(self, length=3000):
        """Dream from the current model (temperature 1) and unlearn the dream from context memory."""
        dream = self.write("", length, temperature=1.0, seed=self.n, one_story=False, working_memory=False)
        ids = self.encode(dream)
        pre = self.H[max(0, self.n - 16):self.n].copy()
        k = self.n + len(pre)
        self.H[self.n:k] = pre
        self.H[k:k + len(ids)] = ids
        run_unlearn(self.H, k, k + len(ids), self.cT, self.ctot, self.cuq, self.ctag)
        self.H[self.n:k + len(ids)] = 0

    def teach(self, text, repeats=3):
        """Learn a fact the way people do: say it to yourself a few times. The first reading is scored
        (how surprising it was); the rehearsals push it into long-term context memory, which only keeps
        long contexts seen at least 3 times."""
        start = self.n
        rs0 = self.rs.copy()
        first = self.feed(text)
        ids = self.H[start:self.n].copy()
        pre = self.H[max(0, start - 32):start].copy()
        for _ in range(repeats - 1):  # inner rehearsal: same lead-in as the real reading, no trace in the timeline
            rs = rs0.copy()
            k = self.n + len(pre)
            self.H[self.n:k] = pre
            self.H[k:k + len(ids)] = ids
            ext = np.full((len(ids), self.A), -1.0)
            run_feed(self.H, k, k + len(ids), rs, self.A, self.eot, self.space, *self._state(),
                     self.W, self.uni, self.decay, ext, False)
            self.H[self.n:k + len(ids)] = 0
        return first

    def surprise(self, text):
        """bits per char on text WITHOUT keeping anything learned from it (held-out evaluation).
        Fast memories still adapt within the text, as they would in use; everything is rolled back after."""
        snap = self.save_bytes()
        b = self.feed(text, learn_cortex=False)
        self.load_bytes(snap)
        return float(b.mean())

    def write(self, prompt="", length=400, temperature=0.6, seed=0, one_story=True, working_memory=True):
        ids = self.encode(prompt)
        n0 = self.n
        need = n0 + len(ids) + length + 10
        if need > len(self.H):
            self.H = np.concatenate([self.H, np.zeros(need, np.uint8)])
        import torch
        rs = self.rs.copy()
        flast = self.flast.copy()
        fT, ftot = self.fT, self.ftot
        state = getattr(self, 'cstate', None)
        rng = np.random.RandomState(seed)
        prev = self.H[n0 - 1] if n0 > 0 else self.eot
        with torch.no_grad():
            # read the prompt into working memory only
            for k, x in enumerate(ids):
                self.H[n0 + k] = x
                advance_running(self.H, n0 + k, x, rs, self.eot, self.space, self.hist, False)
            seq = np.concatenate([[prev], ids]).astype(np.int64)
            ext = np.full(self.A, -1.0)
            if self.use_cortex:
                logits, state = self._cortex_probs(torch.as_tensor(seq)[None], state)
                ext = torch.softmax(logits[-1], -1).double().numpy()
            n = n0 + len(ids)
            p = np.zeros(self.A)
            st = list(self._state())
            fT, ftot = self.fT.copy(), self.ftot.copy()
            st[7], st[8], st[9] = fT, ftot, flast
            # the story's cast list follows the text being written (on copies)
            lex, lexlen, lexcnt = self.lex.copy(), self.lexlen.copy(), self.lexcnt.copy()
            cs, ccur, ctrust = self.cs.copy(), self.ccur.copy(), self.ctrust.copy()
            letter = self.letter_mask()
            i0 = 31  # position of lex in the state tuple
            st[i0:i0 + 6] = [lex, lexlen, lexcnt, cs, ccur, ctrust]
            for k, x in enumerate(ids):
                cast_learn(lex, lexlen, lexcnt, cs, ccur, x, letter, ctrust, self.eot, self.A, self.space)
                structure_advance(rs, x, self.eot, self._ci('.'), self._ci('"'), letter)
            for _ in range(length):
                step_dist(self.H, n, rs, self.A, self.eot, self.space, *st, self.W, self.uni, self.decay, ext, p)
                q = p[:-1] ** (1.0 / temperature)
                x = int(rng.choice(len(q), p=q / q.sum()))
                self.H[n] = x
                chunk_advance(rs, x, -np.log2(max(p[x], 1e-9)))
                cast_learn(lex, lexlen, lexcnt, cs, ccur, x, letter, ctrust, self.eot, self.A, self.space)
                structure_advance(rs, x, self.eot, self._ci('.'), self._ci('"'), letter)
                if working_memory:
                    wm_learn(self.H, n, x, rs, fT, ftot, flast, self.decay)
                advance_running(self.H, n, x, rs, self.eot, self.space, self.hist, False)
                if self.use_cortex:
                    logits, state = self._cortex_probs(torch.as_tensor([[x]]), state)
                    ext = torch.softmax(logits[-1], -1).double().numpy()
                n += 1
                if one_story and x == self.eot:
                    break
        out = self.decode(self.H[n0 + len(ids):n])
        self.H[n0:n] = 0
        return out

    # persistence
    FIELDS = ["cT", "ctot", "cuq", "cseen", "wT", "wtot", "wuq", "fT", "ftot", "flast", "sT", "stot", "suq",
              "gC", "gE", "gb", "hist", "mok", "ctag", "wtag", "stag", "mh", "mt", "ccr", "jT", "jtot", "jcr", "kT", "ktot", "kuq", "ktag", "lex", "lexlen", "lexcnt", "cs", "ccur", "ctrust", "xT", "xtot", "xuq", "xtag", "W", "uni", "decay", "rs"]

    def save(self, path):
        import torch
        if self.use_cortex:
            torch.save({"cortex": self.cortex.state_dict(), "opt": self.copt.state_dict(), "cstate": self.cstate},
                       str(path) + ".cortex.pt")
        np.savez_compressed(path, H=self.H[:self.n], n=self.n, chars=np.array(self.chars, dtype=object),
                            seen=self.seen_chars, **{f: getattr(self, f) for f in self.FIELDS})

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=True)
        o = cls.__new__(cls)
        for f in cls.FIELDS:
            setattr(o, f, d[f].copy())
        o.chars = list(d["chars"])
        o.A = ACAP
        o.n = int(d["n"])
        o.sleep_every = 1 << 16
        o.seen_chars = int(d["seen"])
        o.H = np.zeros(max(o.n * 2, 1 << 24), np.uint8)
        o.H[:o.n] = d["H"]
        import torch
        o.use_cortex = Path(str(path) + ".cortex.pt").exists()
        if not o.use_cortex:
            return o
        o._make_cortex()
        c = torch.load(str(path) + ".cortex.pt", weights_only=False)
        o.cortex.load_state_dict(c["cortex"])
        o.copt.load_state_dict(c["opt"])
        o.cstate = c["cstate"]
        return o

    def save_bytes(self):
        import copy
        snap = {f: getattr(self, f).copy() for f in self.FIELDS} | {
            "n": self.n, "chars": list(self.chars), "seen": self.seen_chars}
        if self.use_cortex:
            snap |= {"cortex": copy.deepcopy(self.cortex.state_dict()), "opt": copy.deepcopy(self.copt.state_dict()),
                     "cstate": self.cstate}
        return snap

    def load_bytes(self, snap):
        for f in self.FIELDS:
            setattr(self, f, snap[f])
        self.n = snap["n"]
        self.chars = snap["chars"]
        if self.use_cortex:
            self.cortex.load_state_dict(snap["cortex"])
            self.copt.load_state_dict(snap["opt"])
            self.cstate = snap["cstate"]
        self.seen_chars = snap["seen"]
        self._idx = None


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from bench import RAW, metrics
    text = RAW.read_text(encoding="utf-8", errors="ignore").replace('<|endoftext|>', '\x01')[:2_000_000]
    import importlib; Organism = importlib.import_module("organism_nograd" if "--no-gradients" in sys.argv else "organism").Organism
    org = Organism(cortex="--cortex" in sys.argv)
    t = time.time()
    bits = org.feed(text)
    m = metrics(bits)
    print(f"organism on the bench: total {m['bpc_total']:.3f}  1M-2M {m['bpc_1000k-2000k']:.3f}  "
          f"reach1.8 {m['reach_1.8']}  reach1.6 {m['reach_1.6']}  {time.time() - t:.0f}s")
    print(org.write("Once upon a time", 300, 0.6))
