"""Baselines: Witten-Bell interpolated n-grams (classic compression-style learner) and online LSTM."""
import sys

import numpy as np
from numba import njit

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench import run  # noqa: E402
from core import S, ctx_slot, safe_bits, wb_blend  # noqa: E402


@njit(cache=True)
def wb_run(X, A, maxo):
    N = len(X)
    T = np.zeros((maxo + 1, S, A), np.float32)
    tot = np.zeros((maxo + 1, S), np.float32)
    uniq = np.zeros((maxo + 1, S), np.float32)
    slots = np.zeros(maxo + 1, np.int64)
    p = np.zeros(A)
    bits = np.zeros(N)
    for i in range(N):
        for o in range(maxo + 1):
            slots[o] = ctx_slot(X, i, o, 1)
        wb_blend(T, tot, uniq, slots, maxo, A, p)
        x = X[i]
        bits[i] = safe_bits(p[x])
        for o in range(maxo + 1):
            s = slots[o]
            if T[o, s, x] == 0:
                uniq[o, s] += 1
            T[o, s, x] += 1
            tot[o, s] += 1
    return bits


def lstm(X, A, hidden=256, bptt=128, lr=3e-3):
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(2)
    emb = torch.nn.Embedding(A, 64)
    rnn = torch.nn.LSTM(64, hidden, batch_first=True)
    head = torch.nn.Linear(hidden, A)
    params = list(emb.parameters()) + list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    xs = torch.as_tensor(X.astype(np.int64))
    bits = np.zeros(len(X))
    bits[0] = np.log2(A)
    state = None
    for s in range(0, len(X) - 1, bptt):
        inp = xs[s:s + bptt][None]
        tgt = xs[s + 1:s + 1 + bptt][None]
        inp = inp[:, :tgt.shape[1]]
        out, state = rnn(emb(inp), state)
        logits = head(out)
        loss = torch.nn.functional.cross_entropy(logits[0], tgt[0], reduction="none")
        bits[s + 1:s + 1 + tgt.shape[1]] = loss.detach().numpy() / np.log(2)  # predicted before this update
        opt.zero_grad()
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        state = tuple(h.detach() for h in state)
    return bits


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "wb":
        for o in (3, 5, 7):
            run(f"base_wb_o{o}", lambda X, A, o=o: wb_run(X, A, o), note=f"Witten-Bell interpolated orders 0..{o}")
    elif which == "lstm":
        run("base_lstm256", lstm, note="online LSTM 256, Adam, BPTT 128, single pass")
