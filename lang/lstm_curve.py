"""Same staged curve for an online LSTM (single pass, Adam), for comparison."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from bench import RAW, ROOT  # noqa: E402

STAGES = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 22_000_000]


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    text = RAW.read_text(encoding="utf-8", errors="ignore").replace("<|endoftext|>", "\x01")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    held = text[-200_000:]
    held = held[held.index("\x01") + 1:][:50_000]
    train = text[:-200_000]
    A = len(chars)
    emb, rnn, head = torch.nn.Embedding(A, 64), torch.nn.LSTM(64, 256, batch_first=True), torch.nn.Linear(256, A)
    params = list(emb.parameters()) + list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    hx = torch.tensor([stoi[c] for c in held])
    log, fed, state = [], 0, None
    for stage in STAGES:
        stage = min(stage, len(train))
        xs = torch.tensor([stoi[c] for c in train[fed:stage]])
        for s in range(0, len(xs) - 1, 128):
            inp, tgt = xs[s:s + 128][None], xs[s + 1:s + 129][None]
            inp = inp[:, :tgt.shape[1]]
            out, state = rnn(emb(inp), state)
            loss = torch.nn.functional.cross_entropy(head(out)[0], tgt[0])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            state = tuple(h.detach() for h in state)
        fed = stage
        with torch.no_grad():
            out, _ = rnn(emb(hx[:-1][None]))
            bpc = torch.nn.functional.cross_entropy(head(out)[0], hx[1:]).item() / np.log(2)
        log.append({"chars_fed": fed, "heldout_bpc": round(bpc, 4)})
        print(json.dumps(log[-1]), flush=True)
        (ROOT / "data" / "lang" / "lstm_curve.json").write_text(json.dumps(log, indent=1))
        if fed >= len(train):
            break


if __name__ == "__main__":
    main()
