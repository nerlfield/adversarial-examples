"""Small char-level transformer on the same TinyStories split, for a per-character comparison with the organism.
Trains on everything except the last 200k chars; every 1000 steps saves held-out per-char bits (same 50k chars
the organism is evaluated on)."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from bench import RAW, ROOT  # noqa: E402

OUT = ROOT / "data" / "lang"
torch.manual_seed(0)
torch.set_num_threads(4)
text = RAW.read_text(encoding="utf-8", errors="ignore").replace("<|endoftext|>", "\x01")
held = text[-200_000:]
held = held[held.index("\x01") + 1:][:50_000]
train = text[:-200_000]
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
V, T, D, L, H = len(chars), 256, 256, 4, 4
tr = torch.tensor([stoi[c] for c in train], dtype=torch.long)
hx = torch.tensor([stoi[c] for c in held], dtype=torch.long)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.att = nn.MultiheadAttention(D, H, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.att(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.ln2(x))


class TF(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, D), nn.Embedding(T, D)
        self.blocks = nn.ModuleList([Block() for _ in range(L)])
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, V)

    def forward(self, idx):
        n = idx.shape[1]
        mask = torch.triu(torch.full((n, n), float("-inf")), 1)
        x = self.emb(idx) + self.pos(torch.arange(n))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


model = TF()
resume = "--resume" in sys.argv
if resume and (OUT / "tf.pt").exists():
    model.load_state_dict(torch.load(OUT / "tf.pt"))
print("params", sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
B, budget = 32, float(sys.argv[1]) if len(sys.argv) > 1 else 3000
prev_log = json.loads((OUT / "tf_curve.json").read_text()) if resume and (OUT / "tf_curve.json").exists() else []
step0 = prev_log[-1]["step"] if prev_log else 0
steps_total = 100_000


def heldout_bits():
    model.eval()
    bits = np.zeros(len(hx))
    with torch.no_grad():  # sliding windows; each char predicted with up to T-1 chars of context
        stride = T // 2
        for s in range(0, len(hx) - 1, stride):
            a = max(0, s + stride - T)
            seq = hx[a:s + stride + 1]
            if len(seq) < 2:
                continue
            lp = torch.log_softmax(model(seq[:-1][None])[0], -1)
            tgt = seq[1:]
            lb = -lp[torch.arange(len(tgt)), tgt].numpy() / math.log(2)
            first = s - a
            bits[s + 1:s + 1 + len(tgt) - first] = lb[first:]
    model.train()
    bits[0] = bits[1]
    return bits


t0, step, log = time.time(), step0, prev_log
while time.time() - t0 < budget:
    ix = torch.randint(0, len(tr) - T - 1, (B,))
    x = torch.stack([tr[i:i + T] for i in ix])
    y = torch.stack([tr[i + 1:i + T + 1] for i in ix])
    lr = 1e-3 * min(1.0, (step + 1) / 500) * (0.5 if step > 4000 else 1.0)
    for g in opt.param_groups:
        g["lr"] = lr
    loss = nn.functional.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    step += 1
    if step % 1000 == 0:
        b = heldout_bits()
        log.append({"step": step, "chars_seen": step * B * T, "seconds": round(time.time() - t0), "heldout_bpc": round(float(b.mean()), 4)})
        print(json.dumps(log[-1]), flush=True)
        np.save(OUT / "tf_heldout_bits.npy", b.astype(np.float32))
        (OUT / "tf_curve.json").write_text(json.dumps(log, indent=1))
        torch.save(model.state_dict(), OUT / "tf.pt")
