"""Common test bench: prequential (predict, then learn) next-character prediction on TinyStories.

Every learner is a function f(X: uint8[N], A: alphabet size) -> float64[N] of -log2 p(X[i] | X[:i]),
where p was computed BEFORE the learner saw X[i]. So the curve measures data efficiency and
real-time learning at once. Metrics:
  bpc_win     bits per char in windows of the stream
  reach_2.5   chars read until the 20k-char moving average first drops to 2.5 bpc (same for 2.0, 1.8)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "text" / "ts_valid.txt"
OUT = ROOT / "data" / "lang"
N_DEFAULT = 2_000_000
WINDOWS = [(0, 50_000), (50_000, 200_000), (200_000, 500_000), (500_000, 1_000_000), (1_000_000, 2_000_000)]


def load(n=N_DEFAULT, offset=0):
    text = RAW.read_text(encoding="utf-8", errors="ignore").replace("<|endoftext|>", "\x01")
    chars = sorted(set(text), key=lambda c: -text.count(c))[:95]
    stoi = {c: i for i, c in enumerate(chars)}
    other = len(chars)
    X = np.frombuffer(bytes(stoi.get(c, other) for c in text[offset:offset + n]), dtype=np.uint8).copy()
    return X, len(chars) + 1, chars


def metrics(bits):
    out = {}
    for a, b in WINDOWS:
        if b <= len(bits):
            out[f"bpc_{a // 1000}k-{b // 1000}k"] = float(bits[a:b].mean())
    c = np.concatenate([[0.0], np.cumsum(bits)])
    mov = (c[20_000:] - c[:-20_000]) / 20_000
    for thr in (2.5, 2.0, 1.8, 1.6):
        hit = np.flatnonzero(mov <= thr)
        out[f"reach_{thr}"] = int(hit[0] + 20_000) if len(hit) else None
    out["bpc_total"] = float(bits.mean())
    return out


def run(name, fn, n=N_DEFAULT, note=""):
    X, A, _ = load(n)
    t = time.time()
    bits = np.asarray(fn(X, A), dtype=np.float64)
    secs = time.time() - t
    assert len(bits) == len(X) and np.isfinite(bits).all(), name
    m = metrics(bits)
    m.update(name=name, seconds=round(secs, 1), n=len(X), note=note)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(m, indent=1))
    np.save(OUT / f"{name}_bits.npy", bits.astype(np.float32))
    print(f"{name:28s} total {m['bpc_total']:.3f}  last-window {list(m.values())[len(WINDOWS) - 1]:.3f}  "
          f"reach2.0 {m['reach_2.0']}  reach1.8 {m['reach_1.8']}  {secs:.0f}s", flush=True)
    return m


def table():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    rows.sort(key=lambda r: r["bpc_total"])
    for r in rows:
        print(f"{r['name']:28s} total {r['bpc_total']:.3f}  1M-2M {r.get('bpc_1000k-2000k', float('nan')):.3f}  "
              f"reach2.0 {r['reach_2.0']}  reach1.8 {r['reach_1.8']}  {r['seconds']}s  {r.get('note', '')}")


if __name__ == "__main__":
    table()
