"""Talk to the organism and teach it.

    python lang/chat.py [--load data/lang/organism_tinystories.npz]

Type text and press Enter: it learns your text immediately, then continues it.
Commands:
  /teach <text>     memorize a fact (read once, rehearsed twice), no reply
  /feed <file>      learn a whole text file (any language; new characters are added on the fly)
  /write [prompt]   write a story (optionally starting from a prompt)
  /temp <t>         creativity, 0.3 (careful) .. 1.0 (wild); default 0.6
  /len <n>          how many characters to write; default 400
  /stats            how much it has learned and which of its mechanisms it trusts most
  /save [path]      save memory; /load [path] restore it
  /quit
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from organism import NT, Organism  # noqa: E402

DEFAULT = Path(__file__).resolve().parents[1] / "data" / "lang" / "organism_tinystories.npz"
TRADERS = ["context memory", "words", "contagion (recent patterns)", "deja vu (repeats)", "story memory",
           "gravity (generalization)", "cortex (neural, optional)"]


def shares(org):
    W = org.W[1:org.A + 2]  # the previous-char exchange
    w = (W / W.sum(1, keepdims=True)).mean(0)
    out = {TRADERS[t]: float(w[t]) for t in range(NT)}
    if not org.use_cortex:  # the empty cortex slot just echoes the context memory
        out[TRADERS[0]] += out.pop(TRADERS[6])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=str(DEFAULT) if DEFAULT.exists() else None)
    args = ap.parse_args()
    org = Organism.load(args.load) if args.load else Organism()
    temp, length = 0.6, 400
    print(f"organism ready: {org.seen_chars:,} characters learned. /help for commands.")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        if cmd in ("/quit", "/exit"):
            break
        elif cmd == "/help":
            print(__doc__)
        elif cmd == "/teach":
            b = org.teach(arg + "\n")
            print(f"memorized {len(arg)} chars (surprise on first reading {b.mean():.2f} bits/char)")
        elif cmd == "/feed":
            text = Path(arg).read_text(encoding="utf-8", errors="ignore")
            t = time.time()
            b = org.feed(text)
            k = max(1, len(b) // 5)
            trend = " -> ".join(f"{b[i:i + k].mean():.2f}" for i in range(0, len(b), k))
            print(f"learned {len(text):,} chars in {time.time() - t:.1f}s; surprise while reading: {trend} bits/char")
        elif cmd == "/write":
            print("organism> " + arg + org.write(arg, length, temp, seed=int(time.time())))
        elif cmd == "/temp":
            temp = float(arg)
        elif cmd == "/len":
            length = int(arg)
        elif cmd == "/stats":
            print(f"characters learned: {org.seen_chars:,}; alphabet: {len(org.chars)} symbols")
            for k, v in sorted(shares(org).items(), key=lambda kv: -kv[1]):
                print(f"  {v:6.1%}  {k}")
        elif cmd == "/save":
            org.save(arg or args.load or DEFAULT)
            print("saved")
        elif cmd == "/load":
            org = Organism.load(arg or args.load or DEFAULT)
            print(f"loaded: {org.seen_chars:,} characters learned")
        else:
            b = org.feed(line + " ")
            print(f"(learned your message, surprise {b.mean():.2f} bits/char)")
            print("organism> " + org.write("", length, temp, seed=int(time.time())))


if __name__ == "__main__":
    main()
