"""Feed the organism TinyStories in stages and record how it gets smarter: held-out bits per char
(stories it never learned from) and a sample story after each stage."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bench import RAW, ROOT  # noqa: E402
import importlib  # noqa: E402

OUT = ROOT / "data" / "lang"
STAGES = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 22_000_000]


def main():
    cortex = "--no-cortex" not in sys.argv
    nograd = "--no-gradients" in sys.argv
    Organism = importlib.import_module("organism_nograd" if nograd else "organism").Organism
    tag = ("" if cortex else "_nocortex") + ("_nograd" if nograd else "")
    text = RAW.read_text(encoding="utf-8", errors="ignore").replace("<|endoftext|>", "\x01")
    held = text[-200_000:]
    held = held[held.index("\x01") + 1:]
    train = text[:-200_000]
    org = Organism(alphabet=sorted(set(text), key=lambda c: -text.count(c))[:120], cortex=cortex)
    log, fed = [], 0
    for stage in STAGES:
        stage = min(stage, len(train))
        t = time.time()
        org.feed(train[fed:stage])
        secs = time.time() - t
        fed = stage
        bpc = org.surprise(held[:50_000])
        sample = org.write("Once upon a time", 500, 0.6, seed=1)
        log.append({"chars_fed": fed, "heldout_bpc": round(bpc, 4), "feed_seconds": round(secs, 1),
                    "chars_per_second": round((stage - (log[-1]["chars_fed"] if log else 0)) / max(secs, 1e-9)),
                    "sample": "Once upon a time" + sample})
        print(json.dumps(log[-1], ensure_ascii=False)[:900], flush=True)
        (OUT / f"organism_curve{tag}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
        if fed >= len(train):
            break
    org.save(OUT / f"organism_tinystories{tag}.npz")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
