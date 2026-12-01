"""Space-agnostic vs word-based learners on Russian Wikipedia text (with and without spaces)."""
import sys
import numpy as np
sys.path.insert(0, ".")
import ideas_b as ib  # noqa: E402
import ideas_c as ic  # noqa: E402
from baselines import wb_run  # noqa: E402
from mix import kelly  # noqa: E402
from bench import ROOT  # noqa: E402

text = (ROOT / "data" / "text" / "ru" / "ru_wiki.txt").read_text(encoding="utf-8")
chars = list(dict.fromkeys(["\x01", " "] + sorted(set(text), key=lambda c: -text.count(c))))[:120]
idx = {c: i for i, c in enumerate(chars)}
A = 128
for spaces in (True, False):
    t = text if spaces else text.replace(" ", "")
    X = np.array([idx.get(c, A - 1) for c in t], np.uint8)
    SP, EOT = idx[" "], idx["\x01"]
    runs = {"n-grams": lambda: wb_run(X, A, 5), "contagion": lambda: ic.contagion3(X, A, EOT),
            "words": lambda: ib.words(X, A, SP), "jury on words": lambda: ic.jury(X, A, SP, EOT, 0.4),
            "infant chunks": lambda: ic.infant(X, A, 1.5), "jury on chunks": lambda: ic.jury_chunks(X, A, 1.5, 0.4)}
    bits = {k: f() for k, f in runs.items()}
    region = np.concatenate([[0], X[:-1]]).astype(np.int64)
    print("WITH spaces" if spaces else "WITHOUT spaces", len(X), "chars")
    for k, b in bits.items():
        print(f"   {k:16s} {b.mean():.3f}")
    for combo in (["n-grams", "contagion", "words", "jury on words"], ["n-grams", "contagion", "infant chunks", "jury on chunks"]):
        b = kelly(np.stack([2.0 ** -bits[n] for n in combo], 1), region, A, 0.002)
        print(f"   ecosystem + {combo[2]} + {combo[3]}: {b.mean():.3f}")
