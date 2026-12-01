"""Same stream with every space removed: which learners still find structure?"""
import sys
import numpy as np
sys.path.insert(0, ".")
from bench import load  # noqa: E402
import ideas_b as ib  # noqa: E402
import ideas_c as ic  # noqa: E402
from baselines import wb_run  # noqa: E402
from mix import kelly  # noqa: E402

X, A, CH = load(2_400_000)
SP, EOT = CH.index(" "), CH.index("\x01")
X = X[X != SP][:2_000_000].copy()
runs = {
    "n-grams 0..5 (Witten-Bell)": lambda: wb_run(X, A, 5),
    "words (space-based)": lambda: ib.words(X, A, SP),
    "jury on words (space-based)": lambda: ic.jury(X, A, SP, EOT, 0.4),
    "infant segmentation": lambda: ic.infant(X, A, 1.5),
    "jury on self-cut chunks": lambda: ic.jury_chunks(X, A, 1.5, 0.4),
    "contagion (3 speeds)": lambda: ic.contagion3(X, A, EOT),
}
bits = {}
for name, f in runs.items():
    b = f()
    bits[name] = b
    print(f"{name:32s} {b.mean():.3f}  last 1M {b[1_000_000:].mean():.3f}", flush=True)
region = np.concatenate([[0], X[:-1]]).astype(np.int64)
for combo in (["n-grams 0..5 (Witten-Bell)", "contagion (3 speeds)", "words (space-based)", "jury on words (space-based)"],
              ["n-grams 0..5 (Witten-Bell)", "contagion (3 speeds)", "infant segmentation", "jury on self-cut chunks"]):
    P = np.stack([2.0 ** -bits[n] for n in combo], 1)
    b = kelly(P, region, A, 0.002)
    print("ecosystem:", " + ".join(combo[2:]), f"{b.mean():.3f}  last 1M {b[1_000_000:].mean():.3f}")
