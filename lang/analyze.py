"""Per-character error breakdown on the held-out stories, for any set of saved per-char bit arrays."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bench import RAW, ROOT  # noqa: E402

D = ROOT / "data" / "lang"
text = RAW.read_text(encoding="utf-8", errors="ignore").replace("<|endoftext|>", "\x01")
held = text[-200_000:]
held = held[held.index("\x01") + 1:][:50_000]
train = text[:-200_000]
models = {n: np.load(D / f"{n}_heldout_bits.npy") for n in sys.argv[1:] or ["org", "tf"] if (D / f"{n}_heldout_bits.npy").exists()}
N = min(len(b) for b in models.values())
h = held[:N]

# categories
prev = np.array([" "] + list(h[:-1]))
cur = np.array(list(h))
is_letter = np.char.isalpha(cur)
word_start = is_letter & ~np.char.isalpha(prev)
cap_start = word_start & np.char.isupper(cur)
inside = is_letter & ~word_start
space = cur == " "
punct = ~is_letter & ~space & (cur != "\n") & (cur != "\x01")
newline = (cur == "\n") | (cur == "\x01")

# novelty: has the 8-char context before this char ever appeared in training?
def grams(s, k):
    a = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    h_ = np.zeros(len(a), np.uint64)
    for j in range(k):
        h_ = h_ * np.uint64(1000003) + np.roll(a, j)
    return h_


k = 8
tg = np.unique(grams(train, k)[k:])
hg = grams(h, k)
ctx = np.zeros(N, np.uint64)
ctx[1:] = hg[:-1]  # context ending right before each char
seen_ctx = np.isin(ctx, tg)
seen_ctx[:k] = True

# is the current word a repeat within its story?
story_start = 0
words_in_story = set()
word_repeat = np.zeros(N, bool)
w = ""
for i, c in enumerate(h):
    if c == "\x01":
        words_in_story = set()
    if c.isalpha():
        w += c
    else:
        if w:
            words_in_story.add(w.lower())
        w = ""
# mark chars of words that already occurred earlier in the same story
words_in_story = set()
i = 0
while i < N:
    if h[i] == "\x01":
        words_in_story = set()
    if h[i].isalpha():
        j = i
        while j < N and h[j].isalpha():
            j += 1
        wd = h[i:j].lower()
        if wd in words_in_story:
            word_repeat[i:j] = True
        words_in_story.add(wd)
        i = j
    else:
        i += 1

cats = {
    "all": np.ones(N, bool), "word start": word_start, "  capitalized start (names, sentence start)": cap_start,
    "inside word": inside, "space": space, "punctuation": punct, "newline / story end": newline,
    "context of 8 chars seen in training": seen_ctx, "context of 8 chars NEVER seen": ~seen_ctx,
    "word already used in this story": word_repeat & is_letter, "word new in this story": ~word_repeat & is_letter,
}
names = list(models)
print(f"{'category':48s} {'share':>6s} " + " ".join(f"{n + ' bpc':>9s} {n + ' %bits':>9s}" for n in names))
for c, m in cats.items():
    row = f"{c:48s} {m.mean():6.1%} "
    for n in names:
        b = models[n][:N]
        row += f"{b[m].mean():9.3f} {b[m].sum() / b.sum():9.1%} "
    print(row)
if len(names) == 2:
    a, b = models[names[0]][:N], models[names[1]][:N]
    d = a - b
    print(f"\nwhere {names[0]} loses to {names[1]} (share of the total gap {d.sum() / N:.3f} bpc):")
    for c, m in cats.items():
        if c != "all":
            print(f"  {c:46s} {d[m].sum() / d.sum():7.1%} of the gap")
