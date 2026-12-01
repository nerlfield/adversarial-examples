"""Demos for the morning report.
  1. one-shot learning: tell the trained organism a new fact once, then ask it to continue the sentence
  2. a new language from scratch: a fresh organism reads Russian Wikipedia text; surprise falls as it reads
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bench import ROOT  # noqa: E402
from organism import Organism  # noqa: E402

OUT = ROOT / "data" / "lang"


def one_shot(path):
    global STORIES
    from bench import RAW
    STORIES = RAW.read_text(encoding="utf-8", errors="ignore")[-400_000:-200_000].replace("<|endoftext|>", "\x01")
    org = Organism.load(path)
    res = []
    facts = [("My dog is called Pirozhok and he likes to eat soup.", "My dog is called"),
             ("The secret word of the castle is purple banana.", "The secret word of the castle is")]
    for fact, prompt in facts:
        before = org.write(prompt, 45, 0.3, seed=0, one_story=False)
        b = org.teach(fact + "\n")
        after = org.write(prompt, 45, 0.3, seed=0, one_story=False)
        org.feed(STORIES)  # live a little longer: read more stories
        later = org.write(prompt, 45, 0.3, seed=0, one_story=False)
        res.append({"fact": fact, "prompt": prompt, "before": before, "after_teach": after,
                    "after_reading_200k_more_chars": later, "surprise_first_time": round(float(b.mean()), 2)})
        print(json.dumps(res[-1], ensure_ascii=False), flush=True)
    return res


def new_language():
    text = (ROOT / "data" / "text" / "ru" / "ru_wiki.txt").read_text(encoding="utf-8")
    alphabet = sorted(set(text), key=lambda c: -text.count(c))[:120]
    org = Organism(alphabet=alphabet)
    bits = org.feed(text)
    k = 25_000
    curve = [{"chars_read": i + k, "bits_per_char": round(float(bits[i:i + k].mean()), 3)} for i in range(0, len(bits), k)]
    sample = org.write("Собака", 400, 0.5, seed=3, one_story=False)
    print(json.dumps(curve[:3] + curve[-3:], ensure_ascii=False))
    print("Собака" + sample)
    return {"curve": curve, "sample": "Собака" + sample}


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else str(OUT / "organism_tinystories_nocortex.npz")
    out = {"one_shot": one_shot(model), "russian": new_language()}
    (OUT / "demo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
