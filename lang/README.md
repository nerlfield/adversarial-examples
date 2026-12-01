# The organism: an online language learner from an overnight tournament of strange ideas

25 learning rules borrowed from other fields (ant colonies, immune systems, markets, crystal growth,
hyperdimensional memory, sleep, dreams, epidemics, evolution, ...) were each coded and scored on one test:
read a stream of TinyStories text, predict every next character *before* learning it, and count the bits
it costs (bits per character, lower is better). The survivors were assembled into one learner, the
organism, and tuned the same way: every change had to lower the score to stay.

## Use it

```bash
pip install numba numpy torch   # torch only for the optional cortex
python lang/chat.py             # loads data/lang/organism_tinystories_nocortex.npz if present
```

In the chat: type text and it learns it at once and continues it; `/teach <fact>` memorizes a fact
(rehearsed 3 times, like saying it to yourself); `/feed <file>` learns a whole file, any language;
`/write [prompt]`; `/stats` shows which mechanisms it currently trusts; `/save`, `/load`.

From Python:

```python
from organism import Organism
org = Organism()                       # empty; or Organism.load("data/lang/organism_tinystories_nocortex.npz")
org.feed(open("my_text.txt").read())   # learns while reading, ~25k chars/s on one CPU core
org.teach("My dog is called Pirozhok.")
print(org.write("My dog is called", 60, temperature=0.3))
```

## How it works

Seven traders each predict the next character; a market of Kelly bettors decides how much to trust each.

| trader | idea | origin |
|---|---|---|
| context memory | counts of what followed each of the last 0..8 characters (byte counters, collision tags) | compression |
| words | previous 1-3 words + the part of the current word typed so far | language as words |
| contagion | three speeds of fast-fading "infection" by recently used patterns; the fastest is wiped per story | epidemics |
| deja vu | continue the longest recent repeat; trust learned per match length | Lempel-Ziv / memory |
| story memory | words already used in this story shape the spelling of the next word | topic memory |
| gravity | 64-D particles; a context is the centre of mass of its pieces, so unseen contexts still land somewhere sensible; replayed during sleep | physics / hippocampal replay |
| cortex (optional) | small online LSTM | neural nets |

Market: exchanges keyed by previous char, previous two chars and deja-vu match length mix traders
linearly; one exchange multiplies their probabilities like independent evidence; a top exchange mixes
the exchanges. Fractional Kelly (stake^0.4) and a 2% wealth tax. A metacognition layer recalibrates
the final probabilities by how often "I'm 30% sure" turned out right after each character.

## Files

- `bench.py` the test; `ideas_a.py`, `ideas_b.py`, `ideas_c.py` the 27 rules; `run_ideas.py` runs them
- `baselines.py` Witten-Bell n-grams and online LSTM; `mix.py`, `mix2.py` the market experiments
- `organism.py` the final learner; `train.py` staged training curve; `lstm_curve.py` the LSTM curve
- `chat.py` talk to it and teach it; `demo.py` one-shot fact and new-language demos
