import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench import load, run  # noqa: E402
import ideas_a as ia  # noqa: E402
import ideas_b as ib  # noqa: E402
import ideas_c as ic  # noqa: E402

_, _, CH = load(1000)
SP, DOT, EOT = CH.index(" "), CH.index("."), CH.index("\x01")
COMMA, QUOTE, NL = CH.index(","), CH.index('"'), CH.index("\n")
IDEAS = {
    "01_ant": (ia.ant, "pheromone trails with evaporation"),
    "02_immune": (ia.immune, "clonal selection, 4 antibodies per context, affinity maturation"),
    "03_market": (ia.market, "Kelly-betting traders, wealth tax"),
    "04_crystal": (ia.crystal, "contexts nucleate after 3 sightings"),
    "05_hdc": (ia.hdc, "hyperdimensional prototypes, no tables"),
    "06_sdm": (ia.sdm, "Kanerva sparse distributed memory"),
    "07_reservoir": (ia.reservoir, "random recurrent net + LSH-bucket counts"),
    "08_gravity": (ia.gravity, "particles pulled/pushed in 16-D"),
    "09_sleep": (ia.sleep, "short contexts learn only in sleep replay"),
    "10_dream": (ia.dream, "learns from its own dreams"),
    "11_surprise": (ib.surprise, "write strength grows with surprise"),
    "12_contagion": (ib.contagion, "fast-decaying infectious cache"),
    "13_evolution": (ib.evolution, "evolving context masks (which past chars to look at)"),
    "14_dejavu": (ib.dejavu, "history repeats: longest-match continuation"),
    "15_quorum": (ib.quorum, "quorum of confident skip-pair bacteria"),
    "16_species": (ib.species, "contexts in learned char-species space"),
    "17_rhythm": (lambda X, A: ib.rhythm(X, A, SP, DOT), "clocks: position in word/sentence"),
    "18_ebbinghaus": (ib.ebbinghaus, "forgetting curve + spacing bonus"),
    "19_words": (lambda X, A: ib.words(X, A, SP), "previous words + partial word contexts"),
    "21_wordclass": (lambda X, A: ib.wordclass(X, A, SP, 64), "word roles clustered by what follows them"),
    "22_cross": (ic.cross, "contexts with one blurred position (cross-reactive antibodies)"),
    "23_story": (lambda X, A: ic.story(X, A, SP, EOT), "words of this story shape spelling of the next"),
    "24_contagion3": (lambda X, A: ic.contagion3(X, A, EOT), "three infection speeds as traders, fast one reset per story"),
    "25_gravity64": (lambda X, A: ic.gravity64(X, A, SP), "64-D particles, context = centre of mass of its pieces"),
    "26_wordskip": (lambda X, A: ic.wordskip(X, A, SP), "story templates: word contexts with one word blurred"),
    "27_situation": (lambda X, A: ic.situation(X, A, SP, EOT), "analogy: MinHash of the story's recent word set"),
    "28_commutation": (lambda X, A: ic.commutation(X, A, SP, EOT, True, 4.0), "commutation test: substitutable words share contexts"),
    "28_nocommute": (lambda X, A: ic.commutation(X, A, SP, EOT, False, 4.0), "control: same learner without word classes"),
    "29_echo": (lambda X, A: ic.echo(X, A, SP, DOT, COMMA, QUOTE, NL), "echolocation: distances to . , \" newline, open quote"),
    "30_morph": (lambda X, A: ic.morph(X, A, SP), "ending of previous word + start of current word"),
    "20_regional": (ia.market_regional, "traders' wealth local to previous char"),
}
if __name__ == "__main__":
    for name in sys.argv[1:]:
        fn, note = IDEAS[name]
        try:
            run(name, fn, note=note)
        except Exception as e:  # keep the overnight batch going
            print(name, "FAILED", repr(e)[:300], flush=True)
