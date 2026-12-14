"""Build ``data/general.txt`` (~40 KB) from original sentence templates.

Run:  python data/build_corpus.py

A fixed seed makes the corpus reproducible.  Sentences are assembled from
hand-written templates and slot lists (people, places, activities, times),
giving ordinary declarative prose about everyday adult life -- deliberately
a *different* style/domain from the kid-friendly science Q->A fine-tune set,
so that LoRA fine-tuning has a visible distribution shift to learn.
"""

import random
from pathlib import Path

SEED = 1234
TARGET_CHARS = 40_000

SUBJECTS = [
    "the librarian", "a young teacher", "the shop keeper", "an old farmer",
    "the train conductor", "a careful gardener", "the baker", "a quiet student",
    "the postman", "a busy clerk", "the musician", "a tall carpenter",
    "the ferryman", "a patient nurse", "the historian", "a cheerful cook",
    "the blacksmith", "a thoughtful writer", "the shepherd", "a diligent farmer",
]
VERBS = [
    "sorted the papers on the desk", "watered the rows of beans",
    "read the letter twice before answering", "packed the wooden crates",
    "checked the timetable on the wall", "mended the fence near the road",
    "carried the basket to the market", "wrote the names in a small book",
    "opened the windows to let in fresh air", "counted the coins in the drawer",
    "folded the tablecloth after lunch", "oiled the hinges of the gate",
    "arranged the tools along the bench", "filled the kettle with clean water",
    "marked the map with a pencil", "swept the leaves from the porch",
    "stacked the books beside the lamp", "tied the parcel with strong string",
    "painted the sign above the door", "listed the goods for the next day",
]
PLACES = [
    "near the river market", "in the village hall", "beside the stone bridge",
    "at the corner of the main street", "under the tall elms", "in the harbour office",
    "by the school garden gate", "inside the warm workshop", "along the narrow lane",
    "in the public library reading room", "near the station platform",
    "at the far end of the orchard", "outside the bakery door",
    "in the quiet council chamber", "by the mill pond", "in the old bookshop",
]
TIMES = [
    "early in the morning", "just before noon", "later that afternoon",
    "as the sun began to set", "after the evening rain", "on a bright saturday",
    "during the long winter weeks", "when the first frost arrived",
    "at the start of the new term", "while the church bells rang",
    "after the harvest was gathered in", "before the first train departed",
]
OBJECTS = [
    "a bundle of letters", "three baskets of apples", "a torn coat",
    "the heavy ledger", "a spool of copper wire", "a jug of milk",
    "an atlas of the coastline", "a box of seedlings", "the brass key",
    "a folded newspaper", "a sack of flour", "the Sunday register",
    "a painting of the valley", "a crate of peaches", "the parish map",
]
EXTRA_SENTENCES = [
    "The ferry crossed the harbour slowly while gulls circled above the masts.",
    "A notice on the board announced that the market would close an hour early.",
    "She kept a careful record of every visitor who came to the small museum.",
    "The council planned to repair the footpath before the winter storms began.",
    "He recalled the journey north and the towns they had passed through.",
    "The orchard gate stood open and bees moved between the rows of blossom.",
    "A thin mist lay over the fields until the wind lifted it from the valley.",
    "The committee agreed to plant hedges along the road to shelter the walkers.",
    "Everyone in the queue waited patiently for the clerk to stamp the forms.",
    "The old lighthouse keeper trimmed the lamp and logged the weather each night.",
]


def build_corpus(seed: int = SEED, target_chars: int = TARGET_CHARS) -> str:
    rng = random.Random(seed)
    sentences = []
    total = 0
    templates = [
        "{subj_cap} {verb} {place} {time}.",
        "{subj_cap} {verb} {time} {place}.",
        "{time_cap}, {subj} {verb} {place}.",
        "{subj_cap} carried {obj} {place} {time}.",
        "{subj_cap} {verb}, and {obj} lay nearby {place}.",
    ]
    while total < target_chars:
        if rng.random() < 0.12:
            sentence = rng.choice(EXTRA_SENTENCES)
        else:
            template = rng.choice(templates)
            sentence = template.format(
                subj=rng.choice(SUBJECTS),
                subj_cap=rng.choice(SUBJECTS).capitalize(),
                verb=rng.choice(VERBS),
                place=rng.choice(PLACES),
                time=rng.choice(TIMES),
                time_cap=rng.choice(TIMES).capitalize(),
                obj=rng.choice(OBJECTS),
            )
            # Fix the {subj_cap} draw above being independent is fine (grammar kept simple).
        sentences.append(sentence)
        total += len(sentence) + 1
        if len(sentences) % 7 == 0:
            sentences.append("\n")
            total += 1
    text = " ".join(sentences).replace(" \n ", "\n").replace(" \n", "\n")
    return text[:target_chars].rsplit(".", 1)[0] + ".\n"


def main() -> None:
    out = Path(__file__).with_name("general.txt")
    text = build_corpus()
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} chars, ~{len(text)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
