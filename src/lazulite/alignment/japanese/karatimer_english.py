"""Karatimer v2.2.1 English normalization, with package-owned pronunciation data."""
import gzip
import re
from functools import lru_cache
from pathlib import Path

# blank is 0; 1..15 are vowels, 16..39 consonants
PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y",
    "Z", "ZH",
]
PHONEME_IDS = {phoneme: index for index, phoneme in enumerate(PHONEMES, 1)}
VOWEL_PHONEMES = frozenset(PHONEMES[:15])
# a vowel phoneme's id to a class, for matching lines against what was heard
PHONEME_VOWELS = {PHONEME_IDS[phoneme]: index for index, phoneme in enumerate(PHONEMES[:15], 1)}

VOWEL_LETTERS = frozenset("aeiouy")
ONSET_LETTERS = frozenset({
    "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr", "ph", "pl", "pr",
    "qu", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "tw", "wh", "wr",
    "scr", "shr", "spl", "spr", "str", "thr",
})
ONSETS_2 = frozenset({
    "P R", "T R", "K R", "B R", "D R", "G R", "F R", "TH R", "SH R",
    "P L", "K L", "B L", "G L", "F L", "S L", "T W", "K W", "D W", "G W", "S W", "TH W",
    "S P", "S T", "S K", "S M", "S N", "S F",
    "P Y", "B Y", "K Y", "G Y", "F Y", "V Y", "HH Y", "M Y", "N Y", "T Y", "D Y", "S Y",
})
ONSETS_3 = frozenset({"S P R", "S T R", "S K R", "S P L", "S K W", "S P Y", "S T Y", "S K Y"})
# spelling rules for words missing from the dictionary, tried in order
SPELLING = (
    ("tion", ("SH", "AH", "N")), ("sion", ("ZH", "AH", "N")), ("ough", ("OW",)), ("igh", ("AY",)),
    ("eigh", ("EY",)), ("tch", ("CH",)), ("dge", ("JH",)), ("sch", ("S", "K")), ("chr", ("K", "R")),
    ("qu", ("K", "W")), ("ch", ("CH",)), ("sh", ("SH",)), ("th", ("TH",)), ("ph", ("F",)),
    ("wh", ("W",)), ("gh", ()), ("kn", ("N",)), ("wr", ("R",)), ("ck", ("K",)), ("ng", ("NG",)), ("nk", ("NG", "K")),
    ("ee", ("IY",)), ("ea", ("IY",)), ("oo", ("UW",)), ("ou", ("AW",)), ("ow", ("OW",)),
    ("ai", ("EY",)), ("ay", ("EY",)), ("oi", ("OY",)), ("oy", ("OY",)), ("au", ("AO",)), ("aw", ("AO",)),
    ("ie", ("IY",)), ("ei", ("EY",)), ("ue", ("UW",)), ("ui", ("UW",)), ("er", ("ER",)), ("ir", ("ER",)), ("ur", ("ER",)),
    ("ar", ("AA", "R")), ("or", ("AO", "R")),
)
LETTER_SOUNDS = {
    "a": ("AE",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH",), "f": ("F",), "g": ("G",),
    "h": ("HH",), "i": ("IH",), "j": ("JH",), "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",),
    "o": ("AA",), "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",), "u": ("AH",),
    "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("IY",), "z": ("Z",),
}


@lru_cache(maxsize=8)
def dictionary(resource, mtime_ns, size):
    """word -> phonemes, from english.tsv.gz."""
    words = {}
    with gzip.open(resource, "rt", encoding="utf-8") as file:
        for line in file:
            word, phonemes = line.rstrip("\n").split("\t", 1)
            words[word] = phonemes.split(" ")
    return words


def pronounce(word, resource):
    state = Path(resource).stat()
    words = dictionary(resource, state.st_mtime_ns, state.st_size)
    word = re.sub(r"[^a-z']", "", word.lower())
    if not word:
        return []
    if word in words:
        return words[word]
    if word.endswith("'s") and word[:-2] in words:
        base = words[word[:-2]]
        return base + (["IH", "Z"] if base[-1] in ("S", "Z", "SH", "ZH", "CH", "JH") else ["Z"])
    if word.endswith("in'") and (word[:-1] + "g") in words:
        base = words[word[:-1] + "g"]
        return base[:-1] + ["N"] if base and base[-1] == "NG" else base
    if word.endswith("s") and len(word) > 3 and word[:-1] in words:
        return words[word[:-1]] + ["Z"]
    if word.endswith("ed") and len(word) > 4 and word[:-2] in words:
        return words[word[:-2]] + ["D"]
    if word.endswith("ing") and len(word) > 5 and word[:-3] in words:
        return words[word[:-3]] + ["IH", "NG"]
    spelled = word.replace("'", "")
    if (len(spelled) > 2 and spelled.endswith("e") and any(c in VOWEL_LETTERS for c in spelled[:-1])
            and not (len(spelled) >= 3 and spelled[-2] == "l" and spelled[-3] not in VOWEL_LETTERS)):
        spelled = spelled[:-1]
    out, i = [], 0
    while i < len(spelled):
        for pattern, sounds in SPELLING:
            if spelled.startswith(pattern, i):
                out.extend(sounds)
                i += len(pattern)
                break
        else:
            letter = spelled[i]
            if i == 0 and letter == "y":
                out.append("Y")
            elif letter in LETTER_SOUNDS and not (i > 0 and spelled[i] == spelled[i - 1] and letter not in "aeiou"):
                out.extend(LETTER_SOUNDS[letter])
            i += 1
    return out


def syllables(phonemes):
    """split phonemes into syllables, giving each the longest legal onset."""
    vowels = [i for i, p in enumerate(phonemes) if p in VOWEL_PHONEMES]
    if len(vowels) <= 1:
        return [phonemes] if phonemes else []
    cuts = [0]
    for k in range(len(vowels) - 1):
        c0, c1 = vowels[k] + 1, vowels[k + 1]
        if c1 - c0 <= 1:
            cut = c0
        elif c1 - c0 == 2:
            cut = c0 if f"{phonemes[c0]} {phonemes[c0 + 1]}" in ONSETS_2 else c0 + 1
        else:
            three = f"{phonemes[c1 - 3]} {phonemes[c1 - 2]} {phonemes[c1 - 1]}"
            two = f"{phonemes[c1 - 2]} {phonemes[c1 - 1]}"
            cut = (c1 - 3) if three in ONSETS_3 else ((c1 - 2) if two in ONSETS_2 else c1 - 1)
        cuts.append(cut)
    cuts.append(len(phonemes))
    return [phonemes[cuts[k]:cuts[k + 1]] for k in range(len(cuts) - 1)]


def spell(word, count):
    """split the written word into `count` pieces, one per syllable."""
    if count <= 1 or len(word) <= 1:
        return [word]
    lower = word.lower()
    if lower.endswith("n't") and len(lower) >= 5 and count >= 2 and lower[-4] not in VOWEL_LETTERS:
        return spell(word[:-3], count - 1) + [word[-3:]]
    spans, i = [], 0
    while i < len(lower):
        if lower[i] in VOWEL_LETTERS:
            j = i + 1
            while j < len(lower) and lower[j] in VOWEL_LETTERS:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    # a silent final e
    if len(spans) > count and spans[-1] == (len(lower) - 1, len(lower)) and lower[-1] == "e":
        if not (len(lower) >= 3 and lower[-2] == "l" and lower[-3] not in VOWEL_LETTERS):
            spans.pop()
    while len(spans) > count:
        best = min(range(1, len(spans)), key=lambda k: spans[k][0] - spans[k - 1][1])
        spans[best - 1] = (spans[best - 1][0], spans[best][1])
        spans.pop(best)
    while len(spans) < count:
        best = max(range(len(spans)), key=lambda k: spans[k][1] - spans[k][0]) if spans else -1
        if best >= 0 and (spans[best][1] - spans[best][0]) >= 2:
            a, b = spans[best]
            middle = a + (b - a) // 2
            spans[best:best + 1] = [(a, middle), (middle, b)]
        else:
            cuts = [round(len(word) * j / count) for j in range(count + 1)]
            return [word[cuts[j]:cuts[j + 1]] for j in range(count) if cuts[j + 1] > cuts[j]]
    cuts = [0]
    for k in range(count - 1):
        c0, c1 = spans[k][1], spans[k + 1][0]
        consonants = lower[c0:c1]
        if len(consonants) <= 1:
            cut = c0
        elif len(consonants) == 2:
            cut = c0 if consonants in ONSET_LETTERS else c0 + 1
        else:
            cut = c1 - 3 if consonants[-3:] in ONSET_LETTERS else (c1 - 2 if consonants[-2:] in ONSET_LETTERS else c0 + 1)
        cuts.append(cut)
    cuts.append(len(word))
    parts = [word[cuts[k]:cuts[k + 1]] for k in range(count)]
    return parts if all(parts) else [word]


def word_syllables(word, resource):
    """[(written piece, phoneme ids)] for one english word."""
    phonemes = pronounce(word, resource)
    if not phonemes:
        return []
    split = syllables(phonemes)
    written = spell(word, len(split))
    if len(written) != len(split):
        written, split = [word], [phonemes]
    out = []
    for piece, sounds in zip(written, split):
        ids = [PHONEME_IDS[p] for p in sounds if p in PHONEME_IDS]
        if ids:
            out.append((piece, ids))
    return out
