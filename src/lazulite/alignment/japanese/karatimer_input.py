"""Kana and English targets on NEST's two acoustic heads."""
import re
import numpy as np
from .kana import to_hiragana


def nest_texts(readings, options, resources):
    if not options.latin_normalize:
        return [' '.join(text.split()) for text in readings]
    from .karatimer_english import word_syllables
    values = []
    for reading in readings:
        tokens = []
        text = to_hiragana(reading).replace('’', "'").replace('‘', "'")
        for piece in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|[^A-Za-z]+", text):
            if piece[0].isascii() and piece[0].isalpha():
                from .karatimer_english import PHONEMES
                if not resources or 'english' not in resources:
                    raise ValueError('Karatimer NEST English pronunciation resource is required')
                tokens.extend(PHONEMES[i - 1] for _, ids in word_syllables(piece, resources['english']) for i in ids)
            else:
                # Keep unknown sounds visible to the common vocabulary check.
                tokens.extend(c for c in piece if not c.isspace())
        values.append(' '.join(tokens))
    return values


def select_nest_lines(evidence, request, tokens, ranges, spans=None):
    """Identify whole skipped lines, preserving the IDs of every requested object."""
    from .karatimer_matching import match_lines, heard, edit_distance
    from .karatimer_timing import VOWELS
    from .karatimer_metadata import NEST_VOCAB
    from .karatimer_english import PHONEME_VOWELS
    if len(request.lines) < 6:
        return set(l.line_id for l in request.lines)
    kana_lines, english_lines = [], []
    for line in request.lines:
        ids = [t for u in line.units for t in tokens[slice(*ranges[u.unit_id])]]
        kana_lines.append([t for t in ids if 0 < t < 83])
        english_lines.append([t - 82 for t in ids if t >= 83])
    n_kana, n_english = sum(map(len, kana_lines)), sum(map(len, english_lines))
    active = evidence['voice'][:, 0]
    sung = max(1., float(np.sum(active > .35)) * .02)
    english = n_kana < 40
    should_check = n_kana >= 40 and n_kana / sung > 10.5 or english and n_english >= 80 and n_english / sung > 26
    scores = evidence['english' if english else 'kana']
    line_tokens = english_lines if english else kana_lines
    vowel_map = PHONEME_VOWELS if english else {NEST_VOCAB[k]: v for k, v in VOWELS.items()}
    if spans is not None:
        checked = bad = 0
        for line, expected in zip(request.lines, line_tokens):
            positions = [j for u in line.units for j in range(*ranges[u.unit_id])]
            if not positions or len(expected) < (6 if english else 3):
                continue
            checked += 1
            a, b = spans[positions[0]][0], spans[positions[-1]][1]
            if (len(expected) / max(.05, (b - a) * .02) > (32 if english else 15)
                    or float(np.mean(active[a:b])) < .22
                    or edit_distance(expected, heard(scores[a:b])) / len(expected) > .78):
                bad += 1
        should_check |= checked >= 6 and bad >= max(3, round(.18 * checked))
    if should_check:
        kept = match_lines(scores, line_tokens, vowel_map, min_sim=.22 if english else .28)
        if 2 <= len(kept) <= len(request.lines) - 2:
            return {request.lines[i].line_id for i in kept}
    return {l.line_id for l in request.lines}


def retain_nest_lines(request, tokens, ranges, problems, kept):
    selected, new_ranges = [], {}
    for line in request.lines:
        for unit in line.units:
            start = len(selected)
            if line.line_id in kept:
                selected.extend(tokens[slice(*ranges[unit.unit_id])])
            else:
                problems[unit.unit_id] = 'not_sung'
            new_ranges[unit.unit_id] = (start, len(selected))
    return selected, new_ranges
