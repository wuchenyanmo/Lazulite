"""Karatimer v2.2.1 ordered line matching for short versions of songs."""
import numpy as np

def edit_distance(a, b):
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    previous = list(range(m + 1))
    current = [0] * (m + 1)
    for i in range(1, n + 1):
        current[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (0 if ai == b[j - 1] else 1))
        previous, current = current, previous
    return previous[m]


def greedy(scores):
    """(time ms, token) of each token in the best path without its blanks and repeats."""
    out, previous = [], -1
    for t, x in enumerate(np.argmax(scores, axis=-1).tolist() if len(scores) else []):
        if x != 0 and x != previous:
            out.append((t * 20.0, int(x)))
        previous = x
    return out


def heard(scores):
    return [token for _, token in greedy(scores)]


def match_lines(scores, line_tokens, vowels, min_sim=0.28, top_k=4):
    """the lines that were sung, in order: each line's best matches in what was heard, then the best chain of them."""
    stamped = greedy(scores)
    n_heard, n_lines = len(stamped), len(line_tokens)
    if n_heard == 0 or n_lines == 0:
        return list(range(n_lines))
    times = [t for t, _ in stamped]
    ids = [k for _, k in stamped]
    heard_vowels = [vowels.get(k, 0) for k in ids]

    candidates = []
    for tokens in line_tokens:
        m = len(tokens)
        if m == 0:
            candidates.append([])
            continue
        token_vowels = [vowels.get(k, 0) for k in tokens]
        previous, previous_start = [0.0] * (n_heard + 1), list(range(n_heard + 1))
        for i in range(1, m + 1):
            token, vowel = tokens[i - 1], token_vowels[i - 1]
            current = [-1.5 * i] + [0.0] * n_heard
            current_start = [0] * (n_heard + 1)
            for j in range(1, n_heard + 1):
                score = 2.0 if token == ids[j - 1] else (0.9 if (vowel > 0 and vowel == heard_vowels[j - 1]) else -1.5)
                diagonal, up, left = previous[j - 1] + score, previous[j] - 1.5, current[j - 1] - 1.5
                if diagonal >= up and diagonal >= left:
                    current[j], current_start[j] = diagonal, previous_start[j - 1]
                elif up >= left:
                    current[j], current_start[j] = up, previous_start[j]
                else:
                    current[j], current_start[j] = left, current_start[j - 1]
            previous, previous_start = current, current_start
        best, separation = 2.0 * m, max(3, m // 2)
        picked = []
        for end in sorted(range(1, n_heard + 1), key=lambda j: previous[j], reverse=True):
            sim = previous[end] / best
            if sim < (min_sim - 0.04):
                break
            if any(abs(end - other) < separation for other, _, _, _ in picked):
                continue
            start = max(0, min(end - 1, previous_start[end]))
            picked.append((end, times[start], times[end - 1] + 40.0, sim))
            if len(picked) >= top_k:
                break
        candidates.append([(ts, te, sim) for _, ts, te, sim in picked])

    dp, back, best_overall = [], [], (0.0, -1, -1)
    for i in range(n_lines):
        m = max(1, len(line_tokens[i]))
        row, row_back = [], []
        for ci, (ts, _, sim) in enumerate(candidates[i]):
            reward = (sim - min_sim) * (m ** 0.75)
            best_value, best_previous = reward, None
            for j in range(i - 1, -1, -1):
                for cj, (_, te_j, _) in enumerate(candidates[j]):
                    if te_j <= ts + 300.0:
                        bonus = 0.25 if j == i - 1 else (-0.15 if (i - j) > 1 else 0.0)
                        value = dp[j][cj] + reward + bonus
                        if value > best_value:
                            best_value, best_previous = value, (j, cj)
            row.append(best_value)
            row_back.append(best_previous)
            if best_value > best_overall[0]:
                best_overall = (best_value, i, ci)
        dp.append(row)
        back.append(row_back)

    if best_overall[1] < 0:
        return list(range(n_lines))
    kept, i, ci = [], best_overall[1], best_overall[2]
    while i >= 0:
        kept.append(i)
        link = back[i][ci]
        if link is None:
            break
        i, ci = link
    kept.reverse()
    if len(kept) >= 2:
        # empty lines between two kept ones stay
        keep = set(kept)
        for a, b in zip(kept, kept[1:]):
            if b - a <= 3 and all(len(line_tokens[k]) == 0 for k in range(a + 1, b)):
                keep.update(range(a + 1, b))
        kept = sorted(keep)
    return kept


