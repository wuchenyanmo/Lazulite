"""Fuse object envelopes in integer milliseconds. Input order breaks ties only."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from statistics import median

Interval = tuple[int, int]
TOLERANCE_MS = 110


@dataclass(frozen=True)
class Target:
    id: str
    line_id: str
    previous: Interval | None = None


def consensus(values: Mapping[str, int]) -> tuple[int, list[str]]:
    """Return the equal-vote estimate and contributing model IDs, in priority order."""
    center = median(values.values())
    kept = [k for k, x in values.items() if abs(x - center) <= TOLERANCE_MS]
    if len(values) == 2 and max(values.values()) - min(values.values()) > TOLERANCE_MS:
        kept = []
    if len(kept) < 2:
        # No central agreement. Prefer the larger cluster, then the highest priority.
        groups = [
            [k for k, x in values.items() if abs(x - anchor) <= TOLERANCE_MS] for anchor in values.values()
        ]
        kept = max(groups, key=lambda group: (len(group), -list(values).index(group[0])))
    return round(sum(values[k] for k in kept) / len(kept)), kept


def _window(windows, notes, left, right, count):
    supported = []
    for a, b in windows:
        inside = [(max(a, x), min(b, y)) for x, y in notes if min(b, y) - max(a, x) >= 10]
        if inside:
            start = min(x for x, _ in inside) if right and not left else a
            end = max(y for _, y in inside) if left and not right else b
            supported.append((start, end) if end - start >= 10 * count else (a, b))
    if len(supported) == 1:
        return supported[0]
    if len(windows) == 1:
        return windows[0]
    if windows and left != right:
        return windows[0] if left else windows[-1]
    return None


def fuse_timings(
    targets: Sequence[Target],
    predictions: Mapping[str, Mapping[str, Interval]],
    segments: Sequence[Interval],
    notes: Sequence[Interval] = (),
    *,
    interpolation_segments: Sequence[Interval] | None = None,
):
    """Fuse one ordered vocal stream, returning timings and per-object review evidence."""
    if interpolation_segments is None:
        interpolation_segments = segments
    if not segments:
        return {}, [
            dict(
                line_id=t.line_id,
                object_id=t.id,
                reasons=["no_legal_space"],
                candidates_ms={},
                contributors={},
                final_ms=None,
            )
            for t in targets
        ]
    votes, starts, review = [], [], {}
    last = -10
    for item in targets:
        pairs = {
            name: row[item.id]
            for name, row in predictions.items()
            if item.id in row and 0 <= row[item.id][0] < row[item.id][1]
        }
        votes.append(pairs)
        detail = {
            "line_id": item.line_id,
            "object_id": item.id,
            "candidates_ms": pairs,
            "reasons": [],
            "contributors": {},
        }
        review[item.id] = detail
        if not pairs:
            starts.append(None)
            continue
        ends = []
        for axis, label in enumerate(("start", "end")):
            value, used = consensus({k: p[axis] for k, p in pairs.items()})
            ends.append(value)
            detail["contributors"][label] = used
            if len(used) < len(predictions):
                detail["reasons"].append(
                    label + "_disagreement" if len(used) < len(pairs) else label + "_missing_vote"
                )
        a, b = ends
        if b <= a:
            model, (a, b) = next(iter(pairs.items()))
            detail["contributors"] = {"start": [model], "end": [model]}
            detail["reasons"].append("invalid_interval")
        if a < last + 10:
            a = last + 10
            detail["reasons"].append("start_order")
        last = a
        starts.append((a, b))

    result = {}
    limit = segments[-1][1]
    for item, pair in reversed(list(zip(targets, starts, strict=True))):
        if pair is None:
            continue
        a, b = pair
        cap = next((hi for lo, hi in segments if lo <= a < hi), None)
        if cap is None:
            continue
        end = min(max(b, a + 1), limit, cap)
        if b <= a:
            review[item.id]["reasons"].append("forced_1ms")
        if end != b:
            review[item.id]["reasons"].append("end_constraint")
        if a < end:
            result[item.id] = (a, end)
            limit = a

    def space(i, j, ranges):
        prev = next((result[t.id] for t in reversed(targets[:i]) if t.id in result), None)
        lo = max(prev[0] + 10, prev[1]) if prev else 0
        hi = next((result[t.id][0] for t in targets[j:] if t.id in result), segments[-1][1])
        return [(max(lo, a), min(hi, b)) for a, b in ranges if min(hi, b) > max(lo, a)]

    for i, item in enumerate(targets):
        if item.id in result:
            continue
        windows = space(i, i + 1, segments)
        options = [("candidate_clip", p) for p in votes[i].values()]
        if item.previous:
            options.append(("previous", item.previous))
        for reason, (a, b) in options:
            match = next(
                (
                    (max(x, a), min(y, b))
                    for x, y in windows
                    if max(x, a) + 10 <= min(y, b) and (reason != "previous" or x <= a < b <= y)
                ),
                None,
            )
            if match:
                result[item.id] = match
                review[item.id]["reasons"].append(reason)
                break

    for gap, indices in groupby(range(len(targets)), lambda i: targets[i].id not in result):
        if not gap:
            continue
        block = list(indices)
        i, j = block[0], block[-1] + 1
        left = i > 0 and targets[i - 1].line_id == targets[i].line_id
        right = j < len(targets) and targets[j - 1].line_id == targets[j].line_id
        windows = [
            (a, b) for a, b in space(i, j, interpolation_segments) if b - a >= 10 * len(block)
        ]
        same_line = targets[i].line_id == targets[j - 1].line_id
        window = _window(windows, notes, left, right, len(block)) if same_line and (left or right) else None
        for n, index in enumerate(block):
            key = targets[index].id
            if window:
                a, b = window
                result[key] = (a + (b - a) * n // len(block), a + (b - a) * (n + 1) // len(block))
            review[key]["reasons"].append("interpolated" if window else "no_legal_space")
    return result, [dict(d, final_ms=result.get(k)) for k, d in review.items() if d["reasons"]]
