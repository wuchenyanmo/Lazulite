"""Native singing-head tails on the original audio clock, separate from CTC evidence."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

VOWELS = {c: i for i, row in enumerate(("", "あかさたなはまやらわがざだばぱぁゃ", "いきしちにひみりぎじぢびぴぃ",
          "うくすつぬふむゆるぐずづぶぷぅゅ", "えけせてねへめれげぜでべぺぇ", "おこそとのほもよろをごぞどぼぽぉょ", "ん", "っ")) for c in row}


def original_evidence(decoded):
    evidence = decoded.timing_evidence
    count = int(round(decoded.original_duration * 50))
    result = {key: np.zeros((count, value.shape[1]), np.float32) for key, value in evidence.items()}
    for piece in decoded.mapping.pieces:
        a = round(piece.source_start / 320)
        b = min(count, round(piece.source_end / 320))
        indexes = np.arange(a, b) + round((piece.concat_start - piece.source_start) / 320)
        for key, value in evidence.items():
            if len(value):
                result[key][a:b] = value[np.clip(indexes, 0, len(value) - 1)]
    return result


def singing_timings(raw, line_ids, segments, voice, *, romaji=False, vowels=None, texts=None):
    """Milliseconds in/out; corrected starts never alter the original CTC tail anchor."""
    rows = list(raw)
    corrected = {}
    previous_start = -10
    for key, (a, b) in raw.items():
        lower = next((lo for lo, hi in segments if lo <= a < hi), a)
        english = texts is not None and bool(texts[key]) and texts[key].split()[-1].isascii()
        start = max(previous_start + 10, lower, a - (20 if romaji else 0 if english else 10))
        previous_start = start
        corrected[key] = (start,
                          b if romaji or english else max(a + 1, b - 10))
    active, ending = voice.T
    result, previous_vowel = {}, 1
    end_limit = segments[-1][1] if segments else len(voice) * 20
    for i, key in enumerate(rows):
        a, b = corrected[key]
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        follow = corrected[nxt][0] if nxt else end_limit
        same = nxt is not None and line_ids[nxt] == line_ids[key]
        cap = min(follow, next((hi for lo, hi in segments if lo <= a < hi), end_limit))
        english, vowel = False, 0
        if vowels is not None:
            text = (texts or {})[key]
            symbols = text.split()
            english = bool(symbols) and symbols[-1].isascii()
            if symbols:
                char = symbols[-1]
                vowel = previous_vowel if char == 'ー' else VOWELS.get(char, 0)
                if vowel > 0:
                    previous_vowel = vowel
        close = b
        if same and follow - b <= 220:
            close = follow
        elif cap > b:
            first = round(b / 20)
            limit = min(len(active), round(follow / 20))
            stop = min(limit, first + 400)
            threshold = .55 if same else .65
            local = active[max(0, first - 1):max(first + 1, min(stop, first + 5))]
            level = float(local.max()) if first < len(active) and len(local) else .5
            if level < threshold:
                threshold = max(.15, .65 * level)
            last, dip = first, 0
            for frame in range(first, stop):
                signal = active[frame]
                if vowels is not None and not english and vowel > 0:
                    sounding = 1 - vowels[frame, 0]
                    match = vowels[frame, vowel] / max(1e-4, float(sounding))
                    signal = .75 * signal + .25 * sounding * (.4 + .6 * match)
                if signal >= threshold:
                    last, dip = frame + 1, 0
                else:
                    dip += 1
                    if dip == 3:
                        break
            if dip < 3 and stop == limit and same:
                close = follow
            else:
                if last > first:
                    lo, hi = max(first, last - 3), min(stop, last + 4)
                    if hi > lo:
                        peak = lo + int(np.argmax(ending[lo:hi]))
                        if ending[peak] >= .35:
                            last = peak + 1
                close = last * 20 + (10 if english else 20)
        end = min(cap, max(b, close))
        if a < end:
            result[key] = (a, end)
    return result


@lru_cache(maxsize=8)
def _sustain_weights(path_str, mtime_ns, size):
    try:
        weights = json.loads(Path(path_str).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'karatimer-nest: failed to read sustain.json: {path_str}') from exc
    if not isinstance(weights, dict):
        raise ValueError('karatimer-nest: sustain.json must contain a JSON object')
    expected = {'0.weight': (24, 36), '0.bias': (24,), '2.weight': (1, 24), '2.bias': (1,)}
    arrays = {}
    for key, shape in expected.items():
        if key not in weights:
            raise ValueError(f'karatimer-nest: sustain.json missing tensor {key}')
        try:
            arr = np.asarray(weights[key], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'karatimer-nest: sustain.json invalid tensor {key}') from exc
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f'karatimer-nest: sustain.json invalid tensor {key}')
        arrays[key] = arr
    return arrays['0.weight'].T, arrays['0.bias'], arrays['2.weight'].T, arrays['2.bias']


def _load_sustain(sustain_path):
    if not sustain_path:
        raise ValueError('karatimer-nest: sustain.json path is required')
    path = Path(sustain_path)
    try:
        state = path.stat()
    except OSError as exc:
        raise ValueError(f'karatimer-nest: missing sustain.json: {sustain_path}') from exc
    if not path.is_file():
        raise ValueError(f'karatimer-nest: missing sustain.json: {sustain_path}')
    return _sustain_weights(str(path), state.st_mtime_ns, state.st_size)


def sustain_timings(raw, segments, voice, vowels, texts, sustain_path, *, duration_ms=None):
    """Apply NEST sustain.json MLP in pure NumPy over unit raw CTC spans."""
    rows = list(raw)
    if not rows or len(voice) == 0:
        return {}
    w0_t, b0, w2_t, b2 = _load_sustain(sustain_path)
    total_ms = float(len(voice) * 20 if duration_ms is None else duration_ms)
    end_limit = float(segments[-1][1]) if segments else total_ms
    starts = np.zeros(len(rows), dtype=np.float64)
    ends = np.zeros(len(rows), dtype=np.float64)
    is_en = np.zeros(len(rows), dtype=np.float32)
    vowel_ids = np.zeros(len(rows), dtype=np.int64)
    caps = np.zeros(len(rows), dtype=np.float64)
    prev_start = -10.0
    prev_vowel = 1

    for i, key in enumerate(rows):
        a, b = raw[key]
        lower = next((lo for lo, hi in segments if lo <= a < hi), a)
        upper = next((hi for lo, hi in segments if lo <= a < hi), end_limit)
        symbols = (texts or {}).get(key, '').split()
        en = bool(symbols) and symbols[-1].isascii()
        s = max(prev_start + 10.0, float(lower), float(a - (0 if en else 10)))
        prev_start = s
        e = float(b if en else max(s + 1.0, b - 10))
        starts[i] = s
        ends[i] = e
        is_en[i] = 1.0 if en else 0.0
        caps[i] = float(upper)
        if not en and symbols:
            ch = symbols[-1]
            v = prev_vowel if ch == 'ー' else VOWELS.get(ch, 0)
            if v > 0:
                prev_vowel = v
            vowel_ids[i] = v

    following = np.minimum(np.r_[starts[1:], total_ms], caps)
    earliest = np.minimum(following, np.maximum(ends, starts + 10.0))
    counts = np.ceil(np.maximum(0.0, np.minimum(following - earliest, 8000.0)) / 20.0).astype(int)
    owner = np.repeat(np.arange(len(rows)), counts)
    if len(owner) > 0:
        step = np.arange(len(owner)) - (counts.cumsum() - counts)[owner]
        left = earliest[owner] + step * 20.0
        right = np.minimum(left + 20.0, following[owner])
        middle = (left + right) / 2.0
        singing, ending = voice[:, 0], voice[:, 1]
        frames = (np.rint(middle / 20.0).astype(int)[:, None] + np.arange(-4, 4)).clip(0, len(singing) - 1)
        vowel = vowel_ids[owner, None]
        inputs = np.column_stack((
            is_en[owner],
            np.exp((starts[owner] - middle) / 200.0),
            np.exp((earliest[owner] - middle) / 100.0),
            np.exp((middle - following[owner]) / 100.0),
            singing[frames],
            ending[frames],
            1.0 - vowels[frames, 0],
            vowels[frames, vowel] * (vowel > 0),
        )).astype(np.float32)
        hidden = (inputs @ w0_t + b0).astype(np.float64)
        hidden = (hidden / (1.0 + np.exp(-np.clip(hidden, -80.0, 80.0)))).astype(np.float32)
        sustained = (hidden @ w2_t + b2).squeeze(1) > 0.0
        failed = np.flatnonzero(~sustained)
        stop = np.full(len(rows), len(owner))
        np.minimum.at(stop, owner[failed], failed)
        kept = np.arange(len(owner)) < stop[owner]
        np.maximum.at(earliest, owner[kept], right[kept])

    result = {}
    for i, key in enumerate(rows):
        a_ms, b_ms = round(float(starts[i])), round(float(earliest[i]))
        if a_ms < b_ms:
            result[key] = (a_ms, b_ms)
    return result


def native_object_timings(timings, mapping, decoded, result, *, segments):
    """RomajiASR extends editor objects; NEST extends native units before their envelope."""
    kind = decoded.execution['backend']['adapter']
    if not kind.startswith('karatimer-'):
        return timings
    evidence = original_evidence(decoded)
    segments = [(round(s.core_start * 1000), round(s.core_end * 1000)) for s in segments]
    raw_units = {u.unit_id: (round(u.raw_timing.start.time * 1000), round(u.raw_timing.end.time * 1000))
                 for u in result.units if u.raw_timing.start and u.raw_timing.end and not u.crosses_removed_gap}
    if kind == 'karatimer-nest':
        backend_info = decoded.execution['backend']
        sustain_path = backend_info.get('sustain')
        if sustain_path is None and 'model_path' in backend_info:
            sustain_path = str(Path(backend_info['model_path']) / 'sustain.json')
        intervals = sustain_timings(
            raw_units, segments, evidence['voice'], evidence['vowels'], decoded.texts,
            sustain_path, duration_ms=decoded.original_duration * 1000.0,
        )
        corrected = {}
        for item in mapping:
            if item['unit_id'] in intervals:
                a, b = intervals[item['unit_id']]
                old = corrected.get(item['object_id'], (a, b))
                corrected[item['object_id']] = (min(a, old[0]), max(b, old[1]))
    else:
        raw, lines = {}, {}
        for item in mapping:
            uid = item['unit_id']
            key = item['object_id']
            if uid in raw_units and key in timings and timings[key]['start'] and timings[key]['end']:
                a, b = raw_units[uid]
                old = raw.get(key, (a, b))
                raw[key] = (min(a, old[0]), max(b, old[1]))
                lines[key] = item['line_id']
        corrected = singing_timings(raw, lines, segments, evidence['voice'], romaji=True)
    return {key: {'start': {'time': a / 1000, 'source': 'model_singing_head'},
                  'end': {'time': b / 1000, 'source': 'model_singing_head'}} for key, (a, b) in corrected.items()}


def finalize_native_units(decoded, units):
    """Expose native candidates in proposed timings while retaining raw CTC traces."""
    from dataclasses import replace
    from types import SimpleNamespace
    from lazulite.models.japanese import Timing, Endpoint
    groups = {u.unit_id: u.input_group or u.unit_id for l in decoded.request.lines for u in l.units}
    mapping = [{'object_id': groups[u.unit_id], 'unit_id': u.unit_id, 'line_id': u.line_id} for u in units]
    timing = {}
    members = {}
    raw_ids = set()
    for u in units:
        if u.raw_timing.start is None or u.raw_timing.end is None or u.crosses_removed_gap:
            continue
        raw_ids.add(u.unit_id)
        key = groups[u.unit_id]
        members.setdefault(key, []).append(u.unit_id)
        a, b = u.raw_timing.start.time, u.raw_timing.end.time
        old = timing.get(key)
        timing[key] = {'start': {'time': min(a, old['start']['time']) if old else a},
                       'end': {'time': max(b, old['end']['time']) if old else b}}
    result = native_object_timings(timing, mapping, decoded, SimpleNamespace(units=units),
                                  segments=[SimpleNamespace(core_start=a,core_end=b) for a,b in decoded.timing_segments])
    output = []
    for u in units:
        if u.unit_id not in raw_ids:
            output.append(u)
            continue
        key = groups[u.unit_id]
        if key not in result or u.unit_id not in members.get(key, ()):
            output.append(replace(u, proposed_timing=Timing()))
            continue
        a, b = (result[key][side]['time'] for side in ('start','end'))
        first, last = members[key][0], members[key][-1]
        start = a if u.unit_id == first else max(a, min(b - .001, u.raw_timing.start.time))
        end = b if u.unit_id == last else min(b, max(a + .001, u.raw_timing.end.time))
        start = min(start, end - .001)
        output.append(replace(u, proposed_timing=Timing(Endpoint(start,'model_singing_head',(key,)),Endpoint(end,'model_singing_head',(key,)))))
    return tuple(output)
