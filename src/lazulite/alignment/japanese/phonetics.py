"""Read-only CTC evidence on source-audio coordinates; no model inference."""
from dataclasses import asdict, dataclass
import json
from math import ceil
import os
from pathlib import Path
import tempfile

import numpy as np

from lazulite.audio.concat import ConcatMap, Piece
from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit
from .ctc import decode, NoFeasiblePath
from .input import InputOptions, prepare_input
from .stages import FrameMap


@dataclass(frozen=True)
class EmissionsCache:
    log_probabilities: np.ndarray
    vocabulary: dict[str, int]
    blank_id: int
    frames: FrameMap
    mapping: ConcatMap
    original_duration: float
    special_tokens: tuple[str, ...] = ()
    input_unit: str = 'char'
    input_resources: dict | None = None


def save_emissions_cache(path, acoustic):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {key: getattr(acoustic, key) for key in ('vocabulary', 'blank_id', 'original_duration', 'special_tokens', 'input_resources')}
    metadata.update(frames=asdict(acoustic.frames), mapping=asdict(acoustic.mapping), input_unit=acoustic.input_unit)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, log_probabilities=np.clip(acoustic.log_probabilities, -1e4, 0).astype(np.float16),
                                metadata=np.array(json.dumps(metadata)))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_emissions_cache(path):
    with np.load(path, allow_pickle=False) as stored:
        metadata = json.loads(str(stored['metadata']))
        mapping = metadata.pop('mapping')
        mapping['pieces'] = tuple(Piece(**piece) for piece in mapping['pieces'])
        return EmissionsCache(stored['log_probabilities'], metadata['vocabulary'], metadata['blank_id'],
                              FrameMap(**metadata['frames']), ConcatMap(**mapping),
                              metadata['original_duration'], tuple(metadata['special_tokens']),
                              metadata.get('input_unit', 'char'), metadata.get('input_resources'))


def _window(cache, start_ms, end_ms):
    if not np.isfinite([start_ms, end_ms]).all() or not 0 <= start_ms < end_ms:
        raise ValueError('expected a positive source-audio window')
    indices, covered = [], 0.0
    rate = cache.mapping.sample_rate
    start_sample, end_sample = start_ms * rate / 1000, end_ms * rate / 1000
    offset, stride = cache.frames.offset_samples, cache.frames.stride_samples
    for piece in cache.mapping.pieces:
        lo, hi = max(start_sample, piece.source_start), min(end_sample, piece.source_end)
        if hi <= lo:
            continue
        origin = piece.source_start - piece.concat_start + offset
        a = max(0, ceil((lo - origin) / stride))
        if offset < 0 and piece.concat_start == 0 and lo == piece.source_start:
            a = 0
        b = min(len(cache.log_probabilities), ceil((hi - origin) / stride))
        if b > a:
            indices.extend(range(a, b))
            covered += (hi - lo) * 1000 / rate
    return np.asarray(indices, dtype=np.int64), int(round(covered))


def _source_time(cache, frame):
    # A frame exactly on a concatenation seam belongs to the later piece.
    sample = max(0, cache.frames.offset_samples + frame * cache.frames.stride_samples)
    return int(round(cache.mapping.to_source(sample, endpoint='start') * 1000 / cache.mapping.sample_rate))


def _joined(values, input_unit):
    return (' ' if input_unit in ('mora_token', 'kana_phoneme', 'syllable_phoneme') else '').join(filter(None, values))


def _greedy(cache, indices):
    lp = cache.log_probabilities
    inverse = {value: key for key, value in cache.vocabulary.items()}
    peaks, previous, last_frame, last_time = [], None, None, None
    for frame in indices:
        token = int(np.argmax(lp[frame]))
        time_ms = _source_time(cache, int(frame))
        continuous = last_frame is not None and frame == last_frame + 1 and time_ms - last_time <= cache.frames.seconds * 1000 + 1
        prob = float(np.exp(float(lp[frame, token])))
        if token != cache.blank_id and token in inverse and (inverse[token] == '|' or inverse[token] not in cache.special_tokens):
            if previous == token and continuous:
                if prob > peaks[-1]['prob']:
                    peaks[-1].update(prob=prob, time_ms=time_ms)
            else:
                peaks.append({'char': inverse[token], 'prob': prob, 'time_ms': time_ms})
        previous, last_frame, last_time = token, frame, time_ms
    return {'decoded_romaji': _joined((item['char'] for item in peaks), cache.input_unit), 'decoded_peaks': peaks}


def decode_window_phonetics(cache, start_ms, end_ms):
    indices, covered = _window(cache, start_ms, end_ms)
    return {**_greedy(cache, indices), 'frame_count': len(indices), 'covered_ms': covered}


def _characters(cache, tokens, spans, indices=None):
    lp = cache.log_probabilities
    inverse = {value: key for key, value in cache.vocabulary.items()}
    rows = []
    for token, (a, b) in zip(tokens, spans):
        frames = np.arange(a, b) if indices is None else indices[a:b]
        frame = int(frames[np.argmax(lp[frames, token])])
        top = int(np.argmax(lp[frame]))
        rows.append({'char': inverse[token], 'pmax': float(np.exp(float(lp[frame, token]))),
                     'time_ms': _source_time(cache, frame), 'top1': inverse.get(top),
                     'top1_p': float(np.exp(float(lp[frame, top]))), 'top1_is_blank': top == cache.blank_id})
    return rows


def _stats(chars):
    values = [item['pmax'] for item in chars]
    return {'mean_pmax': float(np.mean(values)) if values else None, 'min_pmax': min(values) if values else None}


def summarize_alignment_phonetics(acoustic, decoded, result, *, padding_ms=200):
    rows = []
    by_unit = {unit.unit_id: unit for unit in result.units}
    for number, line in enumerate(decoded.request.lines, 1):
        units, endpoints = [], []
        for unit in line.units:
            a, b = decoded.ranges[unit.unit_id]
            chars = _characters(acoustic, decoded.tokens[a:b], decoded.spans[a:b]) if decoded.spans else []
            units.append({'unit_id': unit.unit_id, 'surface_text': line.text[slice(*unit.source_range)],
                          'reading': unit.reading, 'expected_romaji': decoded.texts[unit.unit_id],
                          'chars': chars, **_stats(chars)})
            timing = by_unit[unit.unit_id].raw_timing
            if timing.start is not None and timing.end is not None:
                endpoints.append((timing.start.time * 1000, timing.end.time * 1000))
        interval = [int(round(min(a for a, b in endpoints))), int(round(max(b for a, b in endpoints)))] if endpoints else None
        free = decode_window_phonetics(acoustic, max(0, interval[0] - padding_ms), interval[1] + padding_ms) if interval else {'decoded_romaji': '', 'decoded_peaks': [], 'frame_count': 0, 'covered_ms': 0}
        rows.append({'line_id': line.line_id, 'line_number': number, 'surface_text': line.text, 'range_ms': interval,
                     'expected_romaji': _joined((decoded.texts[u.unit_id] for u in line.units), acoustic.input_unit),
                     **free, 'units': units, **_stats([char for unit in units for char in unit['chars']])})
    return {'schema_version': 'lazulite-phonetics-v1', 'padding_ms': padding_ms,
            'input_unit': acoustic.input_unit, 'lines': rows}


def score_candidates_in_window(cache, start_ms, end_ms, candidates, *, latin_normalize=True, strip_tone_digits=False):
    if cache.input_unit == 'kana_phoneme':
        raise ValueError('candidate pronunciation scoring is not supported for kana_phoneme (Karatimer NEST) models')
    indices, _ = _window(cache, start_ms, end_ms)
    lp = cache.log_probabilities[indices].astype(np.float32)
    scores = []
    for candidate in candidates:
        reading = candidate['reading']
        row = {'label': candidate.get('label', reading), 'reading': reading}
        if not reading:
            scores.append({**row, 'error': 'no_emittable_targets'})
            continue
        request = JapaneseAlignmentRequest((JapaneseLine('candidate', reading, (
            JapaneseUnit('candidate', (0, len(reading)), reading, 'unknown', 'candidate'),)),))
        prepared = prepare_input(request, cache.vocabulary, cache.blank_id, cache.special_tokens,
                                 InputOptions(latin_normalize, strip_tone_digits),
                                 input_unit=cache.input_unit, resources=getattr(cache, 'input_resources', None))
        row['romaji'] = _joined(prepared['texts'].values(), cache.input_unit)
        if prepared['problems'] and any(problem != 'profile_hold' for problem in prepared['problems'].values()) or not prepared['tokens']:
            scores.append({**row, 'error': 'no_emittable_targets'})
            continue
        try:
            spans, total = decode(lp, prepared['tokens'], cache.blank_id)
        except NoFeasiblePath as exc:
            scores.append({**row, 'error': str(exc)})
            continue
        chars = _characters(cache, prepared['tokens'], spans, indices)
        scores.append({**row, 'total_logp': total, 'avg_logp_per_frame': total / len(lp),
                       **_stats(chars), 'chars': chars,
                       'low_chars': [c for c in chars if c['pmax'] < .05 and c['top1_p'] >= .4 and not c['top1_is_blank']]})
    return scores
