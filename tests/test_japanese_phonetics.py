from dataclasses import replace
import json

import numpy as np

from lazulite.alignment.japanese.phonetics import (
    decode_window_phonetics, load_emissions_cache, save_emissions_cache,
    score_candidates_in_window, summarize_alignment_phonetics,
)
from lazulite.alignment.japanese.run import decode_japanese, finalize_japanese, JapaneseConfig
from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
from lazulite.audio.concat import ConcatMap, Piece
from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit


def acoustic_fixture():
    probabilities = np.full((10, 4), .01)
    for i, token in enumerate([0, 1, 1, 0, 2, 2, 0, 1, 0, 0]):
        probabilities[i, token] = .97
    return AcousticResult(np.log(probabilities).astype(np.float32), {'a': 1, 'b': 2, '|': 3}, 0,
                          FrameMap(1000, 100, 100),
                          ConcatMap(1000, 1000, (Piece(0, 500, 0, 500), Piece(1500, 2000, 500, 1000))), 2)


def test_source_windows_and_cache_round_trip(tmp_path):
    acoustic = acoustic_fixture()
    assert decode_window_phonetics(acoustic, 0, 2000)['decoded_romaji'] == 'abba'
    assert decode_window_phonetics(acoustic, 500, 1500) == {
        'decoded_romaji': '', 'decoded_peaks': [], 'frame_count': 0, 'covered_ms': 0}
    window = decode_window_phonetics(acoustic, 400, 1800)
    assert window['frame_count'] == 4 and window['covered_ms'] == 400
    assert [p['time_ms'] for p in window['decoded_peaks']] == [400, 1500, 1700]
    # Exact zeros in a real posterior become finite float16 cache entries.
    probabilities = np.exp(acoustic.log_probabilities)
    probabilities[:, 3] = 0
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore'):
        acoustic = replace(acoustic, log_probabilities=np.log(probabilities))
    save_emissions_cache(tmp_path / 'emissions.npz', acoustic)
    cached = load_emissions_cache(tmp_path / 'emissions.npz')
    assert cached.log_probabilities.dtype == np.float16 and np.isfinite(cached.log_probabilities).all()
    assert decode_window_phonetics(cached, 0, 2000)['decoded_romaji'] == 'abba'
    assert cached.mapping == acoustic.mapping


def test_frame_on_crop_seam_uses_later_piece_source_time():
    rate, stride = 16000, 320
    seam = 803 * stride
    later_start = 20 * rate
    tail = 2 * stride
    probabilities = np.tile([.99, .01], (805, 1))
    probabilities[803] = [.01, .99]
    acoustic = AcousticResult(
        np.log(probabilities).astype(np.float32), {'a': 1}, 0,
        FrameMap(rate, stride, 400),
        ConcatMap(rate, seam + tail, (
            Piece(0, seam, 0, seam),
            Piece(later_start, later_start + tail, seam, seam + tail),
        )),
        (later_start + tail) / rate,
    )

    window = decode_window_phonetics(acoustic, 20000, 20020)
    assert window['frame_count'] == 1
    assert window['decoded_romaji'] == 'a'
    assert window['decoded_peaks'][0]['time_ms'] == 20000
    score = score_candidates_in_window(acoustic, 20000, 20020, [{'reading': 'あ'}])[0]
    assert score['chars'][0]['time_ms'] == 20000


def test_summary_confidence_and_candidate_scoring(tmp_path):
    acoustic = acoustic_fixture()
    request = JapaneseAlignmentRequest((JapaneseLine('line', 'ab', (
        JapaneseUnit('u', (0, 2), 'ab', 'latin', 'body'),)),))
    decoded = decode_japanese(acoustic, request, config=JapaneseConfig(hint_mode='off'))
    summary = summarize_alignment_phonetics(acoustic, decoded, finalize_japanese(decoded), padding_ms=0)
    json.dumps(summary, allow_nan=False)
    line = summary['lines'][0]
    assert line['expected_romaji'] == 'ab'
    assert line['range_ms'][0] == 100
    assert line['units'][0]['chars'][0]['top1'] == 'a'
    save_emissions_cache(tmp_path / 'emissions.npz', acoustic)
    scores = score_candidates_in_window(load_emissions_cache(tmp_path / 'emissions.npz'), 0, 500,
        [{'reading': 'ab'}, {'reading': 'aa'}, {'reading': '漢'}, {'reading': 'aaaaaaaaaaaa'}])
    assert scores[0]['total_logp'] > scores[1]['total_logp']
    assert scores[1]['low_chars'][0]['top1'] == 'b'
    assert scores[2]['error'] == 'no_emittable_targets'
    assert 'insufficient frames' in scores[3]['error']
    assert 'error' in score_candidates_in_window(acoustic, 600, 1000, [{'reading': 'a'}])[0]


def test_candidate_kana_and_latin_options():
    acoustic = acoustic_fixture()
    assert score_candidates_in_window(acoustic, 0, 500, [{'reading': 'あ'}])[0]['romaji'] == 'a'
    score = score_candidates_in_window(acoustic, 0, 500, [{'reading': 'a1'}], strip_tone_digits=True)[0]
    assert score['romaji'] == 'a' and 'error' not in score
    assert 'error' in score_candidates_in_window(acoustic, 0, 500, [{'reading': 'あ'}], latin_normalize=False)[0]


def test_free_decode_preserves_word_boundaries():
    acoustic = acoustic_fixture()
    probabilities = np.exp(acoustic.log_probabilities)
    probabilities[3] = [.01, .01, .01, .97]
    acoustic = replace(acoustic, log_probabilities=np.log(probabilities), special_tokens=('|',))
    assert decode_window_phonetics(acoustic, 0, 500)['decoded_romaji'] == 'a|b'
