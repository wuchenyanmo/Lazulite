import gzip
import json
import pytest
from lazulite.alignment.japanese.backend import describe_model


def make_sustain_weights(*, bias2=-0.5, weight2_sing=0.0):
    w0 = [[0.0] * 36 for _ in range(24)]
    b0 = [0.0] * 24
    if weight2_sing:
        # Row 0 activates on mean of the 8 singing frames (cols 4..11).
        for col in range(4, 12):
            w0[0][col] = 1.0 / 8.0
    w2 = [[weight2_sing] + [0.0] * 23]
    b2 = [bias2]
    return {'0.weight': w0, '0.bias': b0, '2.weight': w2, '2.bias': b2}


def romaji_package(path):
    path.mkdir(exist_ok=True)
    (path / 'english.tsv.gz').write_bytes(gzip.compress(b"love\tL AH V\ndon't\tD OW N T\ni'm\tAY M\nit's\tIH T S\n"))
    (path / 'model.safetensors').write_bytes(b'opaque weights; never loaded for catalog')
    (path / 'alignment-model.json').write_text(json.dumps({
        'type': 'karatimer-romajiasr', 'version': '2.2.1', 'weights': 'model.safetensors',
    }))
    return path


def nest_package(path, *, sustain_weights=None):
    path.mkdir(exist_ok=True)
    (path / 'english.tsv.gz').write_bytes(gzip.compress(b"love\tL AH V\ndon't\tD OW N T\ni'm\tAY M\nit's\tIH T S\n"))
    (path / 'sustain.json').write_text(json.dumps(sustain_weights or make_sustain_weights()))
    (path / 'model.safetensors').write_bytes(b'opaque weights; never loaded for catalog')
    (path / 'alignment-model.json').write_text(json.dumps({
        'type': 'karatimer-nest', 'version': '2.2.1', 'weights': 'model.safetensors',
    }))
    return path


def test_declared_romaji_identity_frame_clock_and_resources_survive_rename(tmp_path):
    path = romaji_package(tmp_path / 'custom name')
    info = describe_model(path)
    assert info['type'] == info['package_id'] == 'karatimer-romajiasr'
    assert info['version'] == '2.2.1'
    assert info['frames'].offset_samples == 0
    assert info['input_unit'] == 'syllable_phoneme' and info['columns'] == 156
    assert info['special_tokens'] == ('<blank>',)
    assert len(info['vocabulary']) == 156
    assert info['vocabulary']['<blank>'] == 0 and info['vocabulary']['AA'] == 117
    assert not info['supports_smart_extend'] and not info['recommended_smart_extend']
    assert {f.name for f in info['files']} == {'english.tsv.gz', 'model.safetensors', 'alignment-model.json'}
    path.rename(tmp_path / 'again')
    assert describe_model(tmp_path / 'again')['name'] == 'Karatimer RomajiASR'


def test_nest_is_independent_and_declared_errors_do_not_fall_through(tmp_path):
    declaration = tmp_path / 'alignment-model.json'
    declaration.write_text(json.dumps({'type': 'karatimer-nest', 'version': '2.2.1', 'weights': 'model.safetensors'}))
    (tmp_path / 'model.safetensors').write_bytes(b'opaque')
    with pytest.raises(ValueError, match='english.tsv.gz'):
        describe_model(tmp_path)
    (tmp_path / 'english.tsv.gz').write_bytes(gzip.compress(b'love\tL AH V\n'))
    with pytest.raises(ValueError, match='sustain.json'):
        describe_model(tmp_path)
    (tmp_path / 'sustain.json').write_text(json.dumps(make_sustain_weights()))
    info = describe_model(tmp_path)
    assert info['version'] == '2.2.1'
    assert len(info['vocabulary']) == info['columns'] == 122
    assert info['vocabulary']['AA'] == 83 and info['input_unit'] == 'kana_phoneme'
    assert (tmp_path / 'sustain.json') in info['files']
    declaration.write_text('{"type":"future-reader"}')
    with pytest.raises(ValueError, match='future-reader'):
        describe_model(tmp_path)


def test_karatimer_rejects_v20_and_invalid_resources(tmp_path):
    romaji = romaji_package(tmp_path / 'romaji')
    (romaji / 'alignment-model.json').write_text(json.dumps({
        'type': 'karatimer-romajiasr', 'version': '2.0', 'weights': 'model.safetensors',
    }))
    with pytest.raises(ValueError, match='2.2.1'):
        describe_model(romaji)

    (romaji / 'alignment-model.json').write_text(json.dumps({
        'type': 'karatimer-romajiasr', 'version': '2.2.1', 'weights': 'model.safetensors',
    }))
    (romaji / 'english.tsv.gz').write_bytes(b'not gzip')
    with pytest.raises(ValueError, match='english.tsv.gz'):
        describe_model(romaji)
    (romaji / 'english.tsv.gz').unlink()
    with pytest.raises(ValueError, match='english.tsv.gz'):
        describe_model(romaji)

    nest = nest_package(tmp_path / 'nest')
    (nest / 'sustain.json').write_text('{bad json')
    with pytest.raises(ValueError):
        describe_model(nest)
    bad_weights = make_sustain_weights()
    bad_weights['0.weight'] = [[0.0] * 35 for _ in range(24)]
    (nest / 'sustain.json').write_text(json.dumps(bad_weights))
    with pytest.raises(ValueError, match='sustain.json'):
        describe_model(nest)


def test_singing_tails_keep_ctc_anchor_and_segment_limits():
    import numpy as np
    from lazulite.alignment.japanese.karatimer_timing import singing_timings
    raw = {'first': (100, 200), 'last': (800, 900)}
    voice = np.zeros((100, 2), np.float32)
    voice[9:16, 0] = .9
    voice[14, 1] = .8
    result = singing_timings(raw, {'first': 'a', 'last': 'b'}, [(90, 250), (700, 1000)], voice, romaji=True)
    assert result['first'] == (90, 250)
    assert result['last'][0] == 780 and 900 <= result['last'][1] <= 1000
    # The next corrected onset caps a short same-line tail.
    result = singing_timings({'a': (100, 200), 'b': (220, 300)}, {'a': 'l', 'b': 'l'}, [(0, 1000)], voice, romaji=True)
    assert result['a'] == (80, 200)
    assert result['a'][1] <= result['b'][0]


def test_mixed_nest_projection_preserves_unemittable_ids(tmp_path):
    from lazulite.alignment.japanese.karatimer_metadata import NEST_VOCAB
    from lazulite.alignment.japanese.input import prepare_input
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit
    resource = tmp_path / 'english.tsv.gz'
    with gzip.open(resource, 'wt') as stream:
        stream.write('love\tL AH V\n')
    readings = ['キャー', 'っ', 'love', '漢字', 'あ']
    request = JapaneseAlignmentRequest((JapaneseLine('l', 'xxxxx', tuple(
        JapaneseUnit(str(i), (i, i + 1), text, 'unknown', 'body') for i, text in enumerate(readings))),))
    value = prepare_input(request, NEST_VOCAB, 0, ('<blank>',), input_unit='kana_phoneme', resources={'english': str(resource)})
    assert set(value['origins'].values()) == {'0', '1', '2', '3', '4'}
    assert value['texts']['0/piece/0'] == 'き ゃ'
    assert value['texts']['0/piece/1'] == 'ー'
    assert value['texts']['1'] == 'っ'
    assert value['texts']['2'] == 'L AH V'
    assert value['ranges']['3'][0] == value['ranges']['3'][1]
    assert value['ranges']['4'][1] - value['ranges']['4'][0] == 1


def test_romaji_v221_projection_kana_digraphs_holds_fallbacks_and_english(tmp_path):
    from lazulite.alignment.japanese.karatimer_metadata import ROMAJI_VOCAB
    from lazulite.alignment.japanese.input import prepare_input
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit

    resource = tmp_path / 'english.tsv.gz'
    with gzip.open(resource, 'wt', encoding='utf-8') as stream:
        stream.write("love\tL AH V\ndon't\tD OW N T\ni'm\tAY M\nit's\tIH T S\n")
    readings = ['キャー', 'ー', 'つぁ', 'てゅ', 'でゅ', 'すぃ', 'ゔぁ', 'ゕゖ', 'ゐゑ', 'love', "don't", "don’t", "I'm", '漢字']
    request = JapaneseAlignmentRequest((JapaneseLine('l', 'x' * len(readings), tuple(
        JapaneseUnit(str(i), (i, i + 1), text, 'unknown', 'body') for i, text in enumerate(readings))),))
    value = prepare_input(
        request, ROMAJI_VOCAB, 0, ('<blank>',),
        input_unit='syllable_phoneme', resources={'english': str(resource)},
    )
    assert value['texts']['0'] == 'kya'
    assert value['texts']['1'] == ''
    assert value['problems']['1'] == 'profile_hold'
    assert [value['texts'][str(i)] for i in range(2, 7)] == ['t sa', 'te yu', 'de yu', 'su i', 'ba']
    assert [value['texts'][f'7/piece/{k}'] for k in range(2)] == ['ka', 'ke']
    assert [value['texts'][f'8/piece/{k}'] for k in range(2)] == ['i', 'e']
    assert value['texts']['9'] == 'L AH V'
    assert value['texts']['10'] == 'D OW N T'
    assert value['texts']['11'] == 'D OW N T'
    assert value['texts']['12'] == 'AY M'
    assert value['problems']['13'] == 'unresolved_reading'
    assert value['unknown_characters']['13'] == ['字', '漢']
    assert value['tokens'][slice(*value['ranges']['10'])] == value['tokens'][slice(*value['ranges']['11'])]

    with pytest.raises(ValueError, match='English pronunciation resource'):
        prepare_input(request, ROMAJI_VOCAB, 0, ('<blank>',), input_unit='syllable_phoneme')


def test_romaji_v221_candidate_phonetic_scoring(tmp_path):
    import numpy as np
    from lazulite.alignment.japanese.karatimer_metadata import ROMAJI_VOCAB
    from lazulite.alignment.japanese.phonetics import (
        decode_window_phonetics, load_emissions_cache, save_emissions_cache, score_candidates_in_window,
    )
    from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
    from lazulite.audio.concat import ConcatMap, Piece

    resource = tmp_path / 'english.tsv.gz'
    with gzip.open(resource, 'wt', encoding='utf-8') as stream:
        stream.write('love\tL AH V\n')
    tokens = ['kya', '<blank>', 'L', 'AH', 'V', '<blank>']
    probs = np.full((len(tokens), 156), .001, dtype=np.float32)
    for i, token in enumerate(tokens):
        probs[i, ROMAJI_VOCAB[token]] = 1 - .001 * 155
    acoustic = AcousticResult(
        np.log(probs), ROMAJI_VOCAB, 0, FrameMap(16000, 320, 400),
        ConcatMap(16000, 1920, (Piece(0, 1920, 0, 1920),)), .12,
        description={'backend': {'input_unit': 'syllable_phoneme'}},
        special_tokens=('<blank>',), input_resources={'english': str(resource)},
    )
    cache_path = tmp_path / 'emissions.npz'
    save_emissions_cache(cache_path, acoustic)
    cache = load_emissions_cache(cache_path)
    assert decode_window_phonetics(cache, 0, 120)['decoded_romaji'] == 'kya L AH V'
    scores = score_candidates_in_window(cache, 0, 120, [{'reading': 'キャlove'}, {'reading': 'あlove'}])
    assert scores[0]['total_logp'] > scores[1]['total_logp']


def test_romaji_ctc_and_singing_head_share_one_encoding(tmp_path):
    import numpy as np
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.models.audio import AudioBuffer
    backend = open_backend(romaji_package(tmp_path))
    assert backend.input_resources == {'english': str(tmp_path / 'english.tsv.gz')}
    calls = []

    def encode(wave):
        calls.append(len(wave[0]))
        count = backend.frames.count(len(wave[0]))
        return SimpleNamespace(last_hidden_state=torch.zeros((1, count, 768)))

    backend._model = SimpleNamespace(
        encoder=encode,
        tokens=torch.nn.Linear(768, 117),
        english=lambda hidden: torch.zeros((1, hidden.shape[2], 40)),
        voice=lambda hidden: torch.zeros((1, hidden.shape[2], 2)),
    )
    backend._torch = torch
    wave = AudioBuffer(np.zeros((1, 400000), np.float32), 16000, 'test')
    lp = backend.emissions(wave)
    assert len(calls) == 2
    assert lp.shape == (backend.frames.count(400000), 156)
    assert backend.timing_evidence['voice'].shape == (len(lp), 2)
    np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1, atol=1e-5)
    backend.close()
    assert backend._model is None and backend.timing_evidence is None


def test_romaji_v221_cpu_load_matches_upstream_layout(tmp_path, monkeypatch):
    import numpy as np
    torch = pytest.importorskip('torch')
    safetensors_torch = pytest.importorskip('safetensors.torch')
    transformers = pytest.importorskip('transformers')
    HubertConfig, HubertModel = transformers.HubertConfig, transformers.HubertModel
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.alignment.japanese.karatimer_network import english_head, voice_head
    from lazulite.models.audio import AudioBuffer

    path = romaji_package(tmp_path)
    shared = dict(
        vocab_size=32, mask_time_prob=0.0, mask_feature_prob=0.0,
        hidden_dropout=0.0, attention_dropout=0.0, feat_proj_dropout=0.0,
        final_dropout=0.0, layerdrop=0.0,
    )
    ref = torch.nn.Module()
    ref.encoder = HubertModel(HubertConfig(**shared))
    for layer in ref.encoder.encoder.layers:
        layer.attention.k_proj.register_parameter('bias', None)
        layer.attention.v_proj.register_parameter('bias', None)
    ref.tokens = torch.nn.Linear(768, 117)
    ref.voice = voice_head(768)
    ref.english = english_head(768)
    state = {k: v.bfloat16() for k, v in ref.state_dict().items() if k != 'encoder.masked_spec_embed'}
    monkeypatch.setattr(safetensors_torch, 'load_file', lambda *_: state)

    backend = open_backend(path, 'cpu')
    try:
        lp = backend.emissions(AudioBuffer(np.zeros((1, 16000), np.float32), 16000, 'test'))
        assert lp.shape == (49, 156) and np.isfinite(lp).all()
        assert backend.timing_evidence['voice'].shape == (49, 2)
        assert all(p.dtype == torch.float32 for p in backend._model.parameters())
        assert all(
            layer.attention.k_proj.bias is None and layer.attention.v_proj.bias is None
            for layer in backend._model.encoder.encoder.layers
        )
    finally:
        backend.close()


def test_nest_stitch_averages_overlapping_final_windows(tmp_path):
    import numpy as np
    torch = pytest.importorskip('torch')
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.models.audio import AudioBuffer
    nest_package(tmp_path)
    backend = open_backend(tmp_path)
    assert backend.input_resources == {
        'english': str(tmp_path / 'english.tsv.gz'),
        'sustain': str(tmp_path / 'sustain.json'),
    }
    assert backend.description['sustain'] == str(tmp_path / 'sustain.json')

    class Reader:
        def __call__(self, clips, device, dtype):
            n = round(len(clips[0]) / 320)
            k = torch.zeros((1, n, 83)).log_softmax(-1)
            e = torch.zeros((1, n, 40)).log_softmax(-1)
            v = torch.ones((1, n, 2)) * .6
            vowel = torch.ones((1, n, 8)) / 8
            return k, e, v, vowel

    backend._model = Reader()
    result = backend.emissions(AudioBuffer(np.zeros((1, 16 * 16000), np.float32), 16000, 'test'))
    assert result.shape == (800, 122)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(backend.timing_evidence['voice'], .6, atol=1e-6)
    backend.close()


def test_nest_cpu_load_converts_released_bfloat16_weights(tmp_path, monkeypatch):
    import numpy as np
    torch = pytest.importorskip('torch')
    pytest.importorskip('torchaudio')
    safetensors_torch = pytest.importorskip('safetensors.torch')
    from lazulite.alignment.japanese import karatimer_network
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.models.audio import AudioBuffer
    nest_package(tmp_path)

    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Conv1d(1, 1, 1)

        def forward(self, clips, device, dtype):
            value = self.encoder(torch.from_numpy(clips[0]).to(device)[None, None, :])
            n = len(clips[0]) // 320
            return (
                value.mean().expand(1, n, 83),
                value.mean().expand(1, n, 40),
                value.mean().expand(1, n, 2),
                value.mean().expand(1, n, 8),
            )

    checkpoint = Reader().bfloat16().state_dict()
    monkeypatch.setattr(karatimer_network, 'MainReader', Reader)
    monkeypatch.setattr(karatimer_network, 'relative_positions', lambda: torch.zeros(1))
    monkeypatch.setattr(safetensors_torch, 'load_file', lambda path: checkpoint)
    backend = open_backend(tmp_path, 'cpu')
    try:
        lp = backend.emissions(AudioBuffer(np.zeros((1, 16000), np.float32), 16000, 'test'))
        assert lp.shape == (50, 122) and np.isfinite(lp).all()
        assert all(p.dtype == torch.float32 for p in backend._model.parameters())
        assert hasattr(backend._model, 'mel')
        assert 'mel' not in backend._model.state_dict()
        assert 'encoder.positions' not in backend._model.state_dict()
    finally:
        backend.close()


def test_nest_main_reader_v221_buffers_and_subsample_layout():
    torch = pytest.importorskip('torch')
    from lazulite.alignment.japanese.karatimer_network import MainReader

    reader = MainReader()
    assert reader.encoder.subsample[2].bias is None
    assert reader.encoder.subsample[5].bias is None
    assert reader.voice.output.out_features == 2
    assert 'mel' not in reader.state_dict()
    reader.register_buffer('mel', torch.ones(80, 257), persistent=False)
    features, valid = reader.features([torch.zeros(1600, dtype=torch.float32).numpy()], torch.device('cpu'))
    assert features.ndim == 3 and valid.shape[1] == features.shape[1]


def test_sustain_timings_extends_and_respects_bounds_and_errors(tmp_path):
    import numpy as np
    from lazulite.alignment.japanese.karatimer_timing import sustain_timings

    sustain = tmp_path / 'sustain.json'
    # Activates when mean singing over 8-frame window > 0.5 (since bias2=-0.5 and SiLU(x) > 0.5 for x > 0.805).
    sustain.write_text(json.dumps(make_sustain_weights(bias2=-0.5, weight2_sing=1.0)))
    voice = np.zeros((100, 2), np.float32)
    voice[5:16, 0] = 1.0  # 100 ms .. 320 ms
    vowels = np.zeros((100, 8), np.float32)

    out = sustain_timings(
        {'u0': (100, 160), 'u1': (600, 640)},
        [(90, 500), (600, 800)],
        voice, vowels, {'u0': 'あ', 'u1': 'L AH V'},
        str(sustain), duration_ms=2000.0,
    )
    assert out['u0'][0] == 90
    assert 200 <= out['u0'][1] <= 500
    assert out['u1'] == (600, 640)

    with pytest.raises(ValueError, match='sustain.json'):
        sustain_timings({'u0': (100, 160)}, [(0, 500)], voice, vowels, {'u0': 'あ'}, str(tmp_path / 'missing.json'))

    bad = tmp_path / 'bad.json'
    bad.write_text('{"0.weight": []}')
    with pytest.raises(ValueError, match='sustain.json'):
        sustain_timings({'u0': (100, 160)}, [(0, 500)], voice, vowels, {'u0': 'あ'}, str(bad))


def test_native_tail_survives_stage_files_and_preserves_ctc_trace(tmp_path):
    import numpy as np
    from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
    from lazulite.audio.concat import ConcatMap, Piece
    from lazulite.alignment.japanese.run import decode_japanese, finalize_japanese, JapaneseConfig
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit
    from lazulite.exchange import write_acoustic, read_acoustic, write_decode, read_decode
    probs = np.tile([.99, .01], (9, 1)).astype(np.float32)
    probs[5] = [.01, .99]
    evidence = {'voice': np.ones((9, 2), np.float32) * .8}
    acoustic = AcousticResult(np.log(probs), {'<blank>': 0, 'a': 1}, 0, FrameMap(16000, 320, 400),
                              ConcatMap(16000, 3200, (Piece(0, 3200, 0, 3200),)), .2,
                              description={'backend': {'adapter': 'karatimer-romajiasr', 'input_unit': 'syllable_phoneme'}},
                              timing_evidence=evidence, timing_segments=((0., .2),))
    req = JapaneseAlignmentRequest((JapaneseLine('line', 'a', (JapaneseUnit('unit', (0, 1), 'a', 'unknown', 'body'),)),))
    config = JapaneseConfig(hint_mode='off', latin_normalize=False)
    decoded = decode_japanese(acoustic, req, config=config)
    result = finalize_japanese(decoded)
    unit = result.units[0]
    assert unit.raw_timing.start.time == .1 and unit.proposed_timing.start.time == .08
    assert unit.proposed_timing.end.time <= .2
    write_acoustic(tmp_path / 'acoustic.npz', acoustic)
    assert finalize_japanese(decode_japanese(read_acoustic(tmp_path / 'acoustic.npz'), req, config=config)) == result
    write_decode(tmp_path / 'decoded.json', decoded)
    assert finalize_japanese(read_decode(tmp_path / 'decoded.json')) == result


def test_nest_sustain_survives_stage_files(tmp_path):
    import numpy as np
    from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
    from lazulite.audio.concat import ConcatMap, Piece
    from lazulite.alignment.japanese.run import decode_japanese, finalize_japanese, JapaneseConfig
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit
    from lazulite.exchange import write_acoustic, read_acoustic, write_decode, read_decode

    sustain = tmp_path / 'sustain.json'
    sustain.write_text(json.dumps(make_sustain_weights(bias2=-0.5, weight2_sing=1.0)))
    probs = np.tile([.99, .01], (20, 1)).astype(np.float32)
    probs[5] = [.01, .99]
    evidence = {
        'voice': np.ones((20, 2), np.float32) * .95,
        'vowels': np.zeros((20, 8), np.float32),
        'kana': np.log(probs),
        'english': np.zeros((20, 40), np.float32),
    }
    acoustic = AcousticResult(
        np.log(probs), {'<blank>': 0, 'あ': 1}, 0, FrameMap(16000, 320, 320),
        ConcatMap(16000, 6400, (Piece(0, 6400, 0, 6400),)), .4,
        description={'backend': {'adapter': 'karatimer-nest', 'input_unit': 'kana_phoneme', 'sustain': str(sustain)}},
        timing_evidence=evidence, timing_segments=((0., .4),),
    )
    req = JapaneseAlignmentRequest((JapaneseLine('line', 'あ', (JapaneseUnit('unit', (0, 1), 'あ', 'unknown', 'body'),)),))
    config = JapaneseConfig(hint_mode='off', latin_normalize=False)
    decoded = decode_japanese(acoustic, req, config=config)
    result = finalize_japanese(decoded)
    unit = result.units[0]
    assert unit.raw_timing.start.time == .1 and unit.proposed_timing.start.time == .09
    assert unit.proposed_timing.end.time == .4
    write_acoustic(tmp_path / 'acoustic.npz', acoustic)
    assert finalize_japanese(decode_japanese(read_acoustic(tmp_path / 'acoustic.npz'), req, config=config)) == result
    write_decode(tmp_path / 'decoded.json', decoded)
    assert finalize_japanese(read_decode(tmp_path / 'decoded.json')) == result


def test_start_correction_keeps_adjacent_first_tokens_disjoint():
    import numpy as np
    from lazulite.alignment.japanese.karatimer_timing import singing_timings
    axis = singing_timings({'a': (0, 20), 'b': (20, 40)}, {'a': 'line', 'b': 'line'}, [(0, 100)], np.ones((5, 2), np.float32) * .8, romaji=True)
    assert axis['a'][0] == 0 and axis['b'][0] == 10
    assert axis['a'][0] < axis['a'][1] <= axis['b'][0] < axis['b'][1]


def test_nest_english_contractions_keep_straight_and_curly_apostrophes(tmp_path):
    from lazulite.alignment.japanese.karatimer_metadata import NEST_VOCAB
    from lazulite.alignment.japanese.input import prepare_input
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit
    resource = tmp_path / 'english.tsv.gz'
    with gzip.open(resource, 'wt', encoding='utf-8') as stream:
        stream.write("don't\tD OW N T\ni'm\tAY M\nit's\tIH T S\n")
    readings = ["don't", "don’t", "I'm", "it's"]
    request = JapaneseAlignmentRequest((JapaneseLine('l', 'line', tuple(
        JapaneseUnit(str(i), (i, i + 1), text, 'unknown', 'body') for i, text in enumerate(readings))),))
    value = prepare_input(request, NEST_VOCAB, 0, ('<blank>',), input_unit='kana_phoneme',
                          resources={'english': str(resource)})
    assert value['problems'] == {}
    assert set(value['origins']) == {'0', '1', '2', '3'}
    assert value['texts'] == {'0': 'D OW N T', '1': 'D OW N T', '2': 'AY M', '3': 'IH T S'}
    r0, r1 = value['ranges']['0'], value['ranges']['1']
    assert value['tokens'][slice(*r0)] == value['tokens'][slice(*r1)]


def test_karatimer_rejects_zero_byte_weights(tmp_path):
    romaji = romaji_package(tmp_path / 'romaji')
    (romaji / 'model.safetensors').write_bytes(b'')
    with pytest.raises(ValueError, match=r'karatimer-romajiasr.*model\.safetensors'):
        describe_model(romaji)

    nest = nest_package(tmp_path / 'nest')
    (nest / 'model.safetensors').write_bytes(b'')
    with pytest.raises(ValueError, match=r'karatimer-nest.*model\.safetensors'):
        describe_model(nest)


def test_karatimer_short_and_empty_audio_early_return_without_loading_weights(tmp_path, monkeypatch):
    import numpy as np
    from lazulite.alignment.japanese.backend import open_backend
    from lazulite.models.audio import AudioBuffer

    romaji = open_backend(romaji_package(tmp_path / 'romaji'))
    monkeypatch.setattr(romaji, '_load_model', lambda *_: (_ for _ in ()).throw(AssertionError('loaded romaji weights')))
    for n in (0, 399):
        lp = romaji.emissions(AudioBuffer(np.zeros((1, n), np.float32), 16000, 'short'))
        assert lp.shape == (0, 156) and lp.dtype == np.float32
        assert romaji.timing_evidence['voice'].shape == (0, 2)
        assert romaji._model is None

    nest_dir = nest_package(tmp_path / 'nest')
    nest = open_backend(nest_dir)
    monkeypatch.setattr(nest, '_load_model', lambda *_: (_ for _ in ()).throw(AssertionError('loaded nest weights')))
    for n in (0, 319):
        lp = nest.emissions(AudioBuffer(np.zeros((1, n), np.float32), 16000, 'short'))
        assert lp.shape == (0, 122) and lp.dtype == np.float32
        assert {k: v.shape for k, v in nest.timing_evidence.items()} == {
            'voice': (0, 2), 'vowels': (0, 8), 'kana': (0, 83), 'english': (0, 40)}
        assert nest._model is None


def test_nest_rejects_candidate_phonetic_scoring():
    import numpy as np
    from lazulite.alignment.japanese.karatimer_metadata import NEST_VOCAB
    from lazulite.alignment.japanese.phonetics import score_candidates_in_window
    from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
    from lazulite.audio.concat import ConcatMap, Piece
    probs = np.full((5, 122), 1 / 122, dtype=np.float32)
    acoustic = AcousticResult(
        np.log(probs), NEST_VOCAB, 0, FrameMap(16000, 320, 320),
        ConcatMap(16000, 1600, (Piece(0, 1600, 0, 1600),)), .1,
        description={'backend': {'adapter': 'karatimer-nest', 'input_unit': 'kana_phoneme'}},
    )
    with pytest.raises(ValueError, match='kana_phoneme'):
        score_candidates_in_window(acoustic, 0, 100, [{'reading': 'あ'}])


def test_singing_timings_nest_english_keeps_monotonic_bounds_and_segment_cap():
    import numpy as np
    from lazulite.alignment.japanese.karatimer_timing import singing_timings
    voice = np.zeros((30, 2), np.float32)
    vowels = np.zeros((30, 8), np.float32)
    result = singing_timings(
        {'a': (110, 150), 'b': (110, 220)},
        {'a': 'l', 'b': 'l'},
        [(110, 200), (500, 600)],
        voice,
        vowels=vowels,
        texts={'a': 'AY M', 'b': 'IH T S'},
    )
    assert result['a'][0] == 110
    assert result['b'][0] == 120
    assert result['b'][1] <= 200

    empty_seg = singing_timings({'u': (100, 160)}, {'u': 'l'}, [], voice, romaji=True)
    assert 100 <= empty_seg['u'][0] < empty_seg['u'][1] <= 600


def test_romaji_completion_units_do_not_enter_singing_head():
    import numpy as np
    from lazulite.alignment.japanese.karatimer_timing import native_object_timings
    from lazulite.alignment.japanese.run import JapaneseConfig, decode_japanese, finalize_japanese
    from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
    from lazulite.audio.concat import ConcatMap, Piece
    from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit

    probs = np.tile([.98, .01, .01], (20, 1)).astype(np.float32)
    probs[5] = [.01, .98, .01]
    probs[15] = [.01, .01, .98]
    evidence = {'voice': np.ones((20, 2), np.float32) * .8}
    acoustic = AcousticResult(
        np.log(probs), {'<blank>': 0, 'a': 1, 'i': 2}, 0, FrameMap(16000, 320, 400),
        ConcatMap(16000, 6400, (Piece(0, 6400, 0, 6400),)), .4,
        description={'backend': {'adapter': 'karatimer-romajiasr', 'input_unit': 'syllable_phoneme'}},
        timing_evidence=evidence, timing_segments=((0., .4),),
    )
    request = JapaneseAlignmentRequest((JapaneseLine('line', 'a漢i', (
        JapaneseUnit('u0', (0, 1), 'a', 'unknown', 'body'),
        JapaneseUnit('u1', (1, 2), '漢', 'unknown', 'body'),
        JapaneseUnit('u2', (2, 3), 'i', 'unknown', 'body'),
    )),))
    decoded = decode_japanese(acoustic, request, config=JapaneseConfig(hint_mode='off', latin_normalize=False))
    result = finalize_japanese(decoded, completion=True)
    u0, u1, u2 = result.units
    assert u0.proposed_timing.start.source == 'model_singing_head'
    assert u2.proposed_timing.start.source == 'model_singing_head'
    assert u1.raw_timing.start is None and u1.raw_timing.end is None
    assert u1.proposed_timing.start.source == 'interpolated'
    assert u1.proposed_timing.end.source == 'interpolated'

    direct = native_object_timings(
        {'u0': {'start': {'time': .1}, 'end': {'time': .12}},
         'u1': {'start': {'time': .2, 'source': 'interpolated'}, 'end': {'time': .28, 'source': 'interpolated'}}},
        [{'object_id': 'u0', 'unit_id': 'u0', 'line_id': 'line'},
         {'object_id': 'u1', 'unit_id': 'u1', 'line_id': 'line'}],
        decoded, result, segments=[type('Seg', (), {'core_start': 0., 'core_end': .4})()],
    )
    assert set(direct) == {'u0'}
