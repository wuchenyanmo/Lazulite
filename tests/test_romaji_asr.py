import numpy as np

from lazulite.alignment.japanese.input import InputOptions, prepare_input
from lazulite.alignment.japanese.phonetics import (
    decode_window_phonetics, load_emissions_cache, save_emissions_cache, score_candidates_in_window,
)
from lazulite.alignment.japanese.stages import AcousticResult, FrameMap
from lazulite.audio.concat import ConcatMap, Piece
from lazulite.models.japanese import JapaneseAlignmentRequest, JapaneseLine, JapaneseUnit

VOCAB = {token: index for index, token in enumerate(
    '<blank> <unk> SOS EOS ka ki ke N cl to a i o t sa si se ra v f u r sh she pe e s'.split())}
SPECIAL = ('<blank>', '<unk>', 'SOS', 'EOS')


def profile(text, options=InputOptions(), vocabulary=VOCAB, unit='mora_token'):
    request = JapaneseAlignmentRequest((JapaneseLine('line', text, (
        JapaneseUnit('unit', (0, len(text)), text, 'unknown', 'body'),
    )),))
    return prepare_input(request, vocabulary, 0, SPECIAL, options, input_unit=unit)


def model_text(value):
    return ' '.join(filter(None, value['texts'].values()))


def test_mora_conversion_digraphs_holds_and_native_tokens():
    assert model_text(profile('カッと、かん')) == 'ka cl to ka N'
    assert model_text(profile('つぁつぃつぇ')) == 't sa t si t se'
    assert model_text(profile('ゕゖ')) == 'ka ke'
    assert model_text(profile('カー')) == 'ka'
    assert not profile('カー')['problems']
    assert profile('〜')['problems'] == {'unit': 'profile_hold'}
    assert model_text(profile('ka N cl', InputOptions(False))) == 'ka N cl'
    assert profile('ka n', InputOptions(False))['unknown_characters'] == {'unit': ['n']}
    assert profile('か', InputOptions(False))['problems'] == {'unit': 'unresolved_reading'}
    assert profile('A', InputOptions(False), {'a':1}, unit='char')['unknown_characters'] == {'unit':['A']}


def test_cmudict_and_unknown_fallback_do_not_insert_sokuon():
    assert model_text(profile('love')) == 'ra v'
    assert model_text(profile('I')) == 'a i'
    assert model_text(profile('patience')) == 'pe i she N s'
    assert model_text(profile('affara')) == 'a f a ra'
    for reading in ('漢字', '한글', 'Ки'):
        result = profile(reading)
        assert result['problems'] and not result['tokens']


def test_mora_cache_preserves_calibrated_source_time_and_native_candidates(tmp_path):
    tokens = ['ka', '<blank>', 'N', 'cl', 'to', '<blank>']
    probs = np.full((len(tokens), len(VOCAB)), .001)
    for i, token in enumerate(tokens):
        probs[i, VOCAB[token]] = 1 - .001 * (len(VOCAB) - 1)
    acoustic = AcousticResult(np.log(probs).astype(np.float32), VOCAB, 0, FrameMap(16000,320,400,-320),
                             ConcatMap(16000, 3200, (Piece(16000,19200,0,3200),)), 1.2,
                             description={'backend':{'input_unit':'mora_token'}},special_tokens=SPECIAL)
    path = tmp_path / 'emissions.npz'
    save_emissions_cache(path, acoustic)
    cache = load_emissions_cache(path)
    window = decode_window_phonetics(cache, 1000, 1100)
    assert window['decoded_romaji'] == 'ka N cl to'
    assert [peak['time_ms'] for peak in window['decoded_peaks']] == [1000, 1020, 1040, 1060]
    scores = score_candidates_in_window(cache, 1000, 1100,
                                       [{'reading':'ka N cl to'}, {'reading':'ka N to'}], latin_normalize=False)
    assert scores[0]['total_logp'] > scores[1]['total_logp']
    assert [char['char'] for char in scores[0]['chars']] == ['ka', 'N', 'cl', 'to']
