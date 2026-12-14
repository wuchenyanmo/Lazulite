"""Data-only declarations for independently installed Karatimer v2.2.1 readers."""
import math
from .stages import FrameMap

KANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎー"
KANA_ROMAJI = dict(zip(KANA, [
    "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko", "sa", "shi", "su", "se", "so", "ta", "chi",
    "tsu", "te", "to", "na", "ni", "nu", "ne", "no", "ha", "hi", "fu", "he", "ho", "ma", "mi", "mu", "me",
    "mo", "ya", "yu", "yo", "ra", "ri", "ru", "re", "ro", "wa", "o", "n", "ga", "gi", "gu", "ge", "go",
    "za", "ji", "zu", "ze", "zo", "da", "ji", "zu", "de", "do", "ba", "bi", "bu", "be", "bo", "pa", "pi",
    "pu", "pe", "po", "a", "i", "u", "e", "o", "t", "ya", "yu", "yo", "wa", "-",
], strict=True))
DIGRAPHS = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho", "しぇ": "she", "じゃ": "ja", "じゅ": "ju",
    "じょ": "jo", "じぇ": "je", "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "ちぇ": "che",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo", "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo", "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo", "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "てぃ": "ti", "でぃ": "di",
    "とぅ": "tu", "どぅ": "du", "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
}
SYLLABLES = tuple(dict.fromkeys([r for r in KANA_ROMAJI.values() if r != "-"] + list(DIGRAPHS.values())))
PHONEMES = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
NEST_VOCAB = {'<blank>': 0, **{c: i for i, c in enumerate(KANA, 1)},
              **{p: i for i, p in enumerate(PHONEMES, 83)}}
ROMAJI_VOCAB = {'<blank>': 0, **{s: i for i, s in enumerate(SYLLABLES, 1)},
                **{p: i for i, p in enumerate(PHONEMES, len(SYLLABLES) + 1)}}

_SUSTAIN_SHAPES = {
    '0.weight': (24, 36),
    '0.bias': (24,),
    '2.weight': (1, 24),
    '2.bias': (1,),
}


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_sustain_json(sustain_path, _object_file):
    weights = _object_file(sustain_path)
    for key, shape in _SUSTAIN_SHAPES.items():
        value = weights.get(key)
        if len(shape) == 1:
            valid = isinstance(value, list) and len(value) == shape[0] and all(_is_finite_number(x) for x in value)
        else:
            valid = (isinstance(value, list) and len(value) == shape[0]
                     and all(isinstance(row, list) and len(row) == shape[1] and all(_is_finite_number(x) for x in row)
                             for row in value))
        if not valid:
            raise ValueError(f'karatimer-nest: sustain.json missing or invalid tensor {key}')


def describe_karatimer(path, declaration):
    from .backend import contained_file, _object_file, require_nonempty_weights
    kind = declaration['type']
    if declaration.get('version') != '2.2.1':
        raise ValueError(f'{kind}: expected upstream version 2.2.1')
    weights = require_nonempty_weights(contained_file(path, declaration.get('weights')), kind)
    english = contained_file(path, 'english.tsv.gz')
    with english.open('rb') as stream:
        if stream.read(2) != b'\x1f\x8b':
            raise ValueError(f'{kind}: english.tsv.gz is not a gzip pronunciation resource')
    files = [path / 'alignment-model.json', weights, english]
    if kind == 'karatimer-romajiasr':
        vocab, columns, unit, normalize = ROMAJI_VOCAB.copy(), 156, 'syllable_phoneme', False
        special = ('<blank>',)
        frames = FrameMap(16000, 320, 400)
    elif kind == 'karatimer-nest':
        sustain = contained_file(path, 'sustain.json')
        _validate_sustain_json(sustain, _object_file)
        files.append(sustain)
        vocab, columns, unit, normalize = NEST_VOCAB.copy(), 122, 'kana_phoneme', False
        special = ('<blank>',)
        frames = FrameMap(16000, 320, 320)
    else:
        raise ValueError(f'unsupported Karatimer model type: {kind}')
    return {'type': kind, 'name': 'Karatimer RomajiASR' if kind.endswith('romajiasr') else 'Karatimer NEST',
            'version': '2.2.1', 'package_id': kind, 'vocabulary': vocab, 'blank': 0, 'columns': columns,
            'frames': frames, 'normalize': normalize, 'files': tuple(files), 'input_unit': unit,
            'special_tokens': special, 'supports_tone_digits': False,
            'supports_smart_extend': False, 'recommended_smart_extend': False}
