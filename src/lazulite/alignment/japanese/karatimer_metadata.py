"""Data-only declarations for independently installed Karatimer v2.0 readers."""
from .stages import FrameMap

KANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎー"
PHONEMES = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
NEST_VOCAB = {'<blank>': 0, **{c: i for i, c in enumerate(KANA, 1)},
              **{p: i for i, p in enumerate(PHONEMES, 83)}}


def describe_karatimer(path, declaration):
    from .backend import contained_file, _object_file, require_nonempty_weights
    kind = declaration['type']
    if declaration.get('version') != '2.0':
        raise ValueError(f'{kind}: expected upstream version 2.0')
    weights = require_nonempty_weights(contained_file(path, declaration.get('weights')), kind)
    files = [path / 'alignment-model.json', weights]
    if kind == 'karatimer-romajiasr':
        # Same HuBERT layout and vocabulary; the split checkpoint has its own loader.
        config = contained_file(path, 'config.json')
        vocab_file = contained_file(path, 'phoneme_vocab.json')
        cfg, vocab = _object_file(config), _object_file(vocab_file)
        if (cfg.get('model_type') != 'hubert' or cfg.get('hidden_size') != 768
                or cfg.get('vocab_size') != 161 or cfg.get('pad_token_id') != 0
                or len(vocab) != 161 or set(vocab.values()) != set(range(161))
                or vocab.get('<blank>') != 0 or not {'N', 'cl', '<unk>', 'SOS', 'EOS'} <= vocab.keys()
                or cfg.get('conv_stride') != [5, 2, 2, 2, 2, 2, 2]
                or cfg.get('conv_kernel') != [10, 3, 3, 3, 3, 2, 2]):
            raise ValueError(f'{kind}: incompatible HuBERT configuration or 161-token vocabulary')
        files.extend((config, vocab_file))
        columns, unit, normalize = 161, 'mora_token', False
        special = ('<blank>', '<unk>', 'SOS', 'EOS')
        frames = FrameMap(16000, 320, 400)
    else:
        english = contained_file(path, 'english.tsv.gz')
        with english.open('rb') as stream:
            if stream.read(2) != b'\x1f\x8b':
                raise ValueError('karatimer-nest: english.tsv.gz is not a gzip pronunciation resource')
        files.append(english)
        vocab, columns, unit, normalize = NEST_VOCAB.copy(), 122, 'kana_phoneme', False
        special = ('<blank>',)
        frames = FrameMap(16000, 320, 320)
    return {'type': kind, 'name': 'Karatimer RomajiASR' if kind.endswith('romajiasr') else 'Karatimer NEST',
            'version': '2.0', 'package_id': kind, 'vocabulary': vocab, 'blank': 0, 'columns': columns,
            'frames': frames, 'normalize': normalize, 'files': tuple(files), 'input_unit': unit,
            'special_tokens': special, 'supports_tone_digits': False,
            'supports_smart_extend': False, 'recommended_smart_extend': False}
