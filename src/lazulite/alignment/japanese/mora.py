"""RomajiASR mora projection with the Carnegie Mellon English lexicon."""
from functools import lru_cache
import gzip
from importlib.resources import files
import re
import unicodedata

from .kana import split_morae, to_hiragana, is_kana
from .profile import kana_to_romaji, is_hold

_KANA = {
    'ん': 'N', 'っ': 'cl', 'つぁ': 't sa', 'つぃ': 't si', 'つぇ': 't se',
    'てゅ': 'ty u', 'でゅ': 'dyu', 'てゃ': 'tya', 'てょ': 'ty o',
    'すぃ': 'si', 'ずぃ': 'zi', 'ゕ': 'ka', 'ゖ': 'ke',
}
_ARPABET = {
    'AA': 'a', 'AE': 'a', 'AH': 'a', 'AO': 'o', 'AW': 'a u', 'AY': 'a i',
    'B': 'b', 'CH': 'ch', 'D': 'd', 'DH': 'z', 'EH': 'e', 'ER': 'a r',
    'EY': 'e i', 'F': 'f', 'G': 'g', 'HH': 'h', 'IH': 'i', 'IY': 'i',
    'JH': 'j', 'K': 'k', 'L': 'r', 'M': 'm', 'N': 'N', 'NG': 'N g',
    'OW': 'o u', 'OY': 'o i', 'P': 'p', 'R': 'r', 'S': 's', 'SH': 'sh',
    'T': 't', 'TH': 's', 'UH': 'u', 'UW': 'u', 'V': 'v', 'W': 'w',
    'Y': 'y', 'Z': 'z', 'ZH': 'j',
}
_ASCII_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


@lru_cache(maxsize=1)
def _dictionary():
    result = {}
    with files(__package__).joinpath('data', 'cmudict.dict.gz').open('rb') as data, gzip.open(data, 'rt', encoding='utf-8') as stream:
        for line in stream:
            entries = line.split('#', 1)[0].split()
            if len(entries) > 1 and _ASCII_WORD.fullmatch(entries[0]):
                result.setdefault(entries[0], tuple(entries[1:]))
    return result


def _longest_prefix(text, vocabulary):
    symbols = []
    while text:
        symbol = next((text[:size] for size in range(min(len(text), 3), 0, -1)
                       if text[:size] in vocabulary and text[:size] != 'cl'), None)
        if symbol is None:
            return None
        symbols.append(symbol)
        text = text[len(symbol):]
    return symbols


def _english_fallback(word, vocabulary):
    word = word.replace("'", '')
    word = re.sub(r'(?:tion|sion)$', 'shoN', word)
    if len(word) > 2 and word.endswith('e') and word[-2] not in 'aeiou':
        word = word[:-1]
    word = re.sub(r'([a-z])\1+', r'\1', word)
    for source, target in (('ph', 'f'), ('ck', 'k'), ('qu', 'kw'), ('th', 's'), ('x', 'ks'), ('l', 'r')):
        word = word.replace(source, target)
    word = re.sub(r'c(?=[eiy])', 's', word).replace('c', 'k').replace('q', 'k')
    return _longest_prefix(re.sub(r'n(?![aeiou])', 'N', word), vocabulary)


def _combine_phones(phones, vocabulary):
    result = []
    for phone in phones:
        value = _ARPABET.get(phone.rstrip('012'))
        if value is None:
            return None
        if phone == 'AH0':
            value = 'e'
        for sound in value.split():
            onset = result[-1].replace('N', 'n') if result else ''
            if sound in 'aeiou' and onset and onset not in 'aeiou' and onset + sound in vocabulary:
                result[-1] = onset + sound
            else:
                result.append(sound)
    return result


def mora_text(reading, vocabulary):
    """Return space-separated vocabulary targets, retaining unresolved text for previews."""
    normalized = to_hiragana(reading)
    if normalized and all(is_kana(char) for char in normalized):
        symbols = []
        for mora in split_morae(normalized):
            if is_hold(mora.text):
                continue
            value = _KANA.get(mora.text) or kana_to_romaji(mora.text)
            if not value:
                return reading
            for phone in value.split():
                parts = [phone] if phone in vocabulary else _longest_prefix(phone, vocabulary)
                if not parts:
                    return reading
                symbols.extend(parts)
        return ' '.join(symbols)
    word = ''.join(char for char in unicodedata.normalize('NFKD', normalized.lower().replace('’', "'")) if not unicodedata.combining(char))
    if not _ASCII_WORD.fullmatch(word):
        return reading
    phones = _dictionary().get(word)
    symbols = _combine_phones(phones, vocabulary) if phones else _english_fallback(word, vocabulary)
    return ' '.join(symbols) if symbols else reading
