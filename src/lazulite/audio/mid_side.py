"""Sample-aligned stereo views and vocal-band spatial measurements."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter
from scipy.signal.windows import hann


def extract_mid_stft(samples: np.ndarray, weight: float = 1.0,
                     n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Return centered dual mono on the input sample clock."""
    if not np.isfinite(weight) or not 0 <= weight <= 3:
        raise ValueError("weight must be finite and between 0 and 3")

    def center(mid, side):
        pm, ps = np.abs(mid) ** 2, np.abs(side) ** 2
        return (mid * np.clip((pm - weight * ps) / (pm + ps + 1e-20), 0, 1))[None]

    return _restore(samples, center, n_fft, hop_length).repeat(2, axis=0)


def extract_side_stft(samples: np.ndarray, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Suppress residual near-center energy in the differential signal."""
    def side_view(mid, side):
        pm, ps = _smooth(np.abs(mid) ** 2), _smooth(np.abs(side) ** 2)
        gain = ps / (ps + pm + 1e-20)
        return (side * gain)[None]

    return _restore(samples, side_view, n_fft, hop_length).repeat(2, axis=0)


def _smooth(value):
    return uniform_filter(value, (5, 3), mode='nearest')


def _spatial_power(left, right):
    pl, pr = _smooth(np.abs(left) ** 2), _smooth(np.abs(right) ** 2)
    cross = left * right.conj()
    cross = _smooth(cross.real) + 1j * _smooth(cross.imag)
    return pl, pr, cross


def extract_spatial_stft(samples: np.ndarray, view: str, n_fft: int = 2048,
                         hop_length: int = 512) -> np.ndarray:
    """Separate a panned source, coherent center or diffuse stereo component."""
    if view not in ('left', 'center', 'right', 'diffuse'):
        raise ValueError('invalid spatial view')

    def select(mid, side):
        left, right = mid + side, mid - side
        pl, pr, cross = _spatial_power(left, right)
        total = pl + pr + 1e-20
        if view == 'left':
            return (left * np.maximum(0, pl - pr) / total)[None]
        if view == 'right':
            return (right * np.maximum(0, pr - pl) / total)[None]
        if view == 'center':
            return (mid * np.clip(2 * cross.real / total, 0, 1))[None]
        coherence = np.clip(np.abs(cross) / (np.sqrt(pl * pr) + 1e-20), 0, 1)
        gain = (1 - coherence) * (2 * np.minimum(pl, pr) / total)
        return np.stack((left * gain, right * gain))

    stereo = _restore(samples, select, n_fft, hop_length, channels=2 if view == 'diffuse' else 1)
    return stereo if view == 'diffuse' else stereo.repeat(2, axis=0)


def _stereo(samples, n_fft, hop_length):
    if samples.ndim != 2 or samples.shape[0] != 2:
        raise ValueError("spatial analysis requires (2, N) stereo samples")
    if n_fft < 2 or not 0 < hop_length <= n_fft // 2 or n_fft % hop_length:
        raise ValueError("invalid FFT size or hop length")
    stereo = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(stereo).all():
        raise ValueError("samples must be finite")
    return stereo


def _spectrum(samples, window, n_fft, hop_length):
    pad = n_fft // 2
    extra = (-samples.shape[1]) % hop_length
    padded = np.pad(samples, ((0, 0), (pad, pad + extra)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=-1)[:, ::hop_length]
    return rfft(frames * window, workers=1), padded.shape[1]


def _restore(samples, select, n_fft, hop_length, *, channels=1):
    stereo = _stereo(samples, n_fft, hop_length)
    count = stereo.shape[1]
    window = hann(n_fft, sym=False).astype(np.float32)
    overlap = n_fft // hop_length
    # Bounded FFT batches avoid full-song complex arrays and keep CPU memory traffic low.
    block = hop_length * 64
    output = np.empty((channels, count), dtype=np.float32)
    for start in range(0, count, block):
        end = min(start + block, count)
        context = n_fft + 2 * hop_length
        first, last = max(0, start - context), min(count, end + context)
        left, right = stereo[:, first:last]
        mid_side = np.stack(((left + right) * .5, (left - right) * .5))
        spectrum, length = _spectrum(mid_side, window, n_fft, hop_length)
        restored = irfft(select(*spectrum), n=n_fft, workers=1) * window
        signal = np.zeros((channels, length), dtype=np.float32)
        norm = np.zeros(length, dtype=np.float32)
        # Each phase contains non-overlapping windows, so overlap-add is vectorized.
        for phase in range(overlap):
            sequence = restored[:, phase::overlap]
            lo = phase * hop_length
            hi = lo + sequence.shape[1] * n_fft
            signal[:, lo:hi] += sequence.reshape(channels, -1)
            norm[lo:hi] += np.tile(window ** 2, sequence.shape[1])
        pad = n_fft // 2
        lo, hi = pad + start - first, pad + end - first
        output[:, start:end] = signal[:, lo:hi] / norm[lo:hi]
    return output


def stereo_image(samples: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Measure coherence and balance in the 150–4000 Hz vocal band."""
    n_fft, hop = 2048, 512
    stereo = _stereo(samples, n_fft, hop)
    window = hann(n_fft, sym=False).astype(np.float32)
    spectrum, _ = _spectrum(stereo, window, n_fft, hop)
    frequency = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    left, right = spectrum[:, :, (frequency >= 150) & (frequency <= 4000)]
    pl, pr, cross = _spatial_power(left, right)
    total = float((pl + pr).sum(dtype=np.float64))
    if total <= 1e-12:
        return dict(center_ratio=0., side_ratio=0., left_right_balance=0., coherence=0.)
    joint = np.sqrt(pl * pr)
    return {
        'center_ratio': float(np.clip(2 * np.maximum(cross.real, 0).sum(dtype=np.float64) / total, 0, 1)),
        'side_ratio': float(np.clip(.5 - cross.real.sum(dtype=np.float64) / total, 0, 1)),
        'left_right_balance': float(np.clip((pr - pl).sum(dtype=np.float64) / total, -1, 1)),
        'coherence': float(np.clip(np.abs(cross).sum(dtype=np.float64) / (joint.sum(dtype=np.float64) + 1e-20), 0, 1)),
    }
