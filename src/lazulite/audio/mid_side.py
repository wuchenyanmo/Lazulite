"""Stereo center extraction with a soft mid/side STFT power mask."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal.windows import hann


def extract_mid_stft(samples: np.ndarray, weight: float = 1.0,
                     n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Return centered dual mono on the input sample clock, without changing length."""
    if not np.isfinite(weight) or not 0 <= weight <= 3:
        raise ValueError("weight must be finite and between 0 and 3")
    if samples.ndim != 2 or samples.shape[0] != 2:
        raise ValueError("center extraction requires (2, N) stereo samples")
    if n_fft < 2 or not 0 < hop_length <= n_fft // 2 or n_fft % hop_length:
        raise ValueError("invalid FFT size or hop length")
    count = samples.shape[1]
    if not count:
        return np.empty((2, 0), dtype=np.float32)
    stereo = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(stereo).all():
        raise ValueError("samples must be finite")
    window = hann(n_fft, sym=False).astype(np.float32)
    overlap = n_fft // hop_length
    # Bounded FFT batches avoid full-song complex arrays and keep CPU memory traffic low.
    block = hop_length * 64
    output = np.empty(count, dtype=np.float32)
    for start in range(0, count, block):
        end = min(start + block, count)
        first, last = max(0, start - n_fft), min(count, end + n_fft)
        left, right = stereo[:, first:last]
        mid_side = np.stack(((left + right) * .5, (left - right) * .5))
        pad = n_fft // 2
        extra = (-mid_side.shape[1]) % hop_length
        padded = np.pad(mid_side, ((0, 0), (pad, pad + extra)))
        frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=-1)[:, ::hop_length]
        spectrum = rfft(frames * window, workers=1)
        mid_power = np.abs(spectrum[0]) ** 2
        side_power = np.abs(spectrum[1]) ** 2
        gain = np.clip((mid_power - weight * side_power) /
                       (mid_power + side_power + 1e-20), 0, 1)
        restored = irfft(spectrum[0] * gain, n=n_fft, workers=1) * window
        signal = np.zeros(padded.shape[1], dtype=np.float32)
        norm = np.zeros_like(signal)
        # Each phase contains non-overlapping windows, so overlap-add is vectorized.
        for phase in range(overlap):
            sequence = restored[phase::overlap]
            lo = phase * hop_length
            hi = lo + len(sequence) * n_fft
            signal[lo:hi] += sequence.reshape(-1)
            norm[lo:hi] += np.tile(window ** 2, len(sequence))
        lo, hi = pad + start - first, pad + end - first
        output[start:end] = signal[lo:hi] / norm[lo:hi]
    return np.repeat(output[None, :], 2, axis=0)
