"""Stereo center extraction with a soft mid/side STFT power mask."""
import numpy as np
from scipy.signal import stft, istft


def extract_mid_stft(samples: np.ndarray, weight: float = 1.0,
                     n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Return centered dual mono on the input sample clock, without changing length."""
    if not np.isfinite(weight) or not 0 <= weight <= 3:
        raise ValueError("weight must be finite and between 0 and 3")
    if samples.ndim != 2 or samples.shape[0] != 2:
        raise ValueError("center extraction requires (2, N) stereo samples")
    if n_fft < 2 or not 0 < hop_length <= n_fft // 2:
        raise ValueError("invalid FFT size or hop length")
    count = samples.shape[1]
    if not count:
        return np.empty((2, 0), dtype=np.float32)
    stereo = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(stereo).all():
        raise ValueError("samples must be finite")
    # Explicit padding also preserves the requested FFT size on very short clips.
    padded = np.pad(stereo, ((0, 0), (0, max(0, n_fft - count))))
    _, _, spectrum = stft(padded, window="hann", nperseg=n_fft,
                          noverlap=n_fft - hop_length, boundary="zeros")
    mid = (spectrum[0] + spectrum[1]) * .5
    side = (spectrum[0] - spectrum[1]) * .5
    mid_power = np.abs(mid) ** 2
    side_power = np.abs(side) ** 2
    gain = np.clip((mid_power - weight * side_power) /
                   (mid_power + side_power + 1e-20), 0, 1)
    _, output = istft(mid * gain, window="hann", nperseg=n_fft,
                      noverlap=n_fft - hop_length, boundary=True)
    return np.repeat(output[None, :count], 2, axis=0).astype(np.float32)
