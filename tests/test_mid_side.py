import numpy as np
import pytest
from lazulite.audio.mid_side import extract_mid_stft
from lazulite.audio.activity import VocalConfig, analyze_vocals, build_activity_profile
from lazulite.models.audio import AudioBuffer


@pytest.mark.parametrize("length", [0, 1, 511, 2048, 44101])
@pytest.mark.parametrize("weight", [0., 1., 3.])
def test_center_preserves_clock_and_rejects_side(length, weight):
    wave = np.sin(np.arange(length) * .1).astype(np.float32) * .4
    centered = extract_mid_stft(np.stack([wave, wave]), weight)
    assert centered.shape == (2, length)
    assert centered.dtype == np.float32
    np.testing.assert_allclose(centered[0], wave, atol=2e-7)
    np.testing.assert_array_equal(centered[0], centered[1])
    assert not extract_mid_stft(np.stack([wave, -wave]), weight).any()


@pytest.mark.parametrize("weight", [-.1, 3.1, np.nan, np.inf])
def test_weight_validation(weight):
    with pytest.raises(ValueError):
        extract_mid_stft(np.zeros((2, 10), np.float32), weight)


def test_backing_activity_keeps_antiphase_vocals():
    rate = 44100
    wave = np.zeros(rate * 12, np.float32)
    wave[rate * 2:rate * 10] = .4 * np.sin(np.arange(rate * 8) * .1)
    audio = AudioBuffer(np.stack([wave, -wave]), rate, "backing")
    config = VocalConfig(center_bias=False)
    profile = build_activity_profile(audio, config=config)
    analysis = analyze_vocals(audio, config=config, profile=profile)
    assert analysis.is_vocal
    assert analysis.segments
    assert profile["main_rms"].max() > .25
    assert np.all(profile["center_score_long"][100:1000] > .99)


def test_batched_mask_matches_stft_reference_across_boundaries():
    from scipy.signal import stft, istft
    samples = np.random.default_rng(7).normal(0, .1, (2, 100003)).astype(np.float32)
    _, _, spectrum = stft(samples, window="hann", nperseg=2048, noverlap=1536)
    mid, side = (spectrum[0] + spectrum[1]) * .5, (spectrum[0] - spectrum[1]) * .5
    a, b = np.abs(mid) ** 2, np.abs(side) ** 2
    _, expected = istft(mid * np.clip((a - 1.7 * b) / (a + b + 1e-20), 0, 1), window="hann", nperseg=2048, noverlap=1536)
    actual = extract_mid_stft(samples, 1.7)
    np.testing.assert_allclose(actual[0], expected[:samples.shape[1]], atol=1e-7)


def test_side_mask_suppresses_near_center_leakage_and_retains_wide_signal():
    from lazulite.audio.mid_side import extract_side_stft, extract_spatial_stft, stereo_image
    sr = 16000
    t = np.arange(sr) / sr
    center = np.sin(2 * np.pi * 400 * t)
    wide = .35 * np.sin(2 * np.pi * 1000 * t)
    stereo = np.asarray([center + wide, .9 * center - wide], dtype=np.float32)
    side = extract_side_stft(stereo)[0]
    linear = (stereo[0] - stereo[1]) / 2
    mid = extract_spatial_stft(stereo, 'center')[0]
    assert abs(side @ center) < abs(linear @ center) * .05
    assert side @ wide > .95 * (linear @ wide)
    assert abs(mid @ wide) < .02 * abs(mid @ center)
    image = stereo_image(stereo, sr)
    assert image['center_ratio'] > .8 and 0 < image['side_ratio'] < .2


def test_spatial_views_distinguish_pan_and_diffuse():
    from lazulite.audio.mid_side import extract_spatial_stft, stereo_image
    sr = 16000
    signal = np.random.default_rng(4).normal(0, .1, (2, 2 * sr)).astype(np.float32)
    left = np.stack((signal[0], np.zeros_like(signal[0])))
    assert stereo_image(left, sr)['left_right_balance'] == -1
    assert stereo_image(left[::-1], sr)['left_right_balance'] == 1
    assert np.allclose(extract_spatial_stft(left, 'left')[0], left[0], atol=1e-6)
    assert not extract_spatial_stft(left, 'right').any()
    image = stereo_image(signal, sr)
    assert abs(image['left_right_balance']) < .08 and image['coherence'] < .55
    assert np.linalg.norm(extract_spatial_stft(signal, 'diffuse')) > .25 * np.linalg.norm(signal)


@pytest.mark.parametrize('view', ['side', 'left', 'center', 'right', 'diffuse'])
def test_smoothed_masks_match_whole_song_at_block_seams(view):
    from scipy.fft import irfft
    from scipy.signal.windows import hann
    from lazulite.audio.mid_side import _spectrum, _smooth, _spatial_power, extract_side_stft, extract_spatial_stft
    n_fft, hop = 2048, 512
    samples = np.random.default_rng(9).normal(0, .1, (2, 100003)).astype(np.float32)
    window = hann(n_fft, sym=False).astype(np.float32)
    (left, right), length = _spectrum(samples, window, n_fft, hop)
    mid, side = (left + right) * .5, (left - right) * .5
    if view == 'side':
        pm, ps = _smooth(abs(mid)**2), _smooth(abs(side)**2)
        selected = (side * ps / (ps + pm + 1e-20))[None]
    else:
        pl, pr, cross = _spatial_power(left, right)
        total = pl + pr + 1e-20
        if view == 'left': selected = (left * np.maximum(0, pl-pr) / total)[None]
        elif view == 'right': selected = (right * np.maximum(0, pr-pl) / total)[None]
        elif view == 'center': selected = (mid * np.clip(2*cross.real / total, 0, 1))[None]
        else:
            gain = (1-np.clip(abs(cross)/(np.sqrt(pl*pr)+1e-20), 0, 1)) * 2*np.minimum(pl,pr)/total
            selected = np.stack((left*gain, right*gain))
    frames = irfft(selected, n=n_fft) * window
    signal = np.zeros((len(selected), length), np.float32)
    norm = np.zeros(length, np.float32)
    for i in range(frames.shape[1]):
        lo = i*hop
        signal[:, lo:lo+n_fft] += frames[:, i]
        norm[lo:lo+n_fft] += window**2
    expected = signal[:, n_fft//2:n_fft//2+samples.shape[1]] / norm[n_fft//2:n_fft//2+samples.shape[1]]
    if view != 'diffuse': expected = expected.repeat(2, axis=0)
    actual = extract_side_stft(samples) if view == 'side' else extract_spatial_stft(samples, view)
    np.testing.assert_allclose(actual, expected, atol=2e-7)
