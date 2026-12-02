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
