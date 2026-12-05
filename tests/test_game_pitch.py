from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')

from lazulite.events import Cancelled
from lazulite.models.audio import AudioBuffer
from lazulite.pitch.game.mel import MelSpectrogram
from lazulite.pitch.game.transcribe import transcribe


def test_game_log_mel_matches_upstream_v100_reference():
    position = torch.arange(4410, dtype=torch.float32) / 44100
    chirp = (.32 * torch.sin(2 * torch.pi * (330 * position + 2750 * position.square()))).unsqueeze(0)
    mel = MelSpectrogram(sample_rate=44100, n_mels=80, n_fft=2048, win_length=2048, hop_length=441,
                         fmin=0, fmax=8000, clip_val=1e-5)(chirp)
    # Frozen upstream librosa/torch output on the same chirp.
    expected = torch.tensor([
        [0.022741, -4.892557, -7.499677, -2.679063],
        [1.295697, 0.971006, -4.235058, -2.412217],
        [-2.121419, -6.221365, -1.843944, 1.365253],
        [-5.006358, -11.512925, -11.512925, -5.113410],
    ])
    assert mel.shape == (1, 80, 10)
    torch.testing.assert_close(mel[0][[5, 10, 20, 55]][:, [0, 2, 5, 8]], expected, atol=5e-4, rtol=1e-4)


def test_note_projection_preserves_cropped_source_time_and_cancellation():
    class Recognizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.inference_config = SimpleNamespace(features=SimpleNamespace(
                audio_sample_rate=44100, fft_size=2048, hop_size=441, timestep=.01))

        def forward(self, waveform, known, **options):
            assert waveform.shape[-1] > 4410 and options['language'].item() == 2
            return torch.tensor([[.02, .10, .02]]), torch.tensor([[False, True, False]]), torch.tensor([[0, 65.5, 0]])

    sample_rate = 44100
    samples = np.zeros((1, 2 * sample_rate), dtype=np.float32)
    samples[0, sample_rate:sample_rate + 22050] = .5
    audio = AudioBuffer(samples, sample_rate)
    model = Recognizer()
    notes = transcribe(audio, model, {'ja': 2}, language='ja')
    assert len(notes) == 1 and notes[0].pitch == 65.5
    assert 850 <= notes[0].onset_ms <= 1020
    assert notes[0].offset_ms - notes[0].onset_ms == 100
    assert transcribe(AudioBuffer(np.zeros_like(samples), sample_rate), model, {'ja': 2}, language='ja') == []
    with pytest.raises(Cancelled):
        transcribe(audio, model, {'ja': 2}, cancel=lambda: True)


def test_cpu_stft_failure_propagates_without_retry(monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(args[0].device.type)
        raise RuntimeError('STFT failed')
    monkeypatch.setattr(torch, 'stft', fail)
    mel = MelSpectrogram(sample_rate=44100, n_mels=80, n_fft=2048, win_length=2048, hop_length=441,
                         fmin=0, fmax=8000, clip_val=1e-5)
    with pytest.raises(RuntimeError, match='STFT failed'):
        mel(torch.zeros(1, 4410))
    assert calls == ['cpu']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a non-CPU device')
def test_gpu_stft_failure_computes_on_cpu_and_returns_to_gpu(monkeypatch):
    original = torch.stft
    calls = []
    def stft(waveform, *args, **kwargs):
        calls.append(waveform.device.type)
        if waveform.device.type != 'cpu': raise RuntimeError('unsupported complex STFT')
        return original(waveform, *args, **kwargs)
    mel = MelSpectrogram(sample_rate=44100, n_mels=80, n_fft=2048, win_length=2048, hop_length=441,
                         fmin=0, fmax=8000, clip_val=1e-5)
    waveform = torch.randn(1, 4410)
    expected = mel(waveform)
    monkeypatch.setattr(torch, 'stft', stft)
    actual = mel.cuda()(waveform.cuda())
    assert actual.device.type == 'cuda' and calls == ['cuda', 'cpu']
    torch.testing.assert_close(actual.cpu(), expected)
