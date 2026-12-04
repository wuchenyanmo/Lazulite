"""Source-axis GAME note extraction from an explicitly selected vocal signal."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lazulite.audio.io import resample_audio
from lazulite.events import checkpoint

from .config import read_config, read_languages
from .inference import SegmentationEstimationInferenceModel
from .slicer import Slicer


@dataclass(frozen=True)
class Note:
    onset_ms: int
    offset_ms: int
    pitch: float


def load_model(directory, device='cpu'):
    directory = Path(directory)
    model_config, inference = read_config(directory / 'config.yaml')
    languages = read_languages(directory / 'lang_map.json', model_config.num_languages)
    model = SegmentationEstimationInferenceModel(model_config, inference)
    checkpoint_weights = torch.load(directory / 'model.pt', map_location='cpu', weights_only=True)
    state = dict(checkpoint_weights['state_dict'])
    ema = checkpoint_weights.get('ema_state_dict')
    if ema is not None:
        state.update(ema)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device), languages


def _chunks(samples, rate):
    slicer = Slicer(rate, threshold=-40, min_length=1000, min_interval=200, max_sil_kept=100)
    maximum = 30 * rate
    for chunk in slicer.slice(samples):
        offset = round(chunk['offset'] * rate)
        data = chunk['waveform']
        for start in range(0, len(data), maximum):
            part = data[start:start + maximum]
            if len(part) >= rate // 100 and np.max(np.abs(part)) > 0:
                yield offset + start, part


@torch.inference_mode()
def transcribe(audio, model, languages, *, language=None, cancel=None):
    if language is not None and language not in languages:
        raise ValueError(f'Unsupported GAME language: {language}')
    checkpoint(cancel)
    features = model.inference_config.features
    rate = features.audio_sample_rate
    mono = resample_audio(audio, sample_rate=rate, channels=1).samples[0]
    device = next(model.parameters()).device
    options = {
        'boundary_threshold': torch.tensor(.2, device=device),
        'boundary_radius': torch.tensor(2, device=device),
        'score_threshold': torch.tensor(.2, device=device),
        'language': torch.tensor([languages.get(language, 0)], device=device),
        't': torch.arange(8, device=device, dtype=torch.float32) / 8,
    }
    notes = []
    for offset, samples in _chunks(mono, rate):
        checkpoint(cancel)
        waveform = torch.from_numpy(samples.copy()).unsqueeze(0).to(device)
        # Keep enough samples for the reflected STFT even on a short final slice.
        required_samples = features.fft_size
        if waveform.shape[-1] < required_samples:
            waveform = F.pad(waveform, (0, required_samples - waveform.shape[-1]))
        duration = len(samples) / rate
        known = torch.tensor([[duration]], device=device)
        durations, presence, scores = model(waveform, known, cancel=cancel, **options)
        positions = np.r_[0, np.rint(durations[0].cpu().numpy() / features.timestep).astype(int).cumsum()]
        for start, end, voiced, pitch in zip(positions[:-1], positions[1:], presence[0].tolist(), scores[0].tolist()):
            if voiced:
                onset = round((offset + start * features.hop_size) * 1000 / rate)
                stop_samples = min(offset + len(samples), offset + end * features.hop_size)
                stop = round(stop_samples * 1000 / rate)
                if onset < stop:
                    notes.append(Note(onset, stop, round(pitch, 4)))
    checkpoint(cancel)
    return notes
