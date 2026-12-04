"""The inference subset of the official GAME 1.0 checkpoint configuration."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class BackboneConfig:
    cls: str
    kwargs: dict


@dataclass(frozen=True)
class ModelConfig:
    mode: str
    use_languages: bool
    num_languages: int
    region_cycle_len: int
    in_dim: int
    embedding_dim: int
    estimator_out_dim: int
    encoder: BackboneConfig
    segmenter: BackboneConfig
    estimator: BackboneConfig


@dataclass(frozen=True)
class SpectrogramConfig:
    type: str
    num_bins: int
    fmin: float
    fmax: float


@dataclass(frozen=True)
class Features:
    audio_sample_rate: int
    hop_size: int
    fft_size: int
    win_size: int
    spectrogram: SpectrogramConfig

    @property
    def timestep(self):
        return self.hop_size / self.audio_sample_rate


@dataclass(frozen=True)
class InferenceConfig:
    features: Features
    midi_min: float
    midi_max: float
    midi_num_bins: int
    midi_std: float


_ENCODER = 'modules.backbones.EBF.EBFBackbone'
_ESTIMATOR = 'modules.backbones.ebf_with_joint_attention.JEBFBackbone'


def read_config(path: Path):
    import yaml

    try:
        payload = yaml.safe_load(path.read_text(encoding='utf-8'))
        model_values = dict(payload['model'])
        for name in ('encoder', 'segmenter', 'estimator'):
            model_values[name] = BackboneConfig(**model_values[name])
        model = ModelConfig(**model_values)
        inference_values = dict(payload['inference'])
        feature_values = dict(inference_values.pop('features'))
        feature_values['spectrogram'] = SpectrogramConfig(**feature_values['spectrogram'])
        features = Features(**feature_values)
        inference = InferenceConfig(features=features, **inference_values)
        if (model.encoder.cls != _ENCODER or model.segmenter.cls != _ENCODER or model.estimator.cls != _ESTIMATOR
                or model.mode != 'd3pm' or not model.use_languages
                or not all(isinstance(backbone.kwargs, dict) for backbone in (model.encoder, model.segmenter, model.estimator))
                or type(model.num_languages) is not int or model.num_languages <= 0
                or (features.audio_sample_rate, features.hop_size, features.fft_size, features.win_size) != (44100, 441, 2048, 2048)
                or features.spectrogram != SpectrogramConfig('mel', 80, 0., 8000.)
                or (model.in_dim, model.estimator_out_dim) != (80, 257)
                or (inference.midi_min, inference.midi_max, inference.midi_num_bins, inference.midi_std) != (0., 128., 257, .5)):
            raise ValueError('unsupported architecture or feature configuration')
    except (KeyError, TypeError, ValueError, ZeroDivisionError, yaml.YAMLError) as exc:
        raise ValueError(f'Invalid GAME 1.0 config.yaml: {exc}') from exc
    return model, inference


def build_backbone(class_name, *args, **kwargs):
    from .backbones.EBF import EBFBackbone
    from .backbones.ebf_with_joint_attention import JEBFBackbone

    classes = {_ENCODER: EBFBackbone, _ESTIMATOR: JEBFBackbone}
    return classes[class_name](*args, **kwargs)


def read_languages(path, max_id):
    try:
        languages = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(languages, dict) or not languages or
                any(key not in {'en', 'ja', 'yue', 'zh'} or type(value) is not int or not 1 <= value <= max_id
                    for key, value in languages.items())):
            raise ValueError('expected known language IDs')
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'Invalid GAME 1.0 lang_map.json: {exc}') from exc
    return languages
