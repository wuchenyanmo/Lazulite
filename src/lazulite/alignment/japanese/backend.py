"""Local Wav2Vec2 and HuBERT CTC adapters with declared input and frame clocks."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from lazulite.events import checkpoint
from .stages import FrameMap


def _object_file(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} must contain a JSON object')
    return value


def _shards(path):
    mapping = _object_file(path).get('weight_map')
    if not isinstance(mapping, dict) or not mapping or any(not isinstance(v,str) for v in mapping.values()):
        raise ValueError('invalid sharded weight index')
    return set(mapping.values())


class UnsupportedModel(ValueError):
    """Directory is not one of the supported acoustic formats."""


def _inspect_hf(path):
    """Read small configuration files once; return layout and resolved model files."""
    path = Path(path)
    config = _object_file(path/'config.json')
    family = config.get('model_type')
    if family not in ('wav2vec2', 'hubert') or config.get('add_adapter', False):
        raise UnsupportedModel('expected Wav2Vec2 or RomajiASR HuBERT CTC without output adapters')
    hubert = family == 'hubert'
    if hubert and 'SingingHubertForCTC' not in config.get('architectures', []):
        raise UnsupportedModel('expected the RomajiASR singing HuBERT checkpoint')
    processor = path/'preprocessor_config.json'
    pre = ({'sampling_rate': 16000, 'feature_size': 1, 'do_normalize': False} if hubert
           else _object_file(processor) if processor.is_file() else _object_file(path/'processor_config.json')['feature_extractor'])
    if not isinstance(pre, dict): raise ValueError('feature extractor must be an object')
    vocab_name = 'phoneme_vocab.json' if hubert else 'vocab.json'
    vocab = _object_file(path/vocab_name)
    added = path/'added_tokens.json'
    if not hubert and added.is_file(): vocab.update(_object_file(added))
    stride, receptive = 1, 1
    kernels, strides = config['conv_kernel'], config['conv_stride']
    if not kernels or len(kernels) != len(strides) or any(type(v) is not int or v<=0 for v in kernels+strides):
        raise ValueError('invalid convolution layout')
    for kernel, step in zip(kernels,strides):
        receptive += (kernel-1)*stride
        stride *= step
    offset = -pre['sampling_rate'] * 20 // 1000 if hubert else 0
    frames = FrameMap(pre['sampling_rate'],stride,receptive,offset)
    columns, blank = config['vocab_size'], config['pad_token_id']
    if type(columns) is not int or columns<=0 or type(blank) is not int or not 0<=blank<columns or any(type(v) is not int or not 0<=v<columns for v in vocab.values()) or len(set(vocab.values()))!=len(vocab):
        raise ValueError('invalid model vocabulary/output layout')
    mora_special = ('<blank>', '<unk>', 'SOS', 'EOS')
    if hubert and (columns != 161 or len(vocab) != columns or vocab.get('<blank>') != blank
                   or not set(mora_special + ('N', 'cl')).issubset(vocab)):
        raise ValueError('invalid RomajiASR token vocabulary')
    weight_names = ('model.safetensors',) if hubert else ('model.safetensors', 'pytorch_model.bin', 'model.safetensors.index.json', 'pytorch_model.bin.index.json')
    if not any((path/name).is_file() for name in weight_names):
        raise ValueError('model weights are missing')
    if pre.get('feature_size') != 1 or type(pre.get('do_normalize')) is not bool:
        raise ValueError('explicit mono feature extractor configuration required')
    names = ('config.json', vocab_name, *weight_names)
    if not hubert:
        names += ('preprocessor_config.json', 'processor_config.json', 'added_tokens.json')
    files = [path/name for name in names if (path/name).is_file()]
    label = 'hubert-mora-ctc' if hubert else 'wav2vec2-ctc'
    for file in tuple(files):
        if file.name in ('model.safetensors', 'pytorch_model.bin'):
            require_nonempty_weights(file, label)
        elif file.name.endswith('.index.json'):
            shards = [require_nonempty_weights(contained_file(path, shard), label) for shard in _shards(file)]
            files.extend(shards)
    special = mora_special if hubert else tuple(k for k in vocab if len(k) != 1 or k == '|')
    return vocab, blank, columns, frames, pre['do_normalize'], tuple(files), family, special


def inspect_hf_model(path):
    """Read small configuration files only; never instantiate or hash weights."""
    return _inspect_hf(path)[:5]


def chunked_forward(y, forward, *, frames, vocabulary_size, normalize=True, cancel=None, event_sink=None):
    if y.ndim != 1 or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError('expected finite float32 mono waveform')
    n = frames.count(len(y))
    if not n: return np.empty((0,vocabulary_size),np.float32)
    if normalize: y = (y-y.mean())/np.sqrt(y.var()+1e-7)
    result, covered = np.empty((n,vocabulary_size),np.float32), np.zeros(n,np.uint8)
    stride = frames.stride_samples
    core_frames = max(1,round(20*frames.sample_rate/stride))
    context_frames = max(1,round(2*frames.sample_rate/stride))
    total = (n+core_frames-1)//core_frames
    for i,start in enumerate(range(0,n,core_frames)):
        checkpoint(cancel,event_sink,'acoustic',i,total)
        stop = min(n,start+core_frames)
        lo = max(0,start-context_frames)*stride
        hi = min(len(y),(start+core_frames+context_frames)*stride)
        # Small receptive fields/strides and final cores still need their complete receptive window.
        hi = min(len(y),max(hi,(stop-1)*stride+frames.receptive_samples))
        lp = forward(y[lo:hi].copy())
        if lp.shape != (frames.count(hi-lo),vocabulary_size) or not np.isfinite(lp).all():
            raise ValueError('unexpected acoustic frame count/vocabulary/values')
        ix=np.arange(len(lp))+lo//stride
        keep=(ix>=start)&(ix<stop)
        result[ix[keep]]=lp[keep]; covered[ix[keep]]+=1
    if not (covered==1).all(): raise ValueError('acoustic cores must cover each frame exactly once')
    checkpoint(cancel,event_sink,'acoustic',total,total)
    return result


@dataclass(frozen=True, slots=True)
class NextFireConfig:
    model_path: Path
    device: str = 'cpu'


class NextFireBackend:
    _expected_type = 'wav2vec2-ctc'

    def __init__(self, config: NextFireConfig, *, _info: dict | None = None):
        self.config = config
        info = _info if _info is not None else describe_model(config.model_path)
        if info['type'] != self._expected_type:
            raise UnsupportedModel(f"expected {self._expected_type}, got {info['type']}")
        self.vocab = info['vocabulary']
        self.blank = info['blank']
        self.vocabulary_size = info['columns']
        self.frames = info['frames']
        self.normalize = info['normalize']
        self._files = info['files']
        self.special_tokens = info['special_tokens']
        self.input_unit = info['input_unit']
        self._model = None

    @property
    def description(self):
        return {'adapter':self._expected_type,'model_path':str(self.config.model_path),
                'device':self.config.device,'dtype':'float32','normalize':self.normalize,
                'input_unit':self.input_unit,'frame_offset_ms':self.frames.offset_samples * 1000 / self.frames.sample_rate}

    def _load_model(self, torch):
        from transformers import Wav2Vec2ForCTC
        return Wav2Vec2ForCTC.from_pretrained(self.config.model_path, local_files_only=True, dtype=torch.float32)

    def emissions(self,audio,*,cancel=None,event_sink=None):
        if audio.sample_rate!=self.frames.sample_rate or audio.samples.shape[0]!=1:
            raise ValueError('acoustic input does not match configured sample rate/channels')
        if self.frames.count(audio.samples.shape[1])==0:
            return np.empty((0,self.vocabulary_size),np.float32)
        if self._model is None:
            import torch
            self._torch=torch
            from lazulite._runtime import preserve_random_state
            with preserve_random_state(torch):
                self._model=self._load_model(torch).to(self.config.device).eval()
        def forward(y):
            t=self._torch
            from lazulite._runtime import preserve_random_state
            with preserve_random_state(t),t.inference_mode():
                return self._model(t.from_numpy(y).unsqueeze(0).to(self.config.device)).logits[0].log_softmax(-1).cpu().numpy()
        return chunked_forward(audio.samples[0],forward,frames=self.frames,vocabulary_size=self.vocabulary_size,
                               normalize=self.normalize,cancel=cancel,event_sink=event_sink)

    def close(self):
        self._model=None


class RomajiASRBackend(NextFireBackend):
    _expected_type = 'hubert-mora-ctc'

    def _load_model(self, torch):
        from transformers import HubertForCTC
        return HubertForCTC.from_pretrained(self.config.model_path, local_files_only=True,
                                            use_safetensors=True, dtype=torch.float32)


MMS_VOCAB = {c: i for i, c in enumerate("-aienoutsrmkldghybpwcvjzf'q x".replace(" ", ""))}


def contained_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '\\' in name or ':' in name or '..' in Path(name).parts:
        raise ValueError('resource path must be relative to the model directory')
    root = Path(root).resolve()
    file = (root / name).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError(f'resource file is missing or outside the model directory: {name}')
    return file


def require_nonempty_weights(file, label='model'):
    if file.stat().st_size <= 0:
        raise ValueError(f'{label}: empty model weights file: {file.name}')
    return file


def describe_model(path):
    """Inspect one supported model directory without loading weights or devices."""
    path = Path(path).resolve()
    declaration = path / 'alignment-model.json'
    if declaration.exists() or declaration.is_symlink():
        value = _object_file(declaration)
        if value.get('type') in ('karatimer-romajiasr', 'karatimer-nest'):
            from .karatimer_metadata import describe_karatimer
            return describe_karatimer(path, value)
        label = f"{value.get('type')} ({value['package_id']})" if value.get('package_id') else str(value.get('type'))
        if value.get('type') == 'wav2vec2-ctc':
            info = _describe_hf(path)
            if info['type'] != 'wav2vec2-ctc':
                raise ValueError('declared Wav2Vec2 model has a different architecture')
            weights = require_nonempty_weights(contained_file(path, value.get('weights')), label)
            return {**info, 'files': tuple(dict.fromkeys((*info['files'], declaration, weights))),
                    'package_id': value.get('package_id'), 'version': value.get('version')}
        if value.get('type') != 'torchaudio-mms-fa':
            raise ValueError(f"unsupported declared alignment model type: {value.get('type')}")
        weights = require_nonempty_weights(contained_file(path, value.get('weights')), label)
        return {'type': 'torchaudio-mms-fa', 'vocabulary': MMS_VOCAB.copy(), 'blank': 0,
                'columns': 28, 'frames': FrameMap(16000, 320, 400), 'normalize': True,
                'files': (declaration, weights), 'input_unit': 'char', 'special_tokens': (),
                'supports_tone_digits': True, 'recommended_smart_extend': True,
                'supports_smart_extend': True, 'package_id': value.get('package_id'), 'version': value.get('version')}
    return _describe_hf(path)


def _describe_hf(path):
    vocab, blank, columns, frames, normalize, files, family, special = _inspect_hf(path)
    mora = family == 'hubert'
    return {'type': 'hubert-mora-ctc' if mora else 'wav2vec2-ctc', 'vocabulary': vocab, 'blank': blank, 'columns': columns,
            'frames': frames, 'normalize': normalize, 'files': files,
            'input_unit': 'mora_token' if mora else 'char', 'special_tokens': special,
            'supports_tone_digits': not mora, 'recommended_smart_extend': mora,
            'supports_smart_extend': True, 'package_id': None, 'version': None}


def inspect_model(path):
    info = describe_model(path)
    return info['vocabulary'], info['blank'], info['columns'], info['frames'], info['normalize']


class MMSFABackend(NextFireBackend):
    _expected_type = 'torchaudio-mms-fa'

    @property
    def description(self):
        return {**super().description, 'adapter': 'torchaudio-mms-fa'}

    def emissions(self, audio, *, cancel=None, event_sink=None):
        if audio.sample_rate != self.frames.sample_rate or audio.samples.shape[0] != 1:
            raise ValueError('acoustic input does not match configured sample rate/channels')
        checkpoint(cancel)
        if not self.frames.count(audio.samples.shape[1]):
            return np.empty((0, 28), np.float32)
        if self._model is None:
            import torch
            from torchaudio.models import wav2vec2_model
            from lazulite._runtime import preserve_random_state
            with preserve_random_state(torch):
                model = wav2vec2_model(
                    extractor_mode='layer_norm', extractor_conv_layer_config=[(512,10,5)]+[(512,3,2)]*4+[(512,2,2)]*2,
                    extractor_conv_bias=True, encoder_embed_dim=1024, encoder_projection_dropout=0.0,
                    encoder_pos_conv_kernel=128, encoder_pos_conv_groups=16, encoder_num_layers=24,
                    encoder_num_heads=16, encoder_attention_dropout=0.0, encoder_ff_interm_features=4096,
                    encoder_ff_interm_dropout=0.1, encoder_dropout=0.0, encoder_layer_norm_first=True,
                    encoder_layer_drop=0.1, aux_num_out=28)
                state = torch.load(self._files[1], map_location='cpu', weights_only=True)
                # Original MMS_FA checkpoint reserves rows 1, 2, 3 for unused symbols.
                if tuple(state['aux.weight'].shape) != (31, 1024) or tuple(state['aux.bias'].shape) != (31,):
                    raise ValueError('MMS_FA requires the original 31-row output head')
                keep = [0] + list(range(4, 31))
                state['aux.weight'] = state['aux.weight'][keep]
                state['aux.bias'] = state['aux.bias'][keep]
                model.load_state_dict(state, strict=True)
                self._model = model.to(self.config.device).eval()
            self._torch = torch
        def forward(y):
            t = self._torch
            with t.inference_mode():
                logits, _ = self._model(t.from_numpy(y).unsqueeze(0).to(self.config.device))
                return logits[0].log_softmax(-1).cpu().numpy()
        return chunked_forward(audio.samples[0], forward, frames=self.frames, vocabulary_size=28,
                               normalize=True, cancel=cancel, event_sink=event_sink)


def open_backend(path, device='cpu'):
    info = describe_model(path)
    if info['type'].startswith('karatimer-'):
        from .karatimer import KaratimerRomajiBackend, KaratimerNestBackend
        cls = {'karatimer-romajiasr': KaratimerRomajiBackend, 'karatimer-nest': KaratimerNestBackend}[info['type']]
    else:
        cls = {'torchaudio-mms-fa': MMSFABackend, 'wav2vec2-ctc': NextFireBackend, 'hubert-mora-ctc': RomajiASRBackend}[info['type']]
    return cls(NextFireConfig(Path(path), device), _info=info)
