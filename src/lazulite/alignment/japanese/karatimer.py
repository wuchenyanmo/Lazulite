"""Independent Karatimer v2.0 acoustic readers; no upstream runtime or downloads."""
import json
import numpy as np
from lazulite.events import checkpoint
from .backend import NextFireBackend, chunked_forward


class KaratimerRomajiBackend(NextFireBackend):
    _expected_type = 'karatimer-romajiasr'

    def _load_model(self, torch):
        from transformers import HubertConfig, HubertModel
        from safetensors.torch import load_file
        from .karatimer_network import voice_head
        from torch import nn

        class Reader(nn.Module):
            def __init__(reader):
                super().__init__()
                cfg = json.loads((self.config.model_path / 'config.json').read_text(encoding='utf-8'))
                reader.encoder = HubertModel(HubertConfig(**cfg))
                reader.tokens = nn.Linear(768, 161)
                reader.voice = voice_head(768)
                # Preserved from the upstream split even though Romaji CTC does not use English logits.
                from .karatimer_network import english_head
                reader.english = english_head(768)

        with torch.device('meta'):
            model = Reader()
        state = load_file(str(self._files[1]))
        # The released side reader omits HuBERT's unused spec-augmentation parameter.
        missing, extra = model.load_state_dict(state, strict=False, assign=True)
        allowed = {'encoder.masked_spec_embed'}
        if set(missing) - allowed or extra:
            raise ValueError(f'Karatimer RomajiASR weight layout mismatch: missing={missing}, extra={extra}')
        if 'encoder.masked_spec_embed' in missing:
            model.encoder.masked_spec_embed = nn.Parameter(torch.zeros(768), requires_grad=False)
        return model.float().requires_grad_(False)

    def emissions(self, audio, *, cancel=None, event_sink=None):
        if audio.sample_rate != 16000 or audio.samples.shape[0] != 1:
            raise ValueError('Karatimer RomajiASR requires 16 kHz mono')
        if self.frames.count(audio.samples.shape[1]) == 0:
            self.timing_evidence = {'voice': np.empty((0, 2), np.float32)}
            return np.empty((0, self.vocabulary_size), np.float32)
        if self._model is None:
            import torch
            from lazulite._runtime import preserve_random_state
            self._torch = torch
            with preserve_random_state(torch):
                self._model = self._load_model(torch).to(self.config.device).eval()
        def forward(y):
            t = self._torch
            with t.inference_mode():
                hidden = self._model.encoder(t.from_numpy(y).unsqueeze(0).to(self.config.device)).last_hidden_state
                lp = self._model.tokens(hidden).log_softmax(-1)[0].cpu().numpy()
                voice = self._model.voice(hidden.transpose(1, 2)).sigmoid()[0, :, [0, 2]].cpu().numpy()
            return np.concatenate([lp, voice], axis=1)
        output = chunked_forward(audio.samples[0], forward, frames=self.frames, vocabulary_size=163,
                                 normalize=False, cancel=cancel, event_sink=event_sink)
        self.timing_evidence = {'voice': output[:, 161:]}
        return output[:, :161]

    def close(self):
        self.timing_evidence = None
        super().close()


def slice_audio(audio):
    """Upstream 14-second windows, ten-second steps, including the final full window."""
    total = len(audio)
    frames = total // 320
    starts = list(range(0, max(1, total - 224000 + 1), 160000))
    if starts[-1] + 224000 < total:
        last = max(0, total - 224000)
        if last > starts[-1]:
            starts.append(last)
    return starts, [audio[start:start + 224000] for start in starts], frames


class KaratimerNestBackend(NextFireBackend):
    _expected_type = 'karatimer-nest'

    def _load_model(self, torch):
        from safetensors.torch import load_file
        from .karatimer_network import MainReader, relative_positions
        with torch.device('meta'):
            model = MainReader()
        model.load_state_dict(load_file(str(self._files[1])), strict=True, assign=True)
        model.encoder.register_buffer('positions', relative_positions(), persistent=False)
        # Released encoder weights use bfloat16; only CUDA runs under autocast.
        if torch.device(self.config.device).type != 'cuda':
            model = model.float()
        return model.requires_grad_(False)

    @property
    def input_resources(self):
        return {'english': str(self.config.model_path / 'english.tsv.gz')}

    def emissions(self, audio, *, cancel=None, event_sink=None):
        if audio.sample_rate != 16000 or audio.samples.shape[0] != 1:
            raise ValueError('Karatimer NEST requires 16 kHz mono')
        if self.frames.count(audio.samples.shape[1]) == 0:
            self.timing_evidence = {
                'voice': np.empty((0, 2), np.float32),
                'vowels': np.empty((0, 8), np.float32),
                'kana': np.empty((0, 83), np.float32),
                'english': np.empty((0, 40), np.float32),
            }
            return np.empty((0, self.vocabulary_size), np.float32)
        import torch
        if self._model is None:
            from lazulite._runtime import preserve_random_state
            with preserve_random_state(torch):
                self._model = self._load_model(torch).to(self.config.device).eval()
        starts, clips, count = slice_audio(audio.samples[0])
        all_kana, all_english, all_voice, all_vowel = [np.zeros((count, size), np.float32) for size in (83, 40, 2, 8)]
        covered = np.zeros(count, np.float32)
        device = torch.device(self.config.device)
        for i, (start, clip) in enumerate(zip(starts, clips)):
            checkpoint(cancel, event_sink, 'acoustic', i, len(clips))
            with torch.inference_mode():
                kana, english, voice, vowel = self._model([clip], device, torch.bfloat16)
            values = [kana[0].log_softmax(-1).cpu().numpy(), english[0].log_softmax(-1).cpu().numpy(),
                      voice[0, :, [0, 2]].cpu().numpy(), vowel[0].cpu().numpy()]
            # Same center-window averaging policy as v2.0 stitch.
            base = int(round(start / 320))
            lo = 100 if i else 0
            hi = len(values[0]) - (100 if i < len(clips) - 1 else 0)
            lo, hi = min(lo, len(values[0])), min(hi, count - base)
            if hi > lo:
                for output, value in zip((all_kana, all_english, all_voice, all_vowel), values):
                    output[base + lo:base + hi] += value[lo:hi]
                covered[base + lo:base + hi] += 1
        if not (covered > 0).all():
            raise ValueError('Karatimer NEST acoustic window stitching left uncovered frames')
        for value in (all_kana, all_english, all_voice, all_vowel):
            value /= covered[:, None]
        all_kana -= np.logaddexp.reduce(all_kana, axis=1)[:, None]
        all_english -= np.logaddexp.reduce(all_english, axis=1)[:, None]
        # A shared blank clock supports mixed kana/English CTC without confusing their heads.
        ratios = np.concatenate([np.zeros((count, 1), np.float32), all_kana[:, 1:] - all_kana[:, :1],
                                 all_english[:, 1:] - all_english[:, :1]], axis=1)
        quiet = all_voice[:, 0] < .15
        ratios[quiet, 1:] += (-5 * (1 - all_voice[quiet, 0] / .15))[:, None]
        lp = ratios - np.logaddexp.reduce(ratios, axis=1)[:, None]
        self.timing_evidence = {'voice': all_voice, 'vowels': all_vowel, 'kana': all_kana, 'english': all_english}
        return lp

    def close(self):
        self.timing_evidence = None
        super().close()
