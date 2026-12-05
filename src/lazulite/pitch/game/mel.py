# Adapted from openvpi/GAME v1.0.0 (Team OpenVPI, MIT). See THIRD_PARTY_LICENSES.
import torch
from torch.nn import functional as F
from torchaudio.functional import melscale_fbanks


class MelSpectrogram(torch.nn.Module):
    def __init__(self, *, sample_rate, n_mels, n_fft, win_length, hop_length, fmin, fmax, clip_val):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.clip_val = clip_val
        basis = melscale_fbanks(n_fft // 2 + 1, fmin, fmax, n_mels, sample_rate,
                               norm='slaney', mel_scale='slaney').T.contiguous()
        self.register_buffer('mel_basis', basis, persistent=False)
        self.register_buffer('window', torch.hann_window(win_length), persistent=False)

    def forward(self, waveform):
        padding = self.win_length - self.hop_length
        waveform = F.pad(waveform, (padding // 2, (padding + 1) // 2), mode='reflect')
        options = dict(hop_length=self.hop_length, win_length=self.win_length, center=False, return_complex=True)
        try:
            spectrum = torch.stft(waveform, self.n_fft, window=self.window, **options)
        except RuntimeError:
            if waveform.device.type == 'cpu': raise
            spectrum = torch.stft(waveform.cpu(), self.n_fft, window=self.window.cpu(), **options).to(waveform.device)
        amplitude = spectrum.abs()
        return (self.mel_basis @ amplitude).clamp_min(self.clip_val).log()
