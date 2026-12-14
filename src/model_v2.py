"""DPCRN-style speech enhancer (v2): waveform in, waveform out.

Changes compared with CompactNonCausalCRNUNet (v1) and why they help with spiky, non-constant noise:

1. Power-law compressed input (|X|^0.3 with the noisy phase, plus compressed magnitude):
   quiet speech and loud bursts end up in a similar numeric range, so a burst does not swamp the features.
2. Dual-path recurrent bottleneck: one BiGRU runs across frequency inside every frame, one runs across time
   inside every band. A burst is broadband and short; the frequency path sees the whole burst in that frame,
   the time path compares it with the noise before and after.
3. Full-resolution decoder: the mask is predicted at all 257 bins. v1 predicted it at 129 bins and
   interpolated, which smears the mask between speech harmonics and lets noise through there.
4. Bounded complex mask: |M| = tanh(|m|) <= 1, phase free. The model can only attenuate, so unseen
   audio cannot be amplified and the gate between words can close fully.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, cin: int, cout: int, stride=(1, 1)):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, (3, 3), stride=stride, padding=(1, 1), bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.PReLU(cout)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class EncoderBlock(nn.Module):
    """Downsample frequency by 2 (F -> (F-1)/2 + 1), keep time."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.down = ConvBNAct(cin, cout, stride=(2, 1))
        self.conv = ConvBNAct(cout, cout)

    def forward(self, x):
        return self.conv(self.down(x))


class DecoderBlock(nn.Module):
    """Concatenate skip at the current scale, refine, then upsample frequency (F -> 2F - 1)."""

    def __init__(self, cin: int, cskip: int, cout: int, upsample: bool = True):
        super().__init__()
        self.refine = ConvBNAct(cin + cskip, cout)
        self.upsample = upsample
        if upsample:
            self.up = nn.ConvTranspose2d(cout, cout, (3, 3), stride=(2, 1), padding=(1, 1), bias=False)
            self.bn = nn.BatchNorm2d(cout)
            self.act = nn.PReLU(cout)

    def forward(self, x, skip):
        x = self.refine(torch.cat([x, skip], dim=1))
        if self.upsample:
            x = self.act(self.bn(self.up(x)))
        return x


class DualPathBlock(nn.Module):
    """freq_rnn=False drops the across-frequency GRU (time-only ablation, like v1's bottleneck)."""

    def __init__(self, channels: int, hidden: int, freq_rnn: bool = True):
        super().__init__()
        self.freq_rnn = freq_rnn
        if freq_rnn:
            self.intra = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
            self.intra_fc = nn.Linear(2 * hidden, channels)
            self.intra_ln = nn.LayerNorm(channels)
        self.inter = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.inter_fc = nn.Linear(2 * hidden, channels)
        self.inter_ln = nn.LayerNorm(channels)

    def forward(self, x):  # [B, C, F, T]
        # GRUs stay in fp32: cuDNN bf16 RNN kernels crash on large batches (seen on torch 2.15 / RTX 4060)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._forward(x.float())

    MAX_RNN_BATCH = 2048  # very large cuDNN GRU batches crashed the process on this machine

    def _rnn(self, rnn: nn.GRU, seq: torch.Tensor) -> torch.Tensor:
        if seq.shape[0] <= self.MAX_RNN_BATCH:
            return rnn(seq.contiguous())[0]
        return torch.cat([rnn(s.contiguous())[0] for s in seq.split(self.MAX_RNN_BATCH, dim=0)], dim=0)

    def _forward(self, x):
        b, c, f, t = x.shape
        if self.freq_rnn:  # across frequency, per frame
            h = x.permute(0, 3, 2, 1).reshape(b * t, f, c)
            h = self.intra_ln(self.intra_fc(self._rnn(self.intra, h)))
            x = x + h.reshape(b, t, f, c).permute(0, 3, 2, 1)
        # across time, per band
        h = x.permute(0, 2, 3, 1).reshape(b * f, t, c)
        h = self.inter_ln(self.inter_fc(self._rnn(self.inter, h)))
        x = x + h.reshape(b, f, t, c).permute(0, 3, 1, 2)
        return x


def compress(spec: torch.Tensor, p: float = 0.3) -> torch.Tensor:
    """|X|^p * exp(j angle X) for a complex tensor."""
    mag = spec.abs().clamp_min(1e-8)
    return spec * mag.pow(p - 1)


class DPCRN(nn.Module):
    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 128,
        channels: tuple[int, int, int, int] = (32, 32, 48, 64),
        rnn_hidden: int = 96,
        num_dp_blocks: int = 2,
        compress_power: float = 0.3,
        mask: str = "bounded",
        freq_rnn: bool = True,
    ):
        """Ablation switches: compress_power=1.0 feeds the raw spectrum, mask="unbounded" lets the
        complex mask take any value (like v1), freq_rnn=False keeps only the across-time GRUs."""
        super().__init__()
        if mask not in ("bounded", "unbounded"):
            raise ValueError(mask)
        self.n_fft, self.hop_length, self.p, self.mask_mode = n_fft, hop_length, compress_power, mask
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        c0, c1, c2, c3 = channels

        self.enc0 = nn.Sequential(ConvBNAct(3, c0), ConvBNAct(c0, c0))  # F 257
        self.enc1 = EncoderBlock(c0, c1)  # 129
        self.enc2 = EncoderBlock(c1, c2)  # 65
        self.enc3 = EncoderBlock(c2, c3)  # 33
        self.dp = nn.Sequential(*[DualPathBlock(c3, rnn_hidden, freq_rnn) for _ in range(num_dp_blocks)])
        self.dec3 = DecoderBlock(c3, c3, c2)  # 33 -> 65
        self.dec2 = DecoderBlock(c2, c2, c1)  # 65 -> 129
        self.dec1 = DecoderBlock(c1, c1, c0)  # 129 -> 257
        self.dec0 = DecoderBlock(c0, c0, c0, upsample=False)
        self.mask_out = nn.Conv2d(c0, 2, kernel_size=1)

    # ---- signal helpers
    def stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(wav, self.n_fft, self.hop_length, window=self.window, return_complex=True)

    def istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(spec, self.n_fft, self.hop_length, window=self.window, length=length)

    def forward(self, noisy_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """noisy_wav [B, L] -> (enhanced wav [B, L], enhanced complex STFT [B, F, T])."""
        length = noisy_wav.shape[-1]
        spec = self.stft(noisy_wav.float())
        comp = compress(spec, self.p) if self.p != 1.0 else spec
        feat = torch.stack([comp.real, comp.imag, comp.abs()], dim=1)  # [B, 3, F, T]

        s0 = self.enc0(feat)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        h = self.dp(s3)
        h = self.dec3(h, s3)
        h = self.dec2(h, s2)
        h = self.dec1(h, s1)
        h = self.dec0(h, s0)
        m = self.mask_out(h).float()  # [B, 2, F, T]

        mr, mi = m[:, 0], m[:, 1]
        if self.mask_mode == "bounded":
            mag = torch.sqrt(mr * mr + mi * mi + 1e-8)
            scale = torch.tanh(mag) / mag
            mr, mi = mr * scale, mi * scale
        mask = torch.complex(mr, mi)
        est_spec = spec * mask
        return self.istft(est_spec, length), est_spec


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
