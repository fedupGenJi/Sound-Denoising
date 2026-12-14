"""One place to build any model in the project from (arch, kwargs), so every experiment
shares the same training loop, loss and checkpoint format.

arch="dpcrn"  v2 DPCRN (src/model_v2.py), with its ablation switches
arch="v1"     v1 CompactNonCausalCRNUNet (src/model.py) wrapped to waveform in / waveform out:
              raw real/imag STFT in, unbounded complex mask predicted at 129 bins and interpolated to 257,
              one BiGRU across time. Same STFT settings as v2 (n_fft 512, hop 128).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.model import CompactNonCausalCRNUNet
from src.model_v2 import DPCRN, count_params

__all__ = ["V1Net", "build_model", "count_params", "model_from_checkpoint"]


class V1Net(nn.Module):
    def __init__(self, n_fft: int = 512, hop_length: int = 128, base_channels: int = 16, rnn_hidden: int = 64):
        super().__init__()
        self.n_fft, self.hop_length = n_fft, hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.net = CompactNonCausalCRNUNet(in_channels=2, base_channels=base_channels, rnn_hidden=rnn_hidden)

    def stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(wav, self.n_fft, self.hop_length, window=self.window, return_complex=True)

    def istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(spec, self.n_fft, self.hop_length, window=self.window, length=length)

    def forward(self, noisy_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # whole v1 stays in fp32: it is small, and bf16 cuDNN GRUs crashed on this machine
        with torch.autocast(device_type=noisy_wav.device.type, enabled=False):
            length = noisy_wav.shape[-1]
            spec = self.stft(noisy_wav.float())
            m = self.net(torch.stack([spec.real, spec.imag], dim=1))
            est_spec = spec * torch.complex(m[:, 0], m[:, 1])
            return self.istft(est_spec, length), est_spec

    def load_v1_state_dict(self, sd: dict):
        """Load a bare state_dict saved by src/train.py (the original v1 checkpoints)."""
        self.net.load_state_dict(sd)


def build_model(arch: str, **kwargs) -> nn.Module:
    if arch == "dpcrn":
        if "channels" in kwargs:
            kwargs["channels"] = tuple(kwargs["channels"])
        return DPCRN(**kwargs)
    if arch == "v1":
        return V1Net(**kwargs)
    raise ValueError(f"unknown arch {arch!r}")


def model_from_checkpoint(ckpt) -> tuple[nn.Module, str]:
    """Return (model with weights, arch) for any checkpoint this project has written."""
    if isinstance(ckpt, dict) and "model_type" in ckpt:
        arch = ckpt["model_type"]
        model = build_model(arch, **ckpt["model_kwargs"])
        model.load_state_dict(ckpt["model"])
        return model, arch
    model = V1Net()  # original v1: bare state_dict from src/train.py
    model.load_v1_state_dict(ckpt)
    return model, "v1"
