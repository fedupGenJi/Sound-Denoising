"""Load any project checkpoint (v1 or v2) and denoise a 16 kHz waveform with overlap-add chunking."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.model import CompactNonCausalCRNUNet
from src.model_v2 import DPCRN


class Enhancer:
    def __init__(self, model: torch.nn.Module, kind: str, device: torch.device, name: str, n_fft=512, hop_length=128):
        self.model, self.kind, self.device, self.name = model.eval(), kind, device, name
        self.n_fft, self.hop = n_fft, hop_length
        self.window = torch.hann_window(n_fft, device=device)

    @torch.no_grad()
    def _run(self, seg: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).to(self.device).unsqueeze(0)
        if self.kind == "v2":
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                y, _ = self.model(x)
            return y.float().squeeze(0).cpu().numpy()
        spec = torch.stft(x, self.n_fft, self.hop, window=self.window, return_complex=True)
        feat = torch.stack([spec.real, spec.imag], dim=1)
        m = self.model(feat)
        est = torch.complex(feat[:, 0] * m[:, 0] - feat[:, 1] * m[:, 1], feat[:, 0] * m[:, 1] + feat[:, 1] * m[:, 0])
        y = torch.istft(est, self.n_fft, self.hop, window=self.window, length=x.shape[-1])
        return y.squeeze(0).cpu().numpy()

    def __call__(self, wav: np.ndarray, sr: int = 16000, chunk_s: float = 20.0, overlap_s: float = 1.0) -> np.ndarray:
        """Whole file if shorter than chunk_s, else overlapping chunks joined with a linear crossfade."""
        n = len(wav)
        if n == 0:
            return wav.astype(np.float32)
        chunk, ov = int(chunk_s * sr), int(overlap_s * sr)
        if n <= chunk:
            return self._run(wav)
        out = np.zeros(n, np.float64)
        weight = np.zeros(n, np.float64)
        step = chunk - ov
        for start in range(0, n, step):
            end = min(start + chunk, n)
            y = self._run(wav[start:end])
            w = np.ones(end - start)
            if start > 0:
                r = min(ov, end - start)
                w[:r] = np.linspace(0, 1, r)
            if end < n:
                w[-ov:] = np.minimum(w[-ov:], np.linspace(1, 0, ov))
            out[start:end] += y * w
            weight[start:end] += w
            if end == n:
                break
        return (out / np.maximum(weight, 1e-8)).astype(np.float32)


def load_enhancer(path: Path | str, device: torch.device | None = None, name: str | None = None) -> Enhancer:
    path = Path(path)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("model_type") == "dpcrn":
        model = DPCRN(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["model"])
        kind = "v2"
    else:  # v1 checkpoints are a bare state_dict
        model = CompactNonCausalCRNUNet().to(device)
        model.load_state_dict(ckpt)
        kind = "v1"
    return Enhancer(model, kind, device, name or f"{kind}:{path.parent.name}/{path.name}")
