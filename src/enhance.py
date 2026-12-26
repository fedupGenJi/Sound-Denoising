"""Load any project checkpoint (original v1, v2, or an experiment run) and denoise a 16 kHz waveform
with overlap-add chunking."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models import model_from_checkpoint


class Enhancer:
    def __init__(self, model: torch.nn.Module, kind: str, device: torch.device, name: str):
        self.model, self.kind, self.device, self.name = model.eval(), kind, device, name

    @torch.no_grad()
    def _run(self, seg: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).to(self.device).unsqueeze(0)
        use_bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            y, _ = self.model(x)
        return y.float().squeeze(0).cpu().numpy()

    def __call__(self, wav: np.ndarray, sr: int = 16000, chunk_s: float = 20.0, overlap_s: float = 1.0,
                 progress=None) -> np.ndarray:
        """Whole file if shorter than chunk_s, else overlapping chunks joined with a linear crossfade.
        progress, if given, is called with the finished share (0-1) after every chunk."""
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
            if progress:
                progress(end / n)
            if end == n:
                break
        return (out / np.maximum(weight, 1e-8)).astype(np.float32)


def load_enhancer(path: Path | str, device: torch.device | None = None, name: str | None = None) -> Enhancer:
    path = Path(path)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model, arch = model_from_checkpoint(ckpt)
    kind = "v2" if arch == "dpcrn" else "v1"
    return Enhancer(model.to(device), kind, device, name or f"{kind}:{path.parent.name}/{path.name}")
