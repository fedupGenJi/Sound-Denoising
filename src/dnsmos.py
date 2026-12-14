"""DNSMOS P.835 (SIG, BAK, OVRL): a no-reference quality estimate for audio without a clean reference.

Port of the SIG/BAK/OVRL part of microsoft/DNS-Challenge DNSMOS/dnsmos_local.py (non-personalized model):
9.01 s windows with a 1 s hop over 16 kHz audio (short clips are repeated to fill a window), raw scores
mapped through the published polynomials, then averaged over windows. The P.808 score is not included
(it needs librosa mel features).

Model file: data/downloads/dnsmos/sig_bak_ovr.onnx, from
https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 16000
INPUT_LENGTH = 9.01
DEFAULT_MODEL = Path("data/downloads/dnsmos/sig_bak_ovr.onnx")

_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


class DNSMOS:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL, threads: int = 2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, audio_16k: np.ndarray) -> dict:
        audio = np.asarray(audio_16k, np.float32)
        n_len = int(INPUT_LENGTH * SR)
        while len(audio) < n_len:
            audio = np.append(audio, audio)
        num_hops = int(np.floor(len(audio) / SR) - INPUT_LENGTH) + 1
        sig, bak, ovr = [], [], []
        for i in range(num_hops):
            seg = audio[int(i * SR): int((i + INPUT_LENGTH) * SR)]
            if len(seg) < n_len:
                continue
            s, b, o = self.sess.run(None, {self.input_name: seg[np.newaxis, :]})[0][0]
            sig.append(_P_SIG(s))
            bak.append(_P_BAK(b))
            ovr.append(_P_OVR(o))
        return {"dnsmos_sig": float(np.mean(sig)), "dnsmos_bak": float(np.mean(bak)), "dnsmos_ovrl": float(np.mean(ovr))}
