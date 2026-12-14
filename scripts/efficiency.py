"""Model size and speed for the paper: parameters, compute per second of audio, real-time factor.

    python -m scripts.efficiency --model v1=checkpoints/best.pt --model v2=checkpoints_v2/best.pt --runs-dir runs

Compute = convolution/linear MACs counted by torch's FlopCounterMode plus GRU MACs counted analytically
(3 gates x (input x hidden + hidden x hidden) per step and direction), for 1 s of 16 kHz audio.
RTF = processing time / audio duration for a 10 s clip (lower is faster; < 1 is faster than real time),
median of --repeats runs after a warm-up. Both models are bidirectional (offline): they need the whole clip.
"""
from __future__ import annotations

import argparse
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from src.models import count_params, model_from_checkpoint


def gru_macs(model: nn.Module, x: torch.Tensor) -> int:
    total = 0
    hooks = []

    def hook(mod: nn.GRU, inp, _out):
        nonlocal total
        seq = inp[0]
        b, t = (seq.shape[0], seq.shape[1]) if mod.batch_first else (seq.shape[1], seq.shape[0])
        dirs = 2 if mod.bidirectional else 1
        total += dirs * b * t * 3 * (mod.input_size * mod.hidden_size + mod.hidden_size * mod.hidden_size)

    for m in model.modules():
        if isinstance(m, nn.GRU):
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return total


def conv_linear_macs(model: nn.Module, x: torch.Tensor) -> int:
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
        model(x)
    return fc.get_total_flops() // 2


def rtf(model: nn.Module, device: torch.device, seconds: float, repeats: int) -> float:
    x = torch.randn(1, int(16000 * seconds), device=device) * 0.05
    times = []
    with torch.no_grad():
        model(x)  # warm-up
        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
    return statistics.median(times) / seconds


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print some symbols
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=[], help="name=checkpoint")
    p.add_argument("--runs-dir", type=Path, default=None, help="one model per distinct architecture setting found in runs")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--no-cpu", action="store_true")
    p.add_argument("--out", type=Path, default=Path("eval/tables/efficiency.md"))
    a = p.parse_args()
    torch.set_num_threads(a.cpu_threads)

    models = {k: Path(v) for k, v in (s.split("=", 1) for s in a.model)}
    if a.runs_dir:
        seen = set()
        for run in sorted(a.runs_dir.glob("*/")):
            ck = run / "best.pt"
            if not ck.exists():
                continue
            c = torch.load(ck, map_location="cpu", weights_only=False)
            key = (c["model_type"], str(sorted(c["model_kwargs"].items())))
            if key not in seen:
                seen.add(key)
                models[run.name.rsplit("_s", 1)[0]] = ck

    gpu = torch.device("cuda") if torch.cuda.is_available() else None
    rows = []
    for name, path in models.items():
        model, arch = model_from_checkpoint(torch.load(path, map_location="cpu", weights_only=False))
        model.eval()
        one_s = torch.randn(1, 16000) * 0.05
        macs = conv_linear_macs(model, one_s) + gru_macs(model, one_s)
        r = {"model": name, "arch": arch, "params": count_params(model), "gmacs_per_s": macs / 1e9}
        r["rtf_cpu"] = None if a.no_cpu else rtf(model, torch.device("cpu"), a.seconds, a.repeats)
        if gpu:
            r["rtf_gpu"] = rtf(model.to(gpu), gpu, a.seconds, a.repeats)
        rows.append(r)
        print(r, flush=True)

    dev = f"GPU: {torch.cuda.get_device_name(0)}" if gpu else "no GPU"
    cpu = f"CPU: {platform.processor() or platform.machine()}, {a.cpu_threads} threads"
    md = ["| Model | Parameters | GMAC per s of audio | RTF CPU | RTF GPU |", "|---|---|---|---|---|"]
    for r in rows:
        cpu_s = "–" if r["rtf_cpu"] is None else "%.3f" % r["rtf_cpu"]
        gpu_s = "–" if r.get("rtf_gpu") is None else "%.4f" % r["rtf_gpu"]
        md.append(f"| {r['model']} | {r['params']:,} | {r['gmacs_per_s']:.2f} | {cpu_s} | {gpu_s} |")
    md += ["", f"{dev}; {cpu}; torch {torch.__version__}. RTF on a {a.seconds:g} s clip, median of {a.repeats}. "
           "Both architectures are non-causal (bidirectional GRUs): offline processing only, no streaming."]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
