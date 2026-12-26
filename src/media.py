"""Clean any audio or video file: ffmpeg reads and writes it, the model works on 16 kHz audio in between.

- stereo stays stereo (two identical channels are cleaned once); more than two channels are mixed to stereo
- the voice keeps its original loudness; very quiet or loud recordings are brought into the model's range and back
- video is copied without re-encoding, only the sound is replaced
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.auto import frame_db, noise_below_voice

SR = 16000
TIMEOUT_S = 600  # for one ffmpeg run
# plain media containers only: playlist formats could point ffmpeg at other files
FORMATS = "mov,matroska,wav,w64,mp3,flac,ogg,avi,aac,asf,mpegts,mpeg,aiff,amr,caf,flv"
SAFE = ["-protocol_whitelist", "file", "-format_whitelist", FORMATS]  # for files from strangers


class MediaError(Exception):
    """A problem with the file, worded for the person who uploaded it."""


@dataclass
class Info:
    duration: float
    sample_rate: int
    channels: int
    has_video: bool


def _run(cmd: list) -> bytes:
    try:
        r = subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} took longer than {TIMEOUT_S} s") from None
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-600:] or f"{cmd[0]} failed")
    return r.stdout


def _too_long(seconds: float, max_minutes: float) -> MediaError:
    return MediaError(f"This file is {seconds / 60:.0f} minutes long. The limit is {max_minutes:g} minutes.")


def probe(path: Path, max_minutes: float = 30) -> Info:
    try:
        d = json.loads(_run(["ffprobe", "-v", "error", *SAFE, "-show_streams", "-show_format", "-of", "json", path]))
    except FileNotFoundError:
        raise MediaError("ffmpeg is not installed. Install it, then start the app again.") from None
    except RuntimeError:
        raise MediaError("This file can't be read. Use an audio or video file such as MP3, WAV, M4A, MP4 or MOV.") from None
    audio = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    if audio is None:
        raise MediaError("This file has no sound in it.")
    video = any(s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic") for s in d["streams"])
    duration = float(d["format"].get("duration") or audio.get("duration") or 0)
    if duration > max_minutes * 60 + 1:
        raise _too_long(duration, max_minutes)
    return Info(duration, min(int(audio["sample_rate"]), 48000), min(int(audio["channels"]), 2), video)


def _decode(src: Path, dst: Path, info: Info, rate: int, fmt: list, max_minutes: float) -> None:
    # in a video the sound can start late; padding from time 0 keeps it in step with the picture
    sync = ["-af", "aresample=async=1:first_pts=0"] if info.has_video else []
    _run(["ffmpeg", "-v", "error", "-y", *SAFE, "-i", src, "-map", "0:a:0", "-vn", *sync,
          "-t", max_minutes * 60 + 5, "-ac", info.channels, "-ar", rate, *fmt, dst])


def _write_wav(x: np.ndarray, dst: Path, rate: int) -> None:
    raw = dst.with_suffix(".f32")
    x.astype(np.float32).tofile(raw)
    _run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", SR, "-ac", x.shape[1], "-i", raw, "-ar", rate, "-c:a", "pcm_s16le", dst])
    raw.unlink()


def clean_audio(x: np.ndarray, cleaner, progress=lambda share: None) -> tuple[np.ndarray, dict]:
    """x: [samples, channels] at 16 kHz -> (cleaned at the original loudness, what the cleaner chose)."""
    if len(x) < 320 or np.max(np.abs(x)) < 1e-4:
        raise MediaError("This recording is silent.")
    level = max(np.percentile(frame_db(x[:, c]), 95) for c in range(x.shape[1]))
    gain = float(10 ** ((np.clip(level, -35, -15) - level) / 20))
    same = x.shape[1] == 2 and np.max(np.abs(x[:, 0] - x[:, 1])) < 1e-4
    y, choice = cleaner((x[:, :1] if same else x) * gain, progress)
    y = np.repeat(y, 2, axis=1) if same else y
    y = y / gain
    return y * min(1.0, 0.99 / (float(np.max(np.abs(y))) + 1e-9)), choice


def process(src: Path, folder: Path, cleaner, progress=lambda share: None, max_minutes: float = 30) -> dict:
    """Writes original.wav and clean.wav to folder and returns what the page needs to show."""
    info = probe(src, max_minutes)
    raw = folder / "input.f32"
    try:
        _decode(src, raw, info, SR, ["-f", "f32le"], max_minutes)
        _decode(src, folder / "original.wav", info, info.sample_rate, ["-c:a", "pcm_s16le"], max_minutes)
    except RuntimeError:
        raise MediaError("The sound in this file can't be read. The file may be damaged.") from None
    x = np.fromfile(raw, np.float32).reshape(-1, info.channels)
    raw.unlink()
    if len(x) / SR > max_minutes * 60 + 1:  # some files don't state their length
        raise MediaError(f"This file is longer than {max_minutes:g} minutes, which is the limit.")
    progress(0.1)
    clean, choice = clean_audio(x, cleaner, lambda s: progress(0.1 + 0.8 * s))
    _write_wav(clean, folder / "clean.wav", info.sample_rate)
    progress(0.95)
    mono = [v.mean(axis=1) for v in (x, clean)]
    return {"duration": len(x) / SR, "video": info.has_video, "quieter": quieter_in_gaps(*mono), "choice": choice, "print": voice_print(mono)}


def quieter_in_gaps(noisy: np.ndarray, clean: np.ndarray) -> int | None:
    """How many dB quieter the gaps between words became; None without enough gaps."""
    before, after = noise_below_voice(noisy, clean), noise_below_voice(clean, clean)
    return None if before is None else round(after - before)


def voice_print(signals: list[np.ndarray], cols: int = 900, rows: int = 96, n_fft: int = 512) -> dict:
    """Small spectrograms (0-255, all on one scale) of equally long signals. Rows are spaced so that speech gets most room."""
    n = len(signals[0])
    cols = min(cols, max(1, n // 128))
    edges = np.linspace(0, n, cols + 1).astype(int)
    warp = np.linspace(np.log(1 + 60 / 700), np.log(1 + 8000 / 700), rows + 1)  # mel spacing
    band = np.clip(np.digitize(np.fft.rfftfreq(n_fft, 1 / SR), 700 * (np.exp(warp) - 1)) - 1, -1, rows - 1)
    centre = (700 * (np.exp((warp[1:] + warp[:-1]) / 2) - 1)) / (SR / n_fft)
    count = np.bincount(band[band >= 0], minlength=rows)
    win = np.hanning(n_fft).astype(np.float32)
    layers = []
    for x in signals:
        x = np.pad(x, (n_fft // 2, n_fft))
        out = np.empty((cols, rows), np.float32)
        for c in range(cols):
            starts = np.linspace(edges[c], max(edges[c], edges[c + 1] - 1), min(12, 1 + (edges[c + 1] - edges[c]) // 128)).astype(int)
            p = np.mean(np.abs(np.fft.rfft(np.stack([x[s: s + n_fft] for s in starts]) * win)) ** 2, axis=0)
            wide = np.bincount(band[band >= 0], weights=p[band >= 0], minlength=rows) / np.maximum(count, 1)
            out[c] = np.where(count > 1, wide, np.interp(centre, np.arange(len(p)), p))
        layers.append(10 * np.log10(out + 1e-10))
    top = np.percentile(layers[1], 99.7)
    pack = lambda v: np.clip((v - top + 62) / 62 * 255, 0, 255).astype(np.uint8).tobytes().hex()
    return {"cols": cols, "rows": rows, "layers": [pack(v) for v in layers]}


def export(src: Path, folder: Path, kind: str) -> Path:
    """The file to download: kind is wav, mp3 or video. Made on first use."""
    wav = folder / "clean.wav"
    if kind == "wav":
        return wav
    if kind == "mp3":
        out, cmd = folder / "clean.mp3", ["-i", wav, "-c:a", "libmp3lame", "-q:a", "2"]
    else:
        ext = {".mp4": ".mp4", ".m4v": ".mp4", ".mov": ".mov", ".webm": ".webm"}.get(src.suffix.lower(), ".mkv")
        codec = ["-c:a", "libopus", "-b:a", "160k", "-ar", "48000"] if ext == ".webm" else ["-c:a", "aac", "-b:a", "192k"]
        out = folder / f"clean{ext}"
        cmd = [*SAFE, "-i", src, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *codec, "-map_metadata", "0"]
        cmd += ["-movflags", "+faststart"] if ext in (".mp4", ".mov") else []
    if not out.exists():
        tmp = out.with_name("part_" + out.name)
        _run(["ffmpeg", "-v", "error", "-y", *cmd, tmp])
        tmp.replace(out)
    return out
