"""Check the hosted web app from the outside, the way a visitor's browser uses it.

    python -m scripts.test_webapp --url http://127.0.0.1:7860 --voice voice.wav [--longest]
    python -m scripts.test_webapp --image puremic.tar      check a "docker save" file for damaged layers

The app must be running with --public. Test files are made from the voice recording and generated noise, so
ffmpeg is needed. Nothing else is: only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

NOISE = "anoisesrc=color=pink:amplitude=0.05:seed=1:sample_rate=16000"
failed = []


def check(ok: bool, text: str) -> None:
    print(("ok    " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        failed.append(text)


def run(*cmd) -> str:
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


def ffmpeg(*args) -> None:
    run("ffmpeg", "-v", "error", "-y", "-threads", 2, *args)


# ---- the image
def check_image(path: Path) -> None:
    """Every blob must match its name, and every layer the image lists must unpack to the right content."""
    names, contents, layers = set(), set(), []
    with tarfile.open(path) as tar:
        for m in tar:
            if not (m.isfile() and m.name.startswith("blobs/sha256/")):
                continue
            data = tar.extractfile(m).read()
            name, digest = m.name.rsplit("/", 1)[1], hashlib.sha256(data).hexdigest()
            names.add(name)
            if name != digest:
                check(False, f"{name[:12]} does not match its checksum")
            contents.add(digest)
            if data[:2] == b"\x1f\x8b":
                try:
                    contents.add(hashlib.sha256(gzip.decompress(data)).hexdigest())
                except (OSError, EOFError) as e:
                    check(False, f"{name[:12]} does not unpack: {e}")
            elif data[:1] == b"{":
                info = json.loads(data)
                if info.get("architecture") == "amd64" and "rootfs" in info:
                    layers = [d.split(":")[1] for d in info["rootfs"]["diff_ids"]]
    check(bool(layers) and all(d in contents for d in layers), f"all {len(layers)} layers are intact")


# ---- the running app
class Site:
    def __init__(self, url: str):
        self.secure, self.host = urlsplit(url).scheme == "https", urlsplit(url).netloc

    def ask(self, method: str, path: str, body=None, headers=None):
        c = (http.client.HTTPSConnection if self.secure else http.client.HTTPConnection)(self.host, timeout=120)
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def add(self, file: Path, visitor: str):
        status, data = self.ask("POST", "/jobs", file.read_bytes(), {"X-File-Name": file.name, "X-Forwarded-For": visitor})
        return status, json.loads(data)

    def clean(self, file: Path, timeout: float = 600) -> dict:
        start = time.time()
        status, job = self.add(file, "192.0.2.1")
        while status == 201 and job["state"] not in ("done", "failed"):
            if time.time() - start > timeout:
                raise SystemExit(f"{file.name} was not finished after {timeout:.0f} s")
            time.sleep(0.2)
            job = json.loads(self.ask("GET", f"/jobs/{job['id']}")[1])
        job["seconds"] = time.time() - start
        return job


def picture(file: Path) -> tuple[str, str]:
    """Checksum of the untouched picture data, and how the player should turn it."""
    md5 = run("ffmpeg", "-v", "error", "-i", file, "-map", "0:v:0", "-c", "copy", "-f", "md5", "-")
    turn = run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data=rotation", "-of", "csv=p=0", file)
    return md5.strip(), turn.strip().strip(",")


def make_files(voice: Path, d: Path, longest: bool) -> dict[str, Path]:
    f = {n: d / n for n in ("noisy.wav", "stereo.mp3", "clip.mp4", "phone.mov", "too_long.mp3", "broken.mp3")}
    ffmpeg("-i", voice, "-f", "lavfi", "-i", NOISE, "-filter_complex",
           "[0:a]aresample=16000,aformat=channel_layouts=mono,loudnorm=I=-20,aresample=16000,apad=pad_dur=1[v];"
           "[v][1:a]amix=inputs=2:duration=first:normalize=0", "-t", 20, f["noisy.wav"])
    ffmpeg("-stream_loop", 2, "-i", f["noisy.wav"], "-ac", 2, "-ar", 44100, "-t", 30, "-b:a", "128k", f["stereo.mp3"])
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=25", "-i", f["noisy.wav"], "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", 8, f["clip.mp4"])
    # like an iPhone held upright: HEVC stored sideways, with a note to turn it
    flat = d / "flat.mov"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30", "-i", f["noisy.wav"], "-c:v", "libx265", "-preset", "ultrafast",
           "-x265-params", "log-level=error:pools=2", "-pix_fmt", "yuv420p", "-tag:v", "hvc1", "-c:a", "aac", "-ar", 44100, "-t", 8, flat)
    ffmpeg("-display_rotation", 90, "-i", flat, "-c", "copy", f["phone.mov"])
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", 660, "-b:a", "32k", f["too_long.mp3"])
    f["broken.mp3"].write_text("not a recording")
    if longest:
        f["longest.m4a"] = d / "longest.m4a"
        ffmpeg("-stream_loop", -1, "-i", f["noisy.wav"], "-ac", 2, "-ar", 48000, "-t", 595, "-b:a", "96k", f["longest.m4a"])
    return f


def check_app(url: str, voice: Path, longest: bool) -> None:
    site = Site(url)
    status, page = site.ask("GET", "/")
    limits = json.loads(site.ask("GET", "/limits.json")[1])
    check(status == 200 and b"<title>Puremic</title>" in page, "the page opens")
    check(limits["public"], f"public limits: {limits['minutes']} minutes, {limits['megabytes']} MB")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        files = make_files(voice, d, longest)
        for name in ("noisy.wav", "stereo.mp3", "clip.mp4", "phone.mov") + (("longest.m4a",) if longest else ()):
            file, job = files[name], site.clean(files[name])
            r = job.get("result") or {}
            good = job["state"] == "done" and (r.get("quieter") or 0) >= 10
            check(good, f"{name}: {job['state']} {job.get('error') or ''} in {job['seconds']:.0f} s, {r.get('duration', 0):.0f} s long, "
                        f"pauses {r.get('quieter')} dB quieter")
            if job["state"] == "done":
                sizes = {}
                for kind in ("wav", "mp3") + (("video",) if r["video"] else ()):
                    status, data = site.ask("GET", f"/jobs/{job['id']}/download/{kind}")
                    out = d / f"out_{kind}{file.suffix if kind == 'video' else '.' + kind}"
                    out.write_bytes(data)
                    length = float(run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out)) if status == 200 else 0
                    sizes[kind] = abs(length - r["duration"]) < 0.3
                    if kind == "video" and status == 200:
                        check(picture(out) == picture(file), f"{name}: picture unchanged, turned by {picture(out)[1] or 0} degrees")
                check(all(sizes.values()), f"{name}: downloads {', '.join(sizes)} have the right length")
            site.ask("DELETE", f"/jobs/{job['id']}")
            check(site.ask("GET", f"/jobs/{job['id']}")[0] == 404, f"{name}: gone after deleting")
        for name in ("too_long.mp3", "broken.mp3"):
            job = site.clean(files[name])
            check(job["state"] == "failed" and bool(job["error"]), f"{name}: refused with \"{job['error']}\"")
        added = [site.add(files["stereo.mp3"], "192.0.2.2") for _ in range(3)]
        check([s for s, _ in added] == [201, 201, 429], "a third file from the same visitor has to wait")
        for status, job in added:
            if status == 201:
                site.ask("DELETE", f"/jobs/{job['id']}")
    check(site.ask("POST", "/jobs", b"x", {"Origin": "https://evil.example"})[0] == 403, "other websites are refused")
    host = site.host if site.secure else "a.example"  # a real host only answers to its own name
    check(site.ask("GET", "/", None, {"Host": host, "Origin": f"https://{host}"})[0] == 200, "works behind the host's proxy")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url")
    ap.add_argument("--voice", type=Path, help="a clear voice recording, 10 to 20 seconds")
    ap.add_argument("--longest", action="store_true", help="also clean a stereo file of almost 10 minutes")
    ap.add_argument("--image", type=Path, help="file written by docker save")
    args = ap.parse_args()
    if args.image:
        check_image(args.image)
    if args.url:
        if not args.voice:
            ap.error("--url needs --voice")
        check_app(args.url, args.voice, args.longest)
    print(f"{len(failed)} problems" if failed else "everything passed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
