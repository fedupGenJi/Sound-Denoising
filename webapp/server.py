"""The denoiser as a web page.

    python -m webapp.server             on this computer only: http://127.0.0.1:8000
    python -m webapp.server --public    for hosting: reachable by everyone, with tighter limits

Uploads and results live in a temporary folder and are deleted when the person starts over, after a while without use,
or when the server stops (at the next start if it was killed). One file is cleaned at a time.
In public mode it expects the host's HTTPS proxy in front of it.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from src.auto import AutoCleaner
from src.media import MediaError, export, process

STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".json": "application/json", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".mp4": "video/mp4", ".m4v": "video/mp4",
         ".mov": "video/quicktime", ".webm": "video/webm", ".mkv": "video/x-matroska"}


@dataclass
class Limits:
    public: bool
    minutes: int
    megabytes: int
    keep_minutes: int  # without use
    jobs: int  # files kept or waiting, everyone together
    jobs_each: int  # files waiting or being cleaned for one person
    uploads: int  # at the same time


LOCAL = Limits(False, minutes=30, megabytes=2048, keep_minutes=180, jobs=100, jobs_each=100, uploads=10)
PUBLIC = Limits(True, minutes=10, megabytes=200, keep_minutes=30, jobs=40, jobs_each=2, uploads=6)


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, root: Path, name: str, owner: str):
        self.owner = owner
        self.id = uuid.uuid4().hex
        self.folder = root / self.id
        self.folder.mkdir()
        self.name = re.sub(r"[\x00-\x1f\\/]", "", name)[-150:] or "recording"
        ext = Path(self.name).suffix.lower()
        self.src = self.folder / ("source" + (ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext) else ""))
        self.state, self.progress, self.error, self.result = "waiting", 0.0, None, None
        self.cancelled, self.used, self.lock = False, time.time(), threading.Lock()

    @property
    def active(self) -> bool:
        return self.state in ("waiting", "cleaning")

    def view(self, ahead: int) -> dict:
        return {"id": self.id, "name": self.name, "state": self.state, "progress": round(self.progress, 3),
                "ahead": ahead, "error": self.error, "result": self.result}


class App:
    def __init__(self, cleaner, root: Path, limits: Limits):
        self.cleaner, self.root, self.limits = cleaner, root, limits
        self.uploads = threading.BoundedSemaphore(limits.uploads)
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue[Job] = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()
        threading.Thread(target=self._sweep, daemon=True).start()

    def _work(self):
        while True:
            job = self.queue.get()
            try:
                self._clean(job)
            except Cancelled:
                shutil.rmtree(job.folder, ignore_errors=True)
            except MediaError as e:
                job.error, job.state = str(e), "failed"
            except Exception:
                traceback.print_exc()
                job.error, job.state = "Something went wrong while cleaning this file. Try it again.", "failed"

    def _clean(self, job: Job):
        def progress(share: float):
            if job.cancelled:
                raise Cancelled
            job.progress = share
        progress(0.0)
        job.state = "cleaning"
        job.result = process(job.src, job.folder, self.cleaner, progress, self.limits.minutes)
        progress(1.0)
        job.used, job.state = time.time(), "done"

    def refusal(self, owner: str) -> str | None:
        """Why this person can't add a file right now, if so."""
        jobs = list(self.jobs.values())
        if sum(j.owner == owner and j.active for j in jobs) >= self.limits.jobs_each:
            return "Your other files are still being cleaned. Wait for them to finish, then add this one."
        if len(jobs) >= self.limits.jobs:
            return "Too many files are waiting right now. Try again in a few minutes."
        return None

    def ahead(self, job: Job) -> int:
        """Files that will be cleaned before this one."""
        if job.state != "waiting":
            return 0
        before = 0
        for j in list(self.jobs.values()):  # oldest first
            if j is job:
                break
            before += j.active
        return before

    def remove(self, job: Job):
        self.jobs.pop(job.id, None)
        job.cancelled = True  # a job still waiting or running is deleted by the worker
        if job.state in ("done", "failed"):
            shutil.rmtree(job.folder, ignore_errors=True)

    def _sweep(self):
        while True:
            time.sleep(60)
            for job in list(self.jobs.values()):
                if job.state in ("done", "failed") and time.time() - job.used > self.limits.keep_minutes * 60:
                    self.remove(job)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60  # seconds without any data before a connection is dropped
    app: App
    hosts: set[str] | None  # None: any name, for hosting behind a proxy
    frames = "'none'"

    def log_message(self, *args):
        pass

    # ---- replies
    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors " + self.frames)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data):
        self._send(code, json.dumps(data).encode())

    def _refuse_upload(self, code: int, message: str, left: int):
        """Reads what is still being sent first: browsers show no answer that arrives in the middle of an upload."""
        until = time.time() + 120
        while left > 0 and time.time() < until and (block := self.rfile.read(min(left, 1 << 20))):
            left -= len(block)
        self._refuse(code, message)

    def _refuse(self, code: int, message: str):
        self.close_connection = True  # the rest of the request may not have been read
        self._json(code, {"error": message})

    def _file(self, path: Path, download: str | None = None):
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and any(m.groups()):
            if m[1]:
                start, end = int(m[1]), min(int(m[2]) if m[2] else end, end)
            else:
                start = max(0, size - int(m[2]))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download)}")
        self.end_headers()
        left = end - start + 1
        with open(path, "rb") as f:
            f.seek(start)
            while left > 0 and (block := f.read(min(left, 1 << 18))):
                self.wfile.write(block)
                left -= len(block)

    # ---- requests
    def _allowed(self) -> bool:
        """Other websites open in the same browser must not be able to use this server."""
        origin, host = self.headers.get("Origin"), self.headers.get("Host")
        if (self.hosts is None or host in self.hosts) and (origin is None or urlsplit(origin).netloc == host):
            return True
        self._refuse(403, "Open this page from its own address.")
        return False

    def _owner(self) -> str:
        """The visitor's address. The proxy in front adds it last; earlier entries could be made up."""
        seen = self.headers.get("X-Forwarded-For", "") if self.app.limits.public else ""
        return seen.split(",")[-1].strip() or self.client_address[0]

    def _job(self, job_id: str) -> Job | None:
        job = self.app.jobs.get(job_id)
        if job is None:
            self._refuse(404, "This file is no longer here. Add it again.")
        else:
            job.used = time.time()
        return job

    def _guard(self, handle):
        try:
            if self._allowed():
                handle()
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # the browser stopped listening, for example after seeking

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def do_DELETE(self):
        self._guard(self._delete)

    def _get(self):
        path = self.path.split("?")[0]
        if path in ("/", "/app.css", "/app.js", "/example.json"):
            f = STATIC / (path[1:] or "index.html")
            return self._send(200, f.read_bytes(), TYPES[f.suffix])
        if path == "/limits.json":
            n = self.app.limits
            return self._json(200, {"public": n.public, "minutes": n.minutes, "megabytes": n.megabytes, "keepMinutes": n.keep_minutes})
        if m := re.fullmatch(r"/jobs/([0-9a-f]{32})", path):
            if job := self._job(m[1]):
                self._json(200, job.view(self.app.ahead(job)))
            return
        m = re.fullmatch(r"/jobs/([0-9a-f]{32})/(original|clean|source)", path)
        d = re.fullmatch(r"/jobs/([0-9a-f]{32})/download/(wav|mp3|video)", path)
        if not (m or d):
            return self._refuse(404, "There is nothing at this address.")
        job = self._job((m or d)[1])
        if job is None:
            return
        if job.state != "done" or ((m or d)[2] in ("source", "video") and not job.result["video"]):
            return self._refuse(409, "This file is not ready.")
        if m:
            return self._file(job.src if m[2] == "source" else job.folder / f"{m[2]}.wav")
        try:
            with job.lock:
                out = export(job.src, job.folder, d[2])
        except RuntimeError:
            traceback.print_exc()
            return self._refuse(500, "This format could not be made. Download the WAV instead.")
        self._file(out, download=f"{Path(job.name).stem} (cleaned){out.suffix}")

    def _post(self):
        if self.path != "/jobs":
            return self._refuse(404, "There is nothing at this address.")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) == 0:
            return self._refuse(400, "This file is empty.")
        limits = self.app.limits
        if int(length) > limits.megabytes * 1024 ** 2:
            return self._refuse(413, f"This file is too large. The limit is {limits.megabytes} MB.")
        if why := self.app.refusal(self._owner()):
            return self._refuse_upload(429, why, int(length))
        if not self.app.uploads.acquire(blocking=False):
            return self._refuse_upload(429, "Too many people are adding files right now. Try again in a minute.", int(length))
        try:
            self._receive(int(length))
        finally:
            self.app.uploads.release()

    def _receive(self, left: int):
        job = Job(self.app.root, unquote(self.headers.get("X-File-Name", "")), self._owner())
        try:
            with open(job.src, "wb") as f:
                while left > 0 and (block := self.rfile.read(min(left, 1 << 20))):
                    f.write(block)
                    left -= len(block)
            if left:
                raise ConnectionError("upload stopped early")
        except OSError as e:
            shutil.rmtree(job.folder, ignore_errors=True)
            if isinstance(e, ConnectionError):
                raise
            return self._refuse_upload(507, "There is not enough free disk space for this file.", left)
        with self.app.lock:  # asked again: others may have finished uploading in the meantime
            why = self.app.refusal(job.owner)
            if not why:
                self.app.jobs[job.id] = job
                self.app.queue.put(job)
        if why:
            shutil.rmtree(job.folder, ignore_errors=True)
            return self._refuse(429, why)
        self._json(201, job.view(self.app.ahead(job)))

    def _delete(self):
        m = re.fullmatch(r"/jobs/([0-9a-f]{32})", self.path)
        if m and (job := self.app.jobs.get(m[1])):
            self.app.remove(job)
        self._json(200, {})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two servers share the port


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=Path("webapp/models"), help="folder with standard.pt and room.pt")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--public", action="store_true", help="let everyone reach it, with tighter limits (for hosting)")
    args = ap.parse_args()
    models = [args.models / "standard.pt", args.models / "room.pt"]
    if not all(m.exists() for m in models):
        raise SystemExit(f"standard.pt and room.pt are needed in {args.models}. Make them with: python -m scripts.pack_webapp")
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("ffmpeg and ffprobe are needed and were not found. Install ffmpeg, then start again.")
    try:
        server = Server(("0.0.0.0" if args.public else "127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(f"Port {args.port} is already in use. Close the other app or pass --port.") from None
    # the port is ours, so a folder with its number can only be left over from a run that was killed
    root = Path(tempfile.gettempdir()) / f"denoiser_{args.port}"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(exist_ok=True)
    limits = PUBLIC if args.public else LOCAL
    Handler.app = App(AutoCleaner(*models), root, limits)
    Handler.hosts = None if args.public else {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    if args.public:
        Handler.frames = "'self' https://huggingface.co"  # Hugging Face shows hosted apps inside its own page
    print(f"Ready on http://127.0.0.1:{args.port} ({"public" if args.public else "this computer only"}, {Handler.app.cleaner.device}, files up to {limits.minutes} minutes). Ctrl+C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
