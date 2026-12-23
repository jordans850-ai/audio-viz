"""
Audio Visualizer — web server.

FastAPI app with username/password sessions. Renders run one at a time on a worker thread,
so the page stays responsive while frames are being drawn.
"""

from __future__ import annotations

import base64
import logging
import os
import secrets
import shutil
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import jinja2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.pipeline import ASPECTS, FPS, MAX_STILLS, SHORT_SIDE, Cancelled, RenderRequest, run
from backend.visuals.director import MODES
from backend.visuals.post import LOOKS
from backend.visuals.scenes import SCENES
from backend.visuals.themes import THEME_PRESETS

VERSION = "2.0"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("audio-viz")

# ─── Settings ────────────────────────────────────────────────────────────────

AUTH_USERNAME = os.environ.get("AUTH_USERNAME", "viz")
AUTH_PASSWORD = os.environ.get("AUTH_PASSWORD", "chang3th1s!23")  # ← CHANGE THIS
AUTH_DISABLED = os.environ.get("AUTH_DISABLED", "").lower() in ("1", "true", "yes")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
KEEP_JOBS = int(os.environ.get("KEEP_JOBS", "20"))        # older renders are deleted
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "8"))

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

if AUTH_DISABLED:
    logger.warning("AUTH_DISABLED is set: anyone who can reach this server can use it.")
elif AUTH_PASSWORD in ("chang3th1s!23", "ChangeMe123!"):
    logger.warning("The password is one of this project's published defaults. Set AUTH_PASSWORD before deploying.")

app = FastAPI(title="Audio Visualizer AI", version=VERSION)
_jinja = jinja2.Environment(loader=jinja2.FileSystemLoader(str(BASE_DIR / "templates")), autoescape=True)

# ─── Auth ────────────────────────────────────────────────────────────────────

_sessions: set[str] = set()
_OPEN_PATHS = ("/api/health", "/api/login", "/static/")


def _credentials_ok(user: str, pwd: str) -> bool:
    ok_user = secrets.compare_digest(user.encode(), AUTH_USERNAME.encode())
    ok_pwd = secrets.compare_digest(pwd.encode(), AUTH_PASSWORD.encode())
    return ok_user and ok_pwd


def check_auth(request: Request) -> bool:
    if AUTH_DISABLED or request.cookies.get("viz_sid") in _sessions:
        return True
    header = request.headers.get("Authorization", "")
    if header.startswith("Basic "):
        try:
            user, pwd = base64.b64decode(header[6:]).decode("utf-8").split(":", 1)
            return _credentials_ok(user, pwd)
        except ValueError:
            pass
    return False


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith(_OPEN_PATHS) or check_auth(request):
        return await call_next(request)
    if path == "/":
        return HTMLResponse(_jinja.get_template("login.html").render(error=""), status_code=401)
    return JSONResponse({"detail": "Your session has ended. Reload the page to log in."}, status_code=401)


@app.post("/api/login")
async def login(username: str = Form(""), password: str = Form("")):
    if not _credentials_ok(username, password):
        return HTMLResponse(_jinja.get_template("login.html").render(error="Wrong username or password."), status_code=401)
    sid = secrets.token_hex(24)
    _sessions.add(sid)
    resp = RedirectResponse("/", status_code=303)
    resp.set_cookie("viz_sid", sid, max_age=86400 * 30, httponly=True, samesite="lax")
    return resp


@app.get("/api/logout")
async def logout(request: Request):
    _sessions.discard(request.cookies.get("viz_sid", ""))
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie("viz_sid")
    return resp


# ─── Jobs ────────────────────────────────────────────────────────────────────

class Job:
    PUBLIC = ("status", "progress", "message", "tempo", "duration", "sections", "shots", "frames", "frame", "eta",
              "theme_id", "look", "prompts", "result")

    def __init__(self, req: RenderRequest):
        self.id = uuid.uuid4().hex[:12]
        self.req = req
        self.status, self.message, self.progress = "queued", "Waiting for the current render", 0.0
        self.tempo = self.duration = self.shots = self.frames = self.frame = self.eta = None
        self.theme_id = self.look = self.result = None
        self.sections: list = []
        self.prompts: list = []
        self.storyboard: list = []
        self.thumbs: list[bytes] = []
        self.preview: Optional[bytes] = None
        self.cancel = threading.Event()
        self.created = time.time()
        self.workdir = UPLOAD_DIR / self.id
        self.output = OUTPUT_DIR / f"{self.id}.mp4"

    @property
    def finished(self) -> bool:
        return self.status in ("done", "error", "cancelled")

    def update(self, stage=None, shot=None, thumb=None, preview=None, **k):
        if stage:
            self.status = stage
        if preview is not None:
            self.preview = _jpeg(preview, 78)
        if shot is not None:
            self.thumbs.append(_jpeg(thumb, 82))
            self.storyboard.append(shot)
        for key, val in k.items():
            setattr(self, key, val)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.PUBLIC}
        d.update(id=self.id, storyboard=list(self.storyboard), has_preview=self.preview is not None,
                 mode=self.req.mode, title=self.req.title)
        if self.status == "queued":
            ahead = sum(1 for j in jobs.values() if not j.finished and j.created < self.created)
            d["message"] = f"In line, {ahead} ahead of you" if ahead else "Starting"
        return d


def _jpeg(img, q: int) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


jobs: "OrderedDict[str, Job]" = OrderedDict()
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="render")


def _run_job(job: Job) -> None:
    def progress(stage=None, **k):
        # "done" is announced below, once the result is there for the page to read
        if stage != "done":
            job.update(stage=stage, **k)

    try:
        if job.cancel.is_set():
            raise Cancelled()
        out = run(job.req, job.workdir, job.output, progress, job.cancel.is_set)
        job.result = {k: v for k, v in out.items() if k != "output"}
        job.update(stage="done", message="Ready", progress=100, eta=None)
        logger.info("Job %s done: %s", job.id, job.result)
    except Cancelled:
        job.update(stage="cancelled", message="Cancelled", eta=None)
    except ValueError as exc:                      # something the user can fix
        job.update(stage="error", message=str(exc), eta=None)
    except Exception as exc:
        logger.exception("Job %s failed", job.id)
        job.update(stage="error", message=f"The render failed: {str(exc)[:300]}", eta=None)
    finally:
        shutil.rmtree(job.workdir, ignore_errors=True)


def _prune() -> None:
    done = [j for j in jobs.values() if j.finished]
    for j in done[:max(0, len(done) - KEEP_JOBS)]:
        j.output.unlink(missing_ok=True)
        jobs.pop(j.id, None)


def _job(job_id: str) -> Job:
    if job_id not in jobs:
        raise HTTPException(404, "That render no longer exists.")
    return jobs[job_id]


async def _save(up: UploadFile, dest: Path, budget: list[int]) -> None:
    with open(dest, "wb") as fh:
        while chunk := await up.read(1 << 20):
            budget[0] -= len(chunk)
            if budget[0] < 0:
                raise HTTPException(413, f"Uploads are limited to {MAX_UPLOAD_MB} MB in total.")
            fh.write(chunk)


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(_jinja.get_template("index.html").render(auth=not AUTH_DISABLED, version=VERSION))


@app.get("/api/options")
async def options():
    """Everything the page needs to build its controls."""
    return {
        "themes": [{"id": k, "label": t["label"], "desc": t["desc"], "scenes": t["scenes"], "look": t["look"],
                    "palette": ["#%02x%02x%02x" % c for c in t["palette"]]} for k, t in THEME_PRESETS.items()],
        "modes": MODES, "looks": {k: v.label for k, v in LOOKS.items()}, "scenes": list(SCENES), "resolutions": list(SHORT_SIDE),
        "aspects": list(ASPECTS), "fps": list(FPS), "max_stills": MAX_STILLS, "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.get("/api/themes")
async def list_themes():
    return {"themes": list(THEME_PRESETS)}


@app.post("/api/process", status_code=202)
async def process(
    url: str = Form(""), audio: Optional[UploadFile] = File(None), demo: bool = Form(False),
    stills: list[UploadFile] = File([]), theme: str = Form("cosmic-space"), mode: str = Form("music-video"),
    look: str = Form("auto"), scene: str = Form(""), resolution: str = Form("1080p"), aspect: str = Form("16:9"),
    fps: int = Form(24), quality: str = Form("standard"), strobe: str = Form("safe"), letterbox: str = Form("auto"),
    intensity: float = Form(1.0), title: str = Form("", max_length=80), artist: str = Form("", max_length=80),
    clip: str = Form("full"), start: float = Form(0.0), length: float = Form(0.0), bpm: float = Form(128.0),
    bars: int = Form(8), seed: int = Form(1),
):
    if sum(1 for j in jobs.values() if not j.finished) >= MAX_QUEUE:
        raise HTTPException(429, "The render queue is full. Try again when a job finishes.")
    has_file = bool(audio and audio.filename)
    stills = [s for s in stills if s.filename]
    if len(stills) > MAX_STILLS:
        raise HTTPException(422, f"Add at most {MAX_STILLS} images.")
    job = Job(RenderRequest(
        url=url.strip(), audio=Path("upload") if has_file else None, demo=demo, theme=theme.strip()[:200], mode=mode, look=look,
        scene=scene, resolution=resolution, aspect=aspect, fps=fps, quality=quality, strobe=strobe, letterbox=letterbox,
        intensity=intensity, title=title, artist=artist, clip=clip, start=start, length=length, bpm=bpm, bars=bars, seed=seed))
    try:
        job.req.validate()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    job.workdir.mkdir(parents=True)
    try:
        budget = [MAX_UPLOAD_MB << 20]
        if has_file and mode != "loop":
            job.req.audio = job.workdir / "upload"          # never trust the client's file name
            await _save(audio, job.req.audio, budget)
        for i, s in enumerate(stills):
            path = job.workdir / f"still_{i:02d}"
            await _save(s, path, budget)
            job.req.stills.append(path)
    except BaseException:
        shutil.rmtree(job.workdir, ignore_errors=True)
        raise
    jobs[job.id] = job
    _prune()
    _worker.submit(_run_job, job)
    return job.as_dict()


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    return _job(job_id).as_dict()


@app.post("/api/cancel/{job_id}")
async def cancel(job_id: str):
    job = _job(job_id)
    job.cancel.set()
    if job.status == "queued":
        job.update(stage="cancelled", message="Cancelled")
    return job.as_dict()


@app.get("/api/preview/{job_id}")
async def preview(job_id: str):
    data = _job(job_id).preview
    if data is None:
        raise HTTPException(404, "No preview yet.")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/storyboard/{job_id}/{n}")
async def storyboard(job_id: str, n: int):
    thumbs = _job(job_id).thumbs
    if not 0 <= n < len(thumbs):
        raise HTTPException(404, "No such shot.")
    return Response(thumbs[n], media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


def _finished_file(job_id: str) -> Job:
    job = _job(job_id)
    if job.status != "done" or not job.output.exists():
        raise HTTPException(404, "That video isn't ready.")
    return job


@app.get("/api/video/{job_id}")
async def stream_video(job_id: str):
    return FileResponse(_finished_file(job_id).output, media_type="video/mp4")      # supports seeking


@app.get("/api/download/{job_id}")
async def download_video(job_id: str):
    job = _finished_file(job_id)
    stem = "-".join("".join(c if c.isalnum() else " " for c in f"{job.req.artist} {job.req.title}").split())
    return FileResponse(job.output, media_type="video/mp4", filename=f"{stem or 'audio-viz-' + job.id}.mp4")


@app.get("/api/keyframes/prompts/{job_id}")
async def get_ai_prompts(job_id: str):
    """Image prompts for each drop, to use with any image generator and add back as stills."""
    p = _job(job_id).prompts
    return {"prompts": p, "count": len(p)}


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": VERSION}


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
