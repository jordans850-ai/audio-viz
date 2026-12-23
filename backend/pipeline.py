"""
The whole job, start to finish: get audio → analyse → plan the edit → render → encode.

Used by both the web server and the command line. Progress is reported through a callback,
and `cancelled()` is polled between frames.
"""

from __future__ import annotations

import ipaddress
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

import cv2
import numpy as np

from .analysis.audio_analysis import AudioAnalyzer
from .analysis.demo_track import write_demo_track
from .analysis.timeline import Timeline
from .video.video_assembler import VideoEncoder, decode_audio
from .visuals.ai_keyframes import PromptGenerator
from .visuals.director import MODES
from .visuals.post import LOOKS
from .visuals.scenes import SCENES
from .visuals.visual_engine import QUALITY, RenderSettings, VisualEngine

SHORT_SIDE = {"720p": 720, "1080p": 1080, "1440p": 1440, "4K": 2160}
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5), "21:9": (64, 27)}
FPS = (24, 25, 30, 50, 60)
MAX_STILLS = 12


class Cancelled(Exception):
    pass


@dataclass
class RenderRequest:
    # Source: exactly one of these, or mode="loop" which needs none
    url: str = ""
    audio: Optional[Path] = None
    demo: bool = False

    theme: str = "cosmic-space"
    mode: str = "music-video"
    look: str = "auto"
    scene: str = ""
    resolution: str = "1080p"
    aspect: str = "16:9"
    fps: int = 24
    quality: str = "standard"
    strobe: str = "safe"
    letterbox: str = "auto"            # auto | on | off
    intensity: float = 1.0
    title: str = ""
    artist: str = ""
    clip: str = "full"                 # full | highlight (built around the biggest drop) | range
    start: float = 0.0
    length: float = 0.0
    bpm: float = 128.0
    bars: int = 8
    seed: int = 1
    stills: list = field(default_factory=list)

    def validate(self) -> "RenderRequest":
        def one_of(name, allowed):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of: {', '.join(map(str, allowed))}")
        one_of("mode", list(MODES))
        one_of("look", ["auto", *LOOKS])
        one_of("resolution", list(SHORT_SIDE))
        one_of("aspect", list(ASPECTS))
        one_of("fps", list(FPS))
        one_of("quality", list(QUALITY))
        one_of("strobe", ["safe", "off", "full"])
        one_of("letterbox", ["auto", "on", "off"])
        one_of("clip", ["full", "highlight", "range"])
        if self.scene:
            one_of("scene", list(SCENES))
        if not (np.isfinite(self.intensity) and 0 <= self.intensity <= 1.5):
            raise ValueError("intensity must be between 0 and 1.5")
        if not (np.isfinite(self.start) and np.isfinite(self.length) and self.start >= 0 and self.length >= 0):
            raise ValueError("start and length must be zero or more")
        if self.mode == "loop":
            if not (np.isfinite(self.bpm) and 40 <= self.bpm <= 220):
                raise ValueError("bpm must be between 40 and 220")
            if not 1 <= self.bars <= 64:
                raise ValueError("bars must be between 1 and 64")
        else:
            if self.url:
                check_url(self.url)
            if sum(map(bool, (self.url, self.audio, self.demo))) != 1:
                raise ValueError("Add a track: paste a link, upload a file, or use the demo track.")
        self.seed = int(self.seed) & 0x7FFFFFFF
        return self

    @property
    def size(self) -> tuple[int, int]:
        short, (a, b) = SHORT_SIDE[self.resolution], ASPECTS[self.aspect]
        w, h = (short * a / b, short) if a >= b else (short, short * b / a)
        return int(round(w / 2)) * 2, int(round(h / 2)) * 2


def check_url(url: str) -> None:
    """Accept only public web links; the server should not fetch from its own network."""
    u = urlparse(url)
    host = (u.hostname or "").lower()
    bad = u.scheme not in ("http", "https") or "." not in host or host.endswith((".local", ".internal", ".localhost"))
    try:
        bad = bad or not ipaddress.ip_address(host).is_global
    except ValueError:
        pass
    if bad:
        raise ValueError("Paste a full link, such as https://youtube.com/watch?v=… or https://soundcloud.com/…")
    if "spotify." in host:
        raise ValueError("Spotify doesn't allow audio downloads. Use a YouTube or SoundCloud link, or upload the file.")


def download_audio(url: str, folder: Path) -> tuple[Path, dict]:
    """Fetch the best audio stream into `folder` (one per job, so jobs can't mix up files)."""
    import yt_dlp
    opts = {"format": "bestaudio/best", "outtmpl": str(folder / "source.%(ext)s"), "quiet": True, "no_warnings": True,
            "noplaylist": True, "noprogress": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True) or {}
    except yt_dlp.utils.DownloadError as exc:
        raise ValueError(f"Couldn't download that link. {str(exc).replace('ERROR: ', '')[:240]}") from exc
    files = [f for f in folder.glob("source.*") if f.suffix != ".part"]
    if not files:
        raise ValueError("That link has no downloadable audio.")
    return files[0], info


def load_still(path: str | Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Couldn't read the image {Path(path).name}. Use JPG, PNG or WebP.")
    k = 2600 / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img


def pick_highlight(analysis: dict, length: float) -> float:
    """Start time for a clip of `length` s, placed so the biggest drop lands about a third of the way in."""
    total, secs = analysis["duration"], analysis["sections"]
    drops = [s for i, s in enumerate(secs) if s["kind"] == "drop" and (not i or secs[i - 1]["kind"] != "drop")]
    if drops:
        hit = max(drops, key=lambda s: (s["level"] * min(s["end"] - s["start"], length), s["start"]))["start"]
    else:
        e, r = np.asarray(analysis["energy"]), analysis["feature_rate"]
        n = max(1, int(min(length, total) * r))
        hit = float(np.argmax(np.convolve(e, np.ones(n), "valid"))) / r + length / 3 if len(e) > n else 0.0
    start = float(np.clip(hit - length / 3, 0, max(0.0, total - length)))
    bars = np.asarray(analysis["downbeats"])
    if len(bars) and start > 0:
        start = float(bars[np.argmin(np.abs(bars - start))])
    return max(0.0, min(start, total - .5))


Progress = Callable[..., None]


def run(req: RenderRequest, workdir: Path, output: Path, progress: Progress = lambda **k: None,
        cancelled: Callable[[], bool] = lambda: False) -> dict:
    """
    Run a job. `progress(stage=…, message=…, progress=0-100, **extras)` receives updates,
    including `storyboard`, `sections`, `prompts` and `preview` (a small BGR image).
    """
    req.validate()
    workdir.mkdir(parents=True, exist_ok=True)
    began = time.time()

    def check():
        if cancelled():
            raise Cancelled()

    wav, analysis, fade_audio = None, None, False
    if req.mode == "loop":
        progress(stage="analyzing", message=f"Laying out {req.bars} bars at {req.bpm:g} BPM", progress=5)
        tl = Timeline.from_bpm(req.bpm, req.bars, req.fps)
        duration = tl.loop_frames / req.fps
        progress(tempo=round(tl.tempo, 2), duration=round(duration, 3), sections=[])
    else:
        if req.demo:
            wav = write_demo_track(workdir / "track.wav")
        else:
            src = req.audio
            if req.url:
                progress(stage="downloading", message="Downloading audio", progress=2)
                src, _ = download_audio(req.url, workdir)
            check()
            wav = decode_audio(src, workdir / "track.wav")
        progress(stage="analyzing", message="Finding beats, bars and drops", progress=6)
        analysis = AudioAnalyzer(str(wav)).analyze()
        check()
        start, length = 0.0, None
        if req.clip == "highlight":
            length = req.length or 30.0
            start = pick_highlight(analysis, length)
        elif req.clip == "range":
            start, length = req.start, req.length or None
            if start >= analysis["duration"] - .5:
                raise ValueError(f"Start time is past the end of the track ({analysis['duration']:.0f} s).")
        tl = Timeline.from_analysis(analysis, req.fps, start, length)
        duration = tl.duration
        fade_audio = start > 0 or start + duration < analysis["duration"] - .5
        drops = sum(1 for d in analysis["drops"] if tl.start <= d < tl.start + duration)
        progress(message=f"{analysis['tempo']:.0f} BPM, {drops} drop{'s' * (drops != 1)}", progress=10,
                 tempo=round(analysis["tempo"], 2), duration=round(duration, 3),
                 sections=[{"start": max(0, s["start"] - tl.start), "end": min(duration, s["end"] - tl.start),
                            "kind": s["kind"], "level": s["level"]}
                           for s in analysis["sections"] if s["end"] > tl.start and s["start"] < tl.start + duration])

    w, h = req.size
    settings = dict(fps=req.fps, theme=req.theme, mode=req.mode, look=req.look, intensity=req.intensity,
                    strobe=req.strobe, letterbox={"auto": None, "on": True, "off": False}[req.letterbox],
                    title=req.title, artist=req.artist, scene=req.scene or None, seed=req.seed)
    stills = [load_still(p) for p in req.stills[:MAX_STILLS]]

    # Storyboard: one small frame per shot, so the edit can be judged before the full render
    progress(stage="planning", message="Planning the edit", progress=11)
    s = 240 / min(w, h)
    small = VisualEngine(RenderSettings(width=int(w * s / 2) * 2, height=int(h * s / 2) * 2, quality="master", **settings), tl, stills)
    board = small.storyboard(16)
    n_shots = len(small.edit.shots)
    progress(shots=n_shots, theme_id=small.theme["id"], look=small.look.label)
    if analysis:
        drops = [{"time": d - tl.start, "intensity": 1.0, "index": i} for i, d in enumerate(analysis["drops"])
                 if tl.start <= d < tl.start + duration]
        progress(prompts=[{"time": k.time, "prompt": k.prompt} for k in
                          PromptGenerator().generate_prompts(small.theme, drops, 8, theme_name=small.theme["id"])])
    for i, shot in enumerate(board):
        check()
        img = small.render_frame(shot.pop("frame"))
        shot.update(start=round(shot["start"] - tl.start, 3), end=round(shot["end"] - tl.start, 3))
        progress(shot=shot, thumb=cv2.cvtColor(img, cv2.COLOR_RGB2BGR), progress=11 + 4 * (i + 1) / len(board))
    del small

    engine = VisualEngine(RenderSettings(width=w, height=h, quality=req.quality, **settings), tl, stills)
    n = engine.n_frames
    progress(stage="rendering", message=f"Rendering {n_shots} shot{'s' * (n_shots != 1)}, {n} frames", frames=n, frame=0)
    t_start, last = time.time(), 0.0
    with VideoEncoder(output, w, h, req.fps, wav, tl.start, duration, req.quality, fade_audio) as enc:
        for i, frame in enumerate(engine.frames()):
            check()
            enc.write(frame)
            now = time.time()
            if now - last > 1.0:
                last = now
                done = (i + 1) / n
                # The first frames include compiling the shaders, so wait before estimating
                eta = (now - t_start) / done * (1 - done) if i >= 12 else None
                k = 540 / max(w, h)
                progress(progress=15 + 84 * done, frame=i + 1, eta=eta,
                         preview=cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
        progress(message="Finishing the file", progress=99, eta=None)
    result = {"output": str(output), "width": w, "height": h, "fps": req.fps, "frames": n, "duration": n / req.fps,
              "shots": n_shots, "seconds": round(time.time() - began, 1), "size": output.stat().st_size}
    progress(stage="done", message="Ready", progress=100, frame=n)
    return result
