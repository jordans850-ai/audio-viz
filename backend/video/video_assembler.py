"""
Video encoder: streams raw frames straight into FFmpeg and muxes the original audio.

Nothing touches disk between the renderer and the MP4, and only one frame is in flight.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    """System FFmpeg if there is one, otherwise the binary shipped with imageio-ffmpeg."""
    found = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg not found. Install it, or `pip install imageio-ffmpeg`.") from exc


def _tail(text: str, n: int = 6) -> str:
    return "\n".join(line for line in text.strip().splitlines()[-n:])


def decode_audio(src: str | Path, dst: str | Path) -> Path:
    """Convert any audio or video file to 44.1 kHz stereo WAV."""
    cmd = [ffmpeg_path(), "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode != 0 or not Path(dst).exists():
        raise ValueError(f"That file has no audio I can read. {_tail(r.stderr, 2)}")
    return Path(dst)


class VideoEncoder:
    """
    Context manager: `enc.write(rgb_frame)` for each frame. On a clean exit the MP4 is
    finalised at `output`; on an exception (including cancellation) the partial file is removed.
    """

    def __init__(self, output: str | Path, width: int, height: int, fps: float, audio: str | Path | None = None,
                 start: float = 0.0, duration: float | None = None, quality: str = "standard", fade_audio: bool = False):
        self.output, self.size = Path(output), (height, width, 3)
        crf, preset = {"draft": (23, "veryfast"), "standard": (18, "veryfast"), "master": (15, "medium")}.get(quality, (18, "veryfast"))
        # Film grain is expensive to encode; the cap keeps files streamable at any resolution.
        peak = max(6, int(width * height * fps / 1920 / 1080 / 30 * (22 if quality != "master" else 45)))
        self.tmp = self.output.with_suffix(".part.mp4")
        cmd = [ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-framerate", f"{fps:g}", "-i", "pipe:0"]
        if audio:
            if start:
                cmd += ["-ss", f"{start:.4f}"]
            if duration:
                cmd += ["-t", f"{duration:.4f}"]
            cmd += ["-i", str(audio)]
        cmd += ["-map", "0:v"]
        if audio:
            cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "256k"]
            if fade_audio and duration:
                cmd += ["-af", f"afade=t=in:d=0.05,afade=t=out:st={max(0.0, duration - 1.2):.3f}:d=1.2"]
        cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-maxrate", f"{peak}M", "-bufsize", f"{peak * 2}M", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(self.tmp)]
        self.cmd, self.proc, self._log = cmd, None, None

    def __enter__(self) -> "VideoEncoder":
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._log = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)
        return self

    def _error(self) -> RuntimeError:
        self._log.seek(0)
        return RuntimeError(f"FFmpeg failed: {_tail(self._log.read()) or 'no error output'}")

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.size or frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 frame {self.size}, got {frame.dtype} {frame.shape}")
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError) as exc:
            self.proc.wait()
            raise self._error() from exc

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type:
                self.proc.kill()
                self.proc.wait()
                self.tmp.unlink(missing_ok=True)
                return
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                self.tmp.unlink(missing_ok=True)
                raise self._error()
            self.tmp.replace(self.output)
        finally:
            self._log.close()
