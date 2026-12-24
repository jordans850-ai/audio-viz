"""
Command line renderer.

    python -m backend.cli track.mp3 --theme "red and gold race" --mode race
    python -m backend.cli --demo --theme rave-laser --mode rave --clip highlight --length 15
    python -m backend.cli --mode loop --bpm 128 --bars 8 --theme night-race
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from .pipeline import ASPECTS, FPS, SHORT_SIDE, RenderRequest, run
from .visuals.director import MODES
from .visuals.post import LOOKS
from .visuals.scenes import SCENES
from .visuals.visual_engine import QUALITY


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m backend.cli", description="Render a cinematic, beat-cut video from a track.")
    p.add_argument("source", nargs="?", default="", help="audio file or YouTube/SoundCloud link")
    p.add_argument("-o", "--output", default="output.mp4")
    p.add_argument("--demo", action="store_true", help="use the built-in demo track")
    p.add_argument("--theme", default="cosmic-space", help="preset id or free text, e.g. 'teal cathedral'")
    p.add_argument("--mode", default="music-video", choices=list(MODES))
    p.add_argument("--look", default="auto", choices=["auto", *LOOKS])
    p.add_argument("--scene", default="", choices=["", *SCENES], metavar="SCENE", help=f"force one scene: {', '.join(SCENES)}")
    p.add_argument("--resolution", default="1080p", choices=list(SHORT_SIDE))
    p.add_argument("--aspect", default="16:9", choices=list(ASPECTS))
    p.add_argument("--fps", type=int, default=24, choices=FPS)
    p.add_argument("--quality", default="standard", choices=list(QUALITY))
    p.add_argument("--strobe", default="safe", choices=["safe", "off", "full"])
    p.add_argument("--letterbox", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--intensity", type=float, default=1.0)
    p.add_argument("--title", default="")
    p.add_argument("--artist", default="")
    p.add_argument("--still", action="append", default=[], metavar="IMAGE", help="image to cut into the video (repeatable)")
    p.add_argument("--clip", default="full", choices=["full", "highlight", "range"])
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--length", type=float, default=0.0)
    p.add_argument("--bpm", type=float, default=128.0, help="loop mode only")
    p.add_argument("--bars", type=int, default=8, help="loop mode only")
    p.add_argument("--seed", type=int, default=1, help="change for a different edit")
    a = vars(p.parse_args(argv))
    source, output = a.pop("source"), Path(a.pop("output"))
    a["stills"] = a.pop("still")
    if source.startswith(("http://", "https://")):
        a["url"] = source
    elif source:
        if not Path(source).is_file():
            p.error(f"no such file: {source}")
        a["audio"] = Path(source)

    def show(**k):
        if "message" in k:
            print(f"\r\033[K{k['message']}", file=sys.stderr)
        if k.get("frame") and k.get("frames") is None and "progress" in k:
            eta = f", {k['eta'] / 60:.1f} min left" if k.get("eta") else ""
            print(f"\r\033[K  {k['progress']:.0f}%{eta}", end="", file=sys.stderr, flush=True)

    try:
        with tempfile.TemporaryDirectory(prefix="viz_") as tmp:
            r = run(RenderRequest(**a), Path(tmp), output, show)
    except (ValueError, RuntimeError) as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130
    print(f"\r\033[K{r['output']}  {r['width']}x{r['height']} {r['duration']:.1f}s  "
          f"{r['shots']} shots  rendered in {r['seconds']}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
