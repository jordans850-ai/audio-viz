# Audio Viz

Turns a track into a cinematic, beat-cut video: music videos, club visuals, night-race backgrounds and seamless loops. Everything is rendered from scratch on the CPU, so there is no GPU, stock footage or AI image service to set up.

![Frames from the 15 worlds](docs/worlds.webp)

## Quick start

```bash
pip install -r requirements.txt
AUTH_PASSWORD=your-password python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` and log in as `viz`. The page has a built-in demo track, so you can try it without a link or file.

FFmpeg is used from your system if it is installed. Otherwise the copy that comes with `imageio-ffmpeg` is used.

The first render after installing takes up to about 45 seconds longer while the shaders compile. The compiled versions are cached.

### Command line

```bash
python -m backend.cli track.mp3 --theme "red and gold race" --mode race
python -m backend.cli --demo --theme rave-laser --mode rave --clip highlight --length 15
python -m backend.cli --mode loop --bpm 128 --bars 8 --theme retro-80s
python -m backend.cli track.wav --title "Song" --artist "Name" --still cover.jpg --aspect 9:16
```

`python -m backend.cli --help` lists every option.

## What it makes

| Mode | Result |
|---|---|
| Music video | 24 fps, 2.39:1 letterbox, title card, camera moves and transitions chosen for each part of the song |
| Rave visuals | Full frame: lasers, LED walls, crowds, tunnels, kaleidoscopes |
| Night race | Continuous driving, with nitro on the drop |
| Seamless loop | A loop from a BPM and bar count, with no audio. The length is a whole number of frames, for VJ software |

**Worlds.** 15 presets built from 26 scenes, including a black hole with ray-traced light bending, ringed planets, wet neon streets, race circuits, lava fields, cloud seas, torii gates and a festival stage. You can also describe one in words. The text is matched on keywords and up to two colours, for example `teal cathedral`.

**Film effects.** Anamorphic flares, god rays, bloom and halation, shockwaves, camera shake, chromatic aberration, heat haze, radial motion blur, whip, zoom, glitch, light-leak and dissolve transitions, film grain, and 9 colour grades.

**The edit.** The song is analysed for tempo, bars, kick, snare and hats, and for its structure (intro, build, drop, break, outro). Cuts land on the beat, shots get shorter through a build, and the picture goes dark for a moment before the drop. The same settings and edit number always give the same video.

**Your images.** Add up to 12 pictures (cover art, photos, AI images) and they are cut into the edit with camera moves. After a render, the page lists an image prompt for each drop that you can paste into any image generator.

## Flashing images

Flashes are limited by default: no more than three full-frame flashes in any second. This is enforced on the finished frames, using the WCAG 2.3.1 definition. It covers the frame as a whole. Smaller areas such as lasers can still flicker faster, so it does not replace a photosensitive epilepsy (PSE) test if you need one for broadcast. The "Full strobe" setting removes the limit.

## Render time

Measured on 2 cores of a 2.6 GHz Xeon, Standard quality:

| Clip | Time to render |
|---|---|
| Music video, 24 s, 1080p at 24 fps | 2 min 39 s |
| Night race, 15 s, 1080p at 30 fps | 2 min 41 s |
| Rave visuals, 15 s, 1080p at 30 fps | 3 min 7 s |

At that speed a 3 minute song takes about 20 minutes as a music video, and about 40 to 50 minutes as rave visuals. Peak memory was about 380 MB.

More cores help. For a quick check, use Draft quality at 720p or render only the best 15 seconds.

## Settings

| Variable | Default | |
|---|---|---|
| `AUTH_USERNAME` | `viz` | Login name |
| `AUTH_PASSWORD` | a published default | **Set this before deploying.** |
| `AUTH_DISABLED` | off | `1` removes the login. Only for private machines |
| `MAX_UPLOAD_MB` | `200` | Total upload size for each render |
| `KEEP_JOBS` | `20` | Finished renders to keep before the oldest is deleted |
| `MAX_QUEUE` | `8` | Renders that can wait at once. They run one at a time |
| `FFMPEG_BINARY` | | Path to a specific FFmpeg |

Jobs and logins are held in memory, so restarting the server clears them. Run a single worker process.

## Deploying

**Docker**

```bash
docker build -t audio-viz .
docker run -p 8000:8000 -e AUTH_PASSWORD=your-password audio-viz
```

**Render or Railway.** Connect the repository, set `AUTH_PASSWORD`, and use this start command:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

Rendering is CPU-heavy, so free tiers will be slow and may run out of memory at 1080p.

YouTube often blocks downloads from cloud servers. If links fail after deploying, upload the audio file instead. Only use music you have the rights to.

## How it works

```
backend/
  pipeline.py            the whole job, shared by the server and the command line
  main.py, cli.py        web server, command line
  analysis/              beats, drums, sections; per-frame timeline; demo track
  visuals/director.py    song structure → shot list, camera moves, transitions
  visuals/scenes.py      the 26 scenes and particles
  visuals/shaders/       Numba-compiled pixel shaders
  visuals/post.py        lens, optics and film grade (linear HDR)
  visuals/flash_guard.py full-frame flash limiter
  video/                 streams frames into FFmpeg
```

Frames go straight to FFmpeg one at a time, so memory use does not grow with song length.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Fonts: Bebas Neue and Space Grotesk, both under the SIL Open Font License (`backend/assets/fonts`).
