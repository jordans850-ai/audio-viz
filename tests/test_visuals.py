import numpy as np
import pytest

from backend.analysis.timeline import Timeline
from backend.visuals.director import MODES, plan
from backend.visuals.flash_guard import FlashCounter, FlashGuard, luminance
from backend.visuals.scenes import SCENES
from backend.visuals.themes import THEME_PRESETS, infer_theme
from backend.visuals.visual_engine import RenderSettings, VisualEngine


def engine(tl, **k):
    return VisualEngine(RenderSettings(**{"width": 256, "height": 144, "fps": tl.fps, "mode": "rave", "quality": "draft", **k}), tl)


@pytest.fixture(scope="module")
def tl(analysis):
    return Timeline.from_analysis(analysis, 24)


@pytest.mark.parametrize("scene", list(SCENES))
def test_every_scene_draws_a_picture(tl, scene):
    img = engine(tl, scene=scene).render_frame(int(20.2 * 24))
    assert img.shape == (144, 256, 3) and img.dtype == np.uint8
    assert 3 < img.mean() < 225, "nearly black or blown out"
    assert img.std() > 8, "flat image"


@pytest.mark.parametrize("w,h", [(144, 256), (144, 144), (342, 144)])
def test_other_shapes(tl, w, h):
    assert engine(tl, width=w, height=h, mode="music-video").render_frame(500).shape == (h, w, 3)


def test_letterbox_only_on_wide_music_videos(tl):
    def bars(**k):
        img = engine(tl, **k).render_frame(500)
        return img[:4].max() == 0 and img[-4:].max() == 0
    assert bars(mode="music-video")
    assert not bars(mode="rave", scene="stage")
    assert engine(tl, mode="music-video", width=144, height=256).active_h == 256


def test_frames_do_not_depend_on_render_order(tl):
    a, b = engine(tl, mode="music-video"), engine(tl, mode="music-video")
    for i in (100, 361, 362):
        a.render_frame(i)
    assert np.array_equal(a.render_frame(365), b.render_frame(365))


@pytest.mark.parametrize("mode", [m for m in MODES if m != "loop"])
def test_cuts_land_on_the_beat_and_cover_the_track(tl, mode):
    shots = plan(tl, infer_theme("neon-cyberpunk"), mode, seed=3).shots
    assert shots[0].start == 0 and shots[-1].end == pytest.approx(60, abs=.1)
    half = 30 / 128
    for a, b in zip(shots, shots[1:]):
        assert a.end == b.start and b.start > a.start
        off = b.start % half
        assert min(off, half - off) < .04
    assert {15.0, 45.0} <= {round(s.start, 0) for s in shots}, "both drops need a cut"


@pytest.mark.parametrize("mode", ["music-video", "rave", "race"])
@pytest.mark.parametrize("theme", list(THEME_PRESETS))
def test_every_drop_opens_somewhere_new(tl, theme, mode):
    for seed in range(4):
        shots = plan(tl, infer_theme(theme), mode, seed=seed).shots
        for a, b in zip(shots, shots[1:]):
            if b.section == "drop" and a.section != "drop":
                assert a.scene != b.scene


def test_seed_changes_the_edit_and_repeats(tl):
    t = infer_theme("cosmic-space")
    runs = [[s.as_dict() for s in plan(tl, t, "music-video", seed=s).shots] for s in (1, 1, 2)]
    assert runs[0] == runs[1] != runs[2]


def test_stills_are_cut_in(tl):
    still = np.full((90, 160, 3), 200, np.uint8)
    e = VisualEngine(RenderSettings(width=256, height=144, mode="music-video", quality="draft"), tl, [still, still])
    idx = [i for i, s in enumerate(e.edit.shots) if s.scene == "plate"]
    assert {e.edit.shots[i].plate for i in idx} == {0, 1}
    s = e.edit.shots[idx[0]]
    assert e.render_frame(int((s.start + s.end) / 2 * 24)).mean() > 20


def test_loop_wraps_onto_its_own_continuation():
    tl = Timeline.from_bpm(128, 1, 24)
    e = engine(tl, mode="loop", scene="synthwave")
    first = next(iter(e.frames())).copy()
    assert np.array_equal(first, e.render_frame(e.n_frames))


def _flashes_per_second(frames, fps):
    """Most flashes inside any one second, per WCAG 2.3.1, measured on the whole frame."""
    c, worst = FlashCounter(), 0
    for i, f in enumerate(frames):
        c.add(i / fps, luminance(f))
        worst = max(worst, c.in_last_second(i / fps) / 2)
    return worst


@pytest.mark.parametrize("theme,mode", [("rave-laser", "rave"), ("night-race", "race"), ("firestorm", "rave"),
                                        ("abstract-particles", "music-video")])
def test_safe_mode_limits_full_frame_flashes(analysis, theme, mode):
    tl = Timeline.from_analysis(analysis, 24, 12, 16)
    e = engine(tl, theme=theme, mode=mode, strobe="safe", intensity=1.5, width=128, height=72)
    assert _flashes_per_second(e.frames(), 24) <= 3


def test_full_strobe_is_not_limited(analysis):
    # Also proves the measurement above can see a strobe
    tl = Timeline.from_analysis(analysis, 24, 12, 7)
    assert _flashes_per_second(engine(tl, theme="rave-laser", strobe="full", intensity=1.5).frames(), 24) > 3


def test_flash_guard_stops_a_hard_strobe():
    guard, out = FlashGuard(), []
    for i in range(72):
        out.append(guard(np.full((72, 128, 3), 230 if i % 4 < 2 else 10, np.uint8), i / 24).copy())
    assert _flashes_per_second(out, 24) <= 3


def test_theme_text():
    assert infer_theme("night-race")["id"] == "night-race"
    red = infer_theme("red and gold race")
    assert red["id"] == "night-race" and red["palette"][1] == (255, 42, 42)
    assert infer_theme("zxqv")["id"] == infer_theme("zxqv")["id"] in THEME_PRESETS
    assert infer_theme("")["id"] in THEME_PRESETS
