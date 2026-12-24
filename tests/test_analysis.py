"""Checked against the demo synth, where every kick, bar and drop time is known exactly."""
import numpy as np
import pytest

from backend.analysis.audio_analysis import AudioAnalyzer
from backend.analysis.demo_track import ARRANGEMENT, write_demo_track
from backend.analysis.timeline import Timeline
from backend.pipeline import pick_highlight


def test_tempo_and_bars(analysis):
    assert analysis["tempo"] == pytest.approx(128, abs=.1)
    bars = np.arange(0, 60, 1.875)
    found = np.array(analysis["downbeats"])
    assert max(np.abs(found - b).min() for b in bars) < .03


def test_sections_match_arrangement(analysis):
    got = [(s["kind"], s["start"]) for s in analysis["sections"]]
    want, t = [], 0.0
    for name, bars in ARRANGEMENT:
        want.append((name, t))
        t += bars * 1.875
    assert [k for k, _ in got] == [k for k, _ in want]
    assert np.allclose([s for _, s in got], [s for _, s in want], atol=.04)


def test_kicks_are_found_only_where_they_exist(analysis):
    beat = 60 / 128
    truth = np.array([d + k * beat for d in (15.0, 45.0) for k in range(32)])
    hits = np.array([t for t, _ in analysis["kicks"]])
    assert len(hits) == len(truth)
    assert max(np.abs(hits - t).min() for t in truth) < .03


def test_drum_and_bass_drop_time(tmp_path):
    # Tracked at half tempo, which used to put the drop a third of a second late
    a = AudioAnalyzer(str(write_demo_track(tmp_path / "dnb.wav", 174))).analyze()
    assert a["drops"][0] == pytest.approx(8 * 240 / 174, abs=.04)


def test_silence_does_not_crash(tmp_path):
    import wave
    p = tmp_path / "s.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(22050)
        w.writeframes(b"\0\0" * 22050 * 6)
    a = AudioAnalyzer(str(p)).analyze()
    tl = Timeline.from_analysis(a, 24)
    f = tl.frame(50)
    assert np.isfinite([f.kick, f.bass, f.energy, f.travel, f.bar]).all()


def test_highlight_contains_the_drop(analysis):
    s = pick_highlight(analysis, 15)
    assert any(s < d < s + 8 for d in analysis["drops"])


def test_loop_is_whole_frames_and_on_tempo():
    for bpm in (90, 128, 140, 174):
        tl = Timeline.from_bpm(bpm, 8, 30)
        assert tl.tempo == pytest.approx(bpm, rel=.003)
        assert tl.n > tl.loop_frames
