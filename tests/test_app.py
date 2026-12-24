import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as app_module
from backend.pipeline import RenderRequest, check_url
from backend.video.video_assembler import VideoEncoder

FAST = {"mode": "race", "resolution": "720p", "quality": "draft", "clip": "range", "start": "14", "length": "1"}


@pytest.fixture()
def client():
    return TestClient(app_module.app)


@pytest.fixture()
def user(client):
    r = client.post("/api/login", data={"username": app_module.AUTH_USERNAME, "password": app_module.AUTH_PASSWORD}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    return client


def wait(client, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/status/{job_id}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(.2)
    raise AssertionError(f"timed out: {j}")


def test_login_required(client):
    assert client.get("/").status_code == 401 and "Log in" in client.get("/").text
    assert client.post("/api/process", data={"demo": "true"}).status_code == 401
    assert client.post("/api/login", data={"username": "viz", "password": "nope"}).status_code == 401
    assert client.get("/api/health").json()["status"] == "ok"


def test_logout_ends_the_session(user):
    assert user.get("/").status_code == 200
    sid = user.cookies["viz_sid"]
    user.get("/api/logout")
    assert user.get("/api/options", headers={"Cookie": f"viz_sid={sid}"}).status_code == 401


def test_page_assets_exist(user):
    for t in user.get("/api/options").json()["themes"]:
        assert user.get(f"/static/themes/{t['id']}.webp").status_code == 200


def test_upload_to_finished_video(user, demo_wav):
    with open(demo_wav, "rb") as fh:
        r = user.post("/api/process", data=FAST, files={"audio": ("../../evil name.wav", fh, "audio/wav")})
    assert r.status_code == 202, r.text
    job = wait(user, r.json()["id"])
    assert job["status"] == "done", job["message"]
    assert job["result"]["frames"] == 24 and (job["result"]["width"], job["result"]["height"]) == (1280, 720)
    assert job["storyboard"] and user.get(f"/api/storyboard/{job['id']}/0").content[:2] == b"\xff\xd8"
    part = user.get(f"/api/video/{job['id']}", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100 and part.content[4:8] == b"ftyp"
    assert "attachment" in user.get(f"/api/download/{job['id']}").headers["content-disposition"]
    assert not (app_module.UPLOAD_DIR / job["id"]).exists(), "uploads should be cleaned up"
    app_module.jobs[job["id"]].output.unlink()


def test_done_is_never_reported_without_a_result(monkeypatch, tmp_path):
    job = app_module.Job(RenderRequest(demo=True))
    seen = []

    def fake_run(req, workdir, output, progress, cancelled):
        progress(stage="render", progress=50)
        seen.append(job.status)
        progress(stage="done", message="Ready", progress=100)
        seen.append(job.status)
        return {"output": output, "width": 1280}

    monkeypatch.setattr(app_module, "run", fake_run)
    app_module._run_job(job)
    assert seen == ["render", "render"]
    assert job.status == "done" and job.result == {"width": 1280} and job.progress == 100


def test_link_download_is_kept_per_job(user, demo_wav, monkeypatch):
    import shutil
    import yt_dlp

    class FakeYDL:
        def __init__(self, opts): self.out = opts["outtmpl"]
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download): shutil.copy(demo_wav, self.out.replace("%(ext)s", "wav")); return {"title": "x"}
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    r = user.post("/api/process", data={**FAST, "url": "https://youtube.com/watch?v=abc"})
    job = wait(user, r.json()["id"])
    assert job["status"] == "done", job["message"]
    app_module.jobs[job["id"]].output.unlink()


def test_bad_audio_gives_a_clear_message(user):
    r = user.post("/api/process", data=FAST, files={"audio": ("a.mp3", b"not audio at all", "audio/mpeg")})
    job = wait(user, r.json()["id"])
    assert job["status"] == "error" and "no audio I can read" in job["message"]


def test_cancel_stops_and_leaves_nothing(user):
    r = user.post("/api/process", data={"demo": "true", "resolution": "1080p"})
    job_id = r.json()["id"]
    user.post(f"/api/cancel/{job_id}")
    assert wait(user, job_id)["status"] == "cancelled"
    assert not list(app_module.OUTPUT_DIR.glob(f"{job_id}*"))


@pytest.mark.parametrize("data", [
    {}, {"demo": "true", "url": "https://youtube.com/watch?v=1"}, {"demo": "true", "fps": "17"}, {"demo": "true", "mode": "nope"},
    {"demo": "true", "intensity": "nan"}, {"mode": "loop", "bpm": "9000"}, {"url": "file:///etc/passwd"},
    {"url": "http://127.0.0.1/x"}, {"url": "http://169.254.169.254/latest"}, {"url": "https://open.spotify.com/track/1"},
])
def test_bad_requests_are_rejected(user, data):
    r = user.post("/api/process", data=data)
    assert r.status_code == 422 and r.json()["detail"]


def test_public_links_pass():
    check_url("https://soundcloud.com/artist/track")
    assert RenderRequest(demo=True, aspect="9:16").validate().size == (1080, 1920)
    assert RenderRequest(demo=True, aspect="21:9").validate().size == (2560, 1080)


def test_encoder_removes_partial_file_on_failure(tmp_path):
    out = tmp_path / "v.mp4"
    with pytest.raises(KeyError):
        with VideoEncoder(out, 64, 64, 24) as enc:
            enc.write(np.zeros((64, 64, 3), np.uint8))
            raise KeyError("boom")
    assert list(tmp_path.iterdir()) == []
