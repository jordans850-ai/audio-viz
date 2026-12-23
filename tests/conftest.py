import pytest

from backend.analysis.audio_analysis import AudioAnalyzer
from backend.analysis.demo_track import write_demo_track


@pytest.fixture(scope="session")
def demo_wav(tmp_path_factory):
    return write_demo_track(tmp_path_factory.mktemp("audio") / "demo.wav")


@pytest.fixture(scope="session")
def analysis(demo_wav):
    return AudioAnalyzer(str(demo_wav)).analyze()
