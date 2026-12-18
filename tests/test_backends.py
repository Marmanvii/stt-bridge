"""Checks the faster-whisper backend without installing it.

A stub module stands in for faster_whisper and ctranslate2, so this runs on any
machine that has fastapi and numpy: the engine venv or CI.
"""

import importlib.util
import os
import sys
import tempfile
import types
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stub_modules():
    calls = {"init": [], "transcribe": [], "fail_cuda": False}

    class Word:
        def __init__(self, word, start, end):
            self.word, self.start, self.end = word, start, end

    class Segment:
        def __init__(self, text, start, end, words):
            self.text, self.start, self.end, self.words = text, start, end, words

    class Info:
        language = "es"

    class FakeModel:
        def __init__(self, model, device, compute_type):
            calls["init"].append((model, device, compute_type))
            if calls.get("fail_cuda") and device == "cuda":
                raise RuntimeError("cublas not found")

        def transcribe(self, path, **kwargs):
            calls["transcribe"].append(kwargs)
            segments = [
                Segment(" Hola mundo.", 0.0, 1.2, [Word("Hola", 0.0, 0.4), Word("mundo", 0.5, 1.2)]),
                Segment(" Segunda frase.", 1.5, 2.4, []),
            ]
            return iter(segments), Info()

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeModel
    sys.modules["faster_whisper"] = fake

    ct2 = types.ModuleType("ctranslate2")
    ct2.get_cuda_device_count = lambda: 0
    sys.modules["ctranslate2"] = ct2
    return calls, ct2


def load_bridge():
    os.environ["STT_BRIDGE_BACKEND"] = "faster-whisper"
    spec = importlib.util.spec_from_file_location("bridge", os.path.join(ROOT, "src", "bridge.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["bridge"] = module
    spec.loader.exec_module(module)
    return module


def a_wav():
    path = tempfile.mktemp(suffix=".wav")
    samples = (np.sin(2 * np.pi * 440 * np.arange(16000) / 16000) * 8000).astype(np.int16)
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(samples.tobytes())
    return path


def test_backend_selection():
    bridge = load_bridge()
    bridge.BACKEND_ENV = ""
    original = sys.platform
    try:
        sys.platform = "win32"
        assert bridge.backend_name() == "faster-whisper"
        sys.platform = "darwin"
        assert bridge.backend_name() == "mlx"
        sys.platform = "linux"
        assert bridge.backend_name() == "mlx"
    finally:
        sys.platform = original
    bridge.BACKEND_ENV = "faster-whisper"


def test_transcribe_and_cache():
    calls, _ = stub_modules()
    bridge = load_bridge()
    path = a_wav()
    channel, notes = bridge.transcribe(path, "es", "clean", ["Meetlog"])
    assert channel.transcript == "Hola mundo. Segunda frase.", channel.transcript
    assert channel.language == "es"
    assert [w.text for w in channel.words] == ["Hola", "mundo", "Segunda", "frase."]
    assert channel.words[0].start == 0.0 and channel.words[1].end == 1.2
    assert notes == []
    assert calls["transcribe"][0]["language"] == "es"
    assert calls["transcribe"][0]["word_timestamps"] is True
    assert calls["transcribe"][0]["initial_prompt"] == "Meetlog"
    assert len(calls["init"]) == 1
    assert calls["init"][0][0] == bridge.MODEL

    bridge.transcribe(path, "auto", "clean", [])
    assert len(calls["init"]) == 1, "model was loaded twice"
    assert calls["transcribe"][1]["language"] is None


def test_capabilities():
    stub_modules()
    bridge = load_bridge()
    caps = bridge.capabilities(None)
    assert caps["language"] is True
    assert caps["word_timestamps"] is True
    assert caps["transcript_mode"] is False
    assert caps["hotwords"] is False


def test_cuda_is_chosen_when_available():
    calls, ct2 = stub_modules()
    bridge = load_bridge()
    ct2.get_cuda_device_count = lambda: 1
    bridge.free_model("test")
    bridge.load_model()
    assert calls["init"][-1][1:] == ("cuda", "float16")
    ct2.get_cuda_device_count = lambda: 0


def test_cuda_load_failure_falls_back_to_cpu():
    calls, ct2 = stub_modules()
    bridge = load_bridge()
    ct2.get_cuda_device_count = lambda: 1
    calls["fail_cuda"] = True
    bridge.free_model("test")
    bridge.load_model()
    assert calls["init"][-1][1:] == ("cpu", "int8")
    assert bridge.device_name() == "cpu (int8)"
    calls["fail_cuda"] = False
    ct2.get_cuda_device_count = lambda: 0


def test_cached_model_path_uses_the_local_cache_only():
    bridge = load_bridge()
    folder = tempfile.mkdtemp()
    assert bridge.cached_model_path(folder) == folder
    calls = []

    fake = types.ModuleType("huggingface_hub")

    def snapshot_download(repo, **kwargs):
        calls.append((repo, kwargs))
        if not kwargs.get("local_files_only"):
            raise AssertionError("cached_model_path touched the network")
        return "/cached/snapshot"

    fake.snapshot_download = snapshot_download
    original = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = fake
    try:
        assert bridge.cached_model_path("org/model") == "/cached/snapshot"
        assert calls[-1][1]["local_files_only"] is True
        assert "*.safetensors" in calls[-1][1]["allow_patterns"]
    finally:
        if original is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = original


def test_free_model_resets():
    calls, _ = stub_modules()
    bridge = load_bridge()
    bridge.load_model()
    first = len(calls["init"])
    bridge.free_model("idle")
    bridge.load_model()
    assert len(calls["init"]) == first + 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all passed")
