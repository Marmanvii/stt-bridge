#!/usr/bin/env python3
"""Local STT bridge: serves any MLX speech model over Deepgram- and
OpenAI-compatible HTTP APIs. Managed by the stt-bridge Rust app, but runs
standalone too:

    STT_BRIDGE_MODEL=CohereLabs/cohere-transcribe-2.0 python bridge.py

Sections: configuration, capabilities, engine, routes.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import ipaddress
import json
import logging
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import wave
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import uvicorn
from dataclasses import dataclass, field
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse

# --- configuration ---------------------------------------------------------

BACKEND_ENV = os.environ.get("STT_BRIDGE_BACKEND", "").strip().lower()
MLX_DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0"
WHISPER_DEFAULT_MODEL = "Systran/faster-whisper-large-v3"


def backend_name() -> str:
    """Which runtime runs the checkpoint.

    MLX on macOS and Linux. Windows has no MLX, so it uses CTranslate2 through
    faster-whisper instead. STT_BRIDGE_BACKEND forces one for testing.
    """
    if BACKEND_ENV:
        return BACKEND_ENV
    return "faster-whisper" if sys.platform == "win32" else "mlx"


MODEL = os.environ.get(
    "STT_BRIDGE_MODEL",
    WHISPER_DEFAULT_MODEL if sys.platform == "win32" else MLX_DEFAULT_MODEL,
)
HOST = os.environ.get("STT_BRIDGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("STT_BRIDGE_PORT", "8477"))
IDLE_SECS = float(os.environ.get("STT_BRIDGE_IDLE_SECS", "300"))
MODE_DEFAULT = os.environ.get("STT_BRIDGE_TRANSCRIPT_MODE", "clean").lower()
FORCE_LANGUAGE = os.environ.get("STT_BRIDGE_LANGUAGE", "").strip()
API_DEEPGRAM = os.environ.get("STT_BRIDGE_API_DEEPGRAM", "1") not in ("0", "false", "no", "")
API_OPENAI = os.environ.get("STT_BRIDGE_API_OPENAI", "1") not in ("0", "false", "no", "")
WARM_MODE = os.environ.get("STT_BRIDGE_WARM_MODE", "none").strip().lower()
WARM_TARGET = os.environ.get("STT_BRIDGE_WARM_TARGET", "").strip()
WARM_QUERY = os.environ.get("STT_BRIDGE_WARM_QUERY", "").strip()

MAX_BODY = 512 * 1024 * 1024
PREWARM_RETRY_SECS = 60
TMP_PREFIX = "stt-bridge-"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=os.sys.stdout,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("stt-bridge")

SUPPORTED_LANGUAGES = {
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
}
LANGUAGE_ALIASES = {
    "english": "en", "spanish": "es", "castilian": "es", "german": "de", "french": "fr",
    "italian": "it", "portuguese": "pt", "dutch": "nl", "polish": "pl", "greek": "el",
    "arabic": "ar", "japanese": "ja", "korean": "ko", "vietnamese": "vi", "chinese": "zh",
    "mandarin": "zh", "eng": "en", "spa": "es", "deu": "de", "fra": "fr", "fre": "fr",
    "ita": "it", "por": "pt", "nld": "nl", "dut": "nl", "pol": "pl", "ell": "el",
    "gre": "el", "ara": "ar", "jpn": "ja", "kor": "ko", "vie": "vi", "zho": "zh", "chi": "zh",
}

_model = None
_last_activity = 0.0
_inflight = 0
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
DIARIZER_MODEL = os.environ.get(
    "STT_BRIDGE_DIARIZER_MODEL",
    "mlx-community/diar_streaming_sortformer_4spk-v2.1-fp16",
)
_diarizer = None
_diarizer_error: str | None = None
_diarizer_session: str | None = None
_diarizer_state = None
_diarizer_prefetching = False
_diarizer_prefetch_failed_at = 0.0
_diarizer_last_warning: str | None = None

# Same checkpoint patterns mlx_audio accepts, so a snapshot downloaded by
# mlx_audio also satisfies local_files_only cache lookups.
MODEL_FILE_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.py",
    "*.npz",
    "*.pth",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jinja",
    "*.jsonl",
    "*.yaml",
    "*.wav",
]

# --- capabilities ----------------------------------------------------------


def norm_language(value) -> str:
    """Return an ISO-639-1 code, or "auto"."""
    if FORCE_LANGUAGE:
        value = FORCE_LANGUAGE
    if not value:
        return "auto"
    raw = str(value).strip().lower()
    if raw in ("", "auto", "unknown", "none", "multi"):
        return "auto"
    for part in (raw, raw.replace("_", "-").split("-")[0]):
        if part in SUPPORTED_LANGUAGES:
            return part
        if part in LANGUAGE_ALIASES:
            return LANGUAGE_ALIASES[part]
    return "auto"


def probe_capabilities(model) -> dict:
    """Which generate() knobs this checkpoint actually honours.

    Only explicit parameters count: several models accept **kwargs and would
    silently ignore anything we passed.
    """
    import inspect

    try:
        signature = inspect.signature(model.generate)
        params = {
            name
            for name, param in signature.parameters.items()
            if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
            and name not in ("self", "audio")
        }
    except (TypeError, ValueError):
        params = set()
    return {
        "params": sorted(params),
        "language": "language" in params,
        "transcript_mode": "transcript_mode" in params,
        "word_timestamps": "word_timestamps" in params,
        "hotwords": "hotwords" in params,
        "segments": True,
    }


_capabilities: dict | None = None
_device: str | None = None


def capabilities(model) -> dict:
    global _capabilities
    if _capabilities is None:
        if backend_name() == "faster-whisper":
            _capabilities = {
                "params": [],
                "language": True,
                "transcript_mode": False,
                "word_timestamps": True,
                "hotwords": False,
                "segments": True,
            }
        else:
            _capabilities = probe_capabilities(model)
    return _capabilities


def build_generate_kwargs(caps: dict, language: str, mode: str, hotwords: list[str]) -> tuple[dict, list[str]]:
    """Translate a normalised request into this checkpoint's parameters."""
    kwargs: dict = {}
    notes: list[str] = []

    if caps["language"] and language != "auto":
        kwargs["language"] = language
    elif language != "auto":
        notes.append(f"language {language} ignored; model detects it")

    if mode != MODE_DEFAULT or caps["transcript_mode"]:
        if caps["transcript_mode"]:
            kwargs["transcript_mode"] = mode
        elif mode == "verbatim":
            notes.append("verbatim requested; model has no transcript_mode (fillers kept)")

    if caps["word_timestamps"]:
        kwargs["word_timestamps"] = True
    else:
        notes.append("model has no native word timestamps")

    if hotwords and caps["hotwords"]:
        kwargs["hotwords"] = hotwords
    elif hotwords:
        notes.append("hotwords ignored; model has no vocabulary bias")

    return kwargs, notes


# --- transcript model ------------------------------------------------------


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Segment:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    speaker: int | None = None


@dataclass
class Channel:
    transcript: str
    language: str
    words: list[Word] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    duration: float = 0.0


@dataclass
class Transcription:
    channels: list[Channel]
    duration: float
    notes: list[str] = field(default_factory=list)


# --- engine ---------------------------------------------------------------

def device_name() -> str:
    global _device
    if _device is None:
        if backend_name() == "faster-whisper":
            _device = "unknown"
        else:
            try:
                import mlx.core as mx

                _device = str(mx.default_device())
            except Exception:
                _device = "unknown"
    return _device


def whisper_cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def load_whisper_model():
    global _device
    from faster_whisper import WhisperModel

    device = os.environ.get("STT_BRIDGE_WHISPER_DEVICE", "").strip().lower()
    compute = os.environ.get("STT_BRIDGE_WHISPER_COMPUTE", "").strip()
    if not device:
        device = "cuda" if whisper_cuda_available() else "cpu"
    if not compute:
        compute = "float16" if device == "cuda" else "int8"
    try:
        model = WhisperModel(MODEL, device=device, compute_type=compute)
    except Exception as exc:
        if device != "cuda":
            raise
        # A driver with CUDA devices but no cuBLAS/cuDNN libraries fails here.
        log.warning("cuda load failed (%s); falling back to cpu int8", exc)
        device, compute = "cpu", "int8"
        model = WhisperModel(MODEL, device=device, compute_type=compute)
    _device = f"{device} ({compute})"
    return model


def cached_model_path(model: str) -> str | None:
    """Local path for a downloaded checkpoint, without touching the network."""
    path = Path(model).expanduser()
    if path.exists():
        return str(path)
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            model,
            local_files_only=True,
            allow_patterns=MODEL_FILE_PATTERNS,
        )
    except Exception:
        return None


def prefetch_diarizer() -> None:
    """Fetch the diarizer in the background so requests never wait on it."""
    global _diarizer_prefetching, _diarizer_prefetch_failed_at
    if _diarizer_prefetching:
        return
    if cached_model_path(DIARIZER_MODEL) is not None:
        return
    if time.time() - _diarizer_prefetch_failed_at < PREWARM_RETRY_SECS:
        return
    _diarizer_prefetching = True

    def run() -> None:
        global _diarizer_prefetching, _diarizer_prefetch_failed_at
        try:
            from huggingface_hub import snapshot_download

            started = time.perf_counter()
            log.info("downloading diarizer %s", DIARIZER_MODEL)
            snapshot_download(
                DIARIZER_MODEL,
                allow_patterns=MODEL_FILE_PATTERNS,
            )
            log.info("downloaded diarizer in %.1fs", time.perf_counter() - started)
        except Exception as exc:
            _diarizer_prefetch_failed_at = time.time()
            log.warning("diarizer download failed: %s", exc)
        finally:
            _diarizer_prefetching = False

    threading.Thread(target=run, name="diarizer-download", daemon=True).start()


def load_model():
    global _model, _last_activity
    if _model is not None:
        return _model
    started = time.perf_counter()
    log.info("loading %s (%s)", MODEL, backend_name())
    if backend_name() == "faster-whisper":
        _model = load_whisper_model()
    else:
        from mlx_audio.stt import load

        source = cached_model_path(MODEL) or MODEL
        _model = load(source)
        prefetch_diarizer()
    _last_activity = time.time()
    caps = capabilities(_model)
    log.info(
        "loaded %s on %s in %.1fs (language=%s transcript_mode=%s word_timestamps=%s hotwords=%s)",
        MODEL,
        device_name(),
        time.perf_counter() - started,
        caps["language"],
        caps["transcript_mode"],
        caps["word_timestamps"],
        caps["hotwords"],
    )
    return _model


def release_buffers() -> None:
    """Return freed inference buffers to the OS after a request."""
    gc.collect()
    if backend_name() == "faster-whisper":
        return
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def free_model(reason: str) -> None:
    global _model, _device
    _model = None
    _device = None
    free_diarizer()
    release_buffers()
    log.info("released weights (%s)", reason)


def free_diarizer() -> None:
    global _diarizer, _diarizer_error, _diarizer_session, _diarizer_state
    if _diarizer is not None:
        log.info("released diarizer")
    _diarizer = None
    _diarizer_error = None
    _diarizer_session = None
    _diarizer_state = None


def load_diarizer():
    global _diarizer, _diarizer_error
    if _diarizer is not None:
        return _diarizer
    if backend_name() == "faster-whisper":
        raise RuntimeError("local diarization needs the MLX backend")
    if _diarizer_error:
        raise RuntimeError(_diarizer_error)
    source = cached_model_path(DIARIZER_MODEL)
    if source is None:
        prefetch_diarizer()
        raise RuntimeError("diarizer model is still downloading")
    try:
        started = time.perf_counter()
        log.info("loading diarizer %s", DIARIZER_MODEL)
        from mlx_audio.vad import load as load_vad

        _diarizer = load_vad(source)
        log.info("loaded diarizer in %.1fs", time.perf_counter() - started)
        return _diarizer
    except Exception as exc:
        _diarizer_error = str(exc)
        raise


def read_mono_wave(path: str):
    import numpy as np

    try:
        with wave.open(path, "rb") as handle:
            channels = handle.getnchannels()
            rate = handle.getframerate()
            width = handle.getsampwidth()
            if width != 2 or rate != 16_000:
                return None
            raw = handle.readframes(handle.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples
    except Exception as exc:
        log.warning("could not read audio for diarization: %s", exc)
        return None


def diarize_path(path: str, session: str = "") -> list[tuple[float, float, int]]:
    """Stream a clip through Sortformer and return local speaker segments."""
    global _diarizer_session, _diarizer_state

    samples = read_mono_wave(path)
    if samples is None or len(samples) == 0:
        return []
    model = load_diarizer()
    proc = model._processor_config
    frames = model.config.fc_encoder_config
    frame_duration = (proc.hop_length * frames.subsampling_factor) / proc.sampling_rate
    session = (session or "default")[:128]
    if session != _diarizer_session or _diarizer_state is None:
        _diarizer_session = session
        _diarizer_state = model.init_streaming_state()
    state = _diarizer_state
    base = state.frames_processed * frame_duration
    duration = len(samples) / 16_000
    ranges: list[tuple[float, float, int]] = []
    step = 8 * 16_000
    for offset in range(0, len(samples), step):
        chunk = samples[offset : offset + step]
        if len(chunk) < 1600:
            import numpy as np

            chunk = np.pad(chunk, (0, 1600 - len(chunk)))
        output, state = model.feed(
            chunk,
            state,
            sample_rate=16_000,
            threshold=0.5,
            min_duration=0.08,
            merge_gap=0.16,
        )
        for segment in output.segments:
            start = max(0.0, segment.start - base)
            end = min(duration, segment.end - base)
            if end > start:
                ranges.append((start, end, int(segment.speaker)))
    _diarizer_state = state
    return ranges


def _word_speaker(start: float, end: float, ranges) -> int:
    best_speaker = 0
    best_overlap = 0.0
    for left, right, speaker in ranges:
        overlap = min(end, right) - max(start, left)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = speaker
    if best_overlap > 0.0:
        return best_speaker
    midpoint = (start + end) / 2.0
    nearest = min(ranges, key=lambda item: abs((item[0] + item[1]) / 2.0 - midpoint))
    return nearest[2]


def join_words(words: list[Word]) -> str:
    text = ""
    for word in words:
        value = word.text.strip()
        if not value:
            continue
        if not text:
            text = value
            continue
        if value[0] in ",.!?;:%)]}":
            text += value
        elif text[-1] in "([{¿¡":
            text += value
        else:
            text += " " + value
    return text


def apply_diarization(channel: Channel, ranges: list[tuple[float, float, int]]) -> Channel:
    if not ranges:
        return channel
    segments: list[Segment] = []
    for segment in channel.segments:
        if not segment.words:
            speaker = _word_speaker(segment.start, segment.end, ranges)
            segments.append(
                Segment(
                    text=segment.text,
                    start=segment.start,
                    end=segment.end,
                    words=segment.words,
                    speaker=speaker,
                )
            )
            continue
        groups: list[tuple[int, list[Word]]] = []
        for word in segment.words:
            speaker = _word_speaker(word.start, word.end, ranges)
            if groups and groups[-1][0] == speaker:
                groups[-1][1].append(word)
            else:
                groups.append((speaker, [word]))
        for speaker, words in groups:
            text = join_words(words)
            if not text:
                continue
            segments.append(
                Segment(
                    text=text,
                    start=words[0].start,
                    end=words[-1].end,
                    words=words,
                    speaker=speaker,
                )
            )
    channel.segments = segments
    return channel


def transcribe_request(
    path: str,
    language: str,
    mode: str,
    hotwords: list[str],
    diarize: bool = False,
    session: str = "",
):
    channel, notes = transcribe(path, language, mode, hotwords)
    if diarize:
        global _diarizer_last_warning
        try:
            ranges = diarize_path(path, session)
        except Exception as exc:
            message = str(exc)
            if message != _diarizer_last_warning:
                log.warning("diarization unavailable: %s", message)
                _diarizer_last_warning = message
            ranges = []
        if ranges:
            channel = apply_diarization(channel, ranges)
    return channel, notes


def transcribe_whisper(path: str, language: str, mode: str, hotwords: list[str]):
    model = load_model()
    started = time.perf_counter()
    segments, info = model.transcribe(
        path,
        language=None if language == "auto" else language,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
        initial_prompt=", ".join(hotwords) if hotwords else None,
    )
    collected = []
    texts = []
    for segment in segments:
        words = [
            {"word": word.word, "start": float(word.start), "end": float(word.end)}
            for word in (getattr(segment, "words", None) or [])
        ]
        text = (segment.text or "").strip()
        collected.append(
            {
                "text": text,
                "start": float(segment.start),
                "end": float(segment.end),
                "words": words,
            }
        )
        if text:
            texts.append(text)
    result = SimpleNamespace(
        text=" ".join(texts),
        language=getattr(info, "language", None) or language,
        segments=collected,
    )
    log.info(
        "transcribed %s in %.1fs (backend=faster-whisper lang=%s mode=%s)",
        Path(path).name,
        time.perf_counter() - started,
        language,
        mode,
    )
    notes = ["faster-whisper has no verbatim mode"] if mode == "verbatim" else []
    channel = to_channel(result, language, audio_duration(path))
    return channel, notes


def transcribe(path: str, language: str, mode: str, hotwords: list[str] | None = None):
    if backend_name() == "faster-whisper":
        return transcribe_whisper(path, language, mode, hotwords or [])
    model = load_model()
    caps = capabilities(model)
    kwargs, notes = build_generate_kwargs(caps, language, mode, hotwords or [])
    started = time.perf_counter()
    result = model.generate(path, **kwargs)
    log.info(
        "transcribed %s in %.1fs (lang=%s mode=%s kwargs=%s%s)",
        Path(path).name,
        time.perf_counter() - started,
        language,
        mode,
        ",".join(sorted(kwargs)) or "-",
        f" | {'; '.join(notes)}" if notes else "",
    )
    channel = to_channel(result, language, audio_duration(path))
    for note in channel.notes:
        if note not in notes:
            notes.append(note)
    return channel, notes


def to_segments(result) -> list[Segment]:
    segments = []
    for raw in getattr(result, "segments", None) or []:
        words = [
            Word(
                text=str(word.get("word", "") or ""),
                start=float(word.get("start", 0.0) or 0.0),
                end=float(word.get("end", 0.0) or 0.0),
            )
            for word in raw.get("words") or []
        ]
        segments.append(
            Segment(
                text=str(raw.get("text", "") or ""),
                start=float(raw.get("start", 0.0) or 0.0),
                end=float(raw.get("end", 0.0) or 0.0),
                words=words,
            )
        )
    return segments


def interpolate_words(segment: Segment) -> list[Word]:
    """Spread a segment's text over its duration, proportional to token length."""
    tokens = segment.text.split()
    span = max(segment.end - segment.start, 0.0)
    if not tokens or span <= 0:
        return []
    total = sum(len(token) for token in tokens)
    words = []
    cursor = segment.start
    for token in tokens:
        share = len(token) / total * span
        words.append(Word(text=token, start=round(cursor, 3), end=round(cursor + share, 3)))
        cursor += share
    return words


def audio_duration(path: str) -> float:
    try:
        import miniaudio

        return float(miniaudio.get_file_info(path).duration)
    except Exception:
        return 0.0


def to_channel(result, language: str, duration: float = 0.0) -> Channel:
    segments = to_segments(result)
    if not segments:
        text = (getattr(result, "text", "") or "").strip()
        if text:
            segments = [Segment(text=text, start=0.0, end=duration)]
    interpolated = False
    for segment in segments:
        if not segment.words:
            segment.words = interpolate_words(segment)
            interpolated = interpolated or bool(segment.words)
    words = [word for segment in segments for word in segment.words]
    channel = Channel(
        transcript=getattr(result, "text", "") or "",
        language=getattr(result, "language", None) or language,
        words=words,
        segments=segments,
        duration=duration,
    )
    channel.notes = ["word timings interpolated from segments"] if interpolated else []
    return channel


def sweep_temp() -> None:
    """Remove audio left behind by a previous run that was killed mid-request."""
    for stale in Path(tempfile.gettempdir()).glob(f"{TMP_PREFIX}*"):
        try:
            stale.unlink()
        except OSError:
            pass


def safe_fetch(url: str) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme}")
    host = parsed.hostname or ""
    for info in socket.getaddrinfo(host, None):
        address = ipaddress.ip_address(info[4][0])
        if address.is_private or address.is_loopback or address.is_link_local or address.is_reserved:
            raise ValueError(f"refusing to fetch from {address}")
    with urllib.request.urlopen(url, timeout=180) as response:  # noqa: S310
        data = response.read(MAX_BODY + 1)
    if len(data) > MAX_BODY:
        raise ValueError("remote audio is too large")
    return data


def split_channels(path: str) -> list[str]:
    """One mono 16 kHz file per channel; the original file when already mono."""
    try:
        import miniaudio

        info = miniaudio.get_file_info(path)
        channels = int(info.nchannels)
        if channels <= 1:
            return [path]
        decoded = miniaudio.decode_file(
            path,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=channels,
            sample_rate=16000,
        )
        frames = np.frombuffer(bytes(decoded.samples), dtype=np.float32).reshape(-1, channels)
    except Exception as exc:
        log.warning("channel split failed (%s); using one stream", exc)
        return [path]

    paths = []
    for index in range(channels):
        pcm = (np.clip(frames[:, index], -1.0, 1.0) * 32767).astype(np.int16)
        handle = tempfile.NamedTemporaryFile(prefix=TMP_PREFIX, suffix=f".ch{index}.wav", delete=False)
        handle.close()
        with wave.open(handle.name, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(pcm.tobytes())
        paths.append(handle.name)
    log.info("split %d channels", channels)
    return paths


def parent_guard() -> None:
    """Exit if the supervising app disappears."""
    original = os.getppid()
    while True:
        time.sleep(3)
        if os.getppid() != original:
            log.warning("parent process exited — shutting down")
            os._exit(0)


def _process_running(names: str) -> bool:
    wanted = [n.strip().lower() for n in names.split(",") if n.strip()]
    if not wanted:
        return False
    try:
        listing = subprocess.run(
            ["ps", "-Ao", "comm="], capture_output=True, text=True, timeout=3
        ).stdout
    except Exception:
        return False
    return any(name in line.lower() for line in listing.splitlines() for name in wanted)


def _sqlite_active(path: str, query: str) -> bool:
    db = Path(os.path.expanduser(path))
    if not db.exists():
        return False
    if not query.strip():
        stamped = [db, Path(f"{db}-wal")]
        newest = max((p.stat().st_mtime for p in stamped if p.exists()), default=0.0)
        return time.time() - newest < 15
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1.0)
    try:
        return con.execute(query).fetchone() is not None
    except sqlite3.Error as exc:
        log.debug("warm query failed: %s", exc)
        return False
    finally:
        con.close()


def warm_active() -> bool:
    global _warm_probe_failures, WARM_MODE
    if WARM_MODE == "process":
        return _process_running(WARM_TARGET)
    if WARM_MODE != "sqlite":
        return False
    try:
        return _sqlite_active(WARM_TARGET, WARM_QUERY)
    except PermissionError as exc:
        _warm_probe_failures += 1
        if _warm_probe_failures >= WARM_MAX_PROBE_FAILURES:
            WARM_MODE = "none"
            log.warning("cannot read %s (%s); warm-up disabled", WARM_TARGET, exc)
        return False


_prewarm_failed_at = 0.0
_warm_probe_failures = 0
WARM_MAX_PROBE_FAILURES = 5


def prewarm() -> None:
    global _prewarm_failed_at
    try:
        load_model()
    except Exception as exc:
        _prewarm_failed_at = time.time()
        log.warning("pre-warm failed (retrying in %ss): %s", PREWARM_RETRY_SECS, exc)


def monitor() -> None:
    global _last_activity
    while True:
        time.sleep(5)
        try:
            if warm_active():
                with _lock:
                    _last_activity = time.time()
                if _model is None and time.time() - _prewarm_failed_at > PREWARM_RETRY_SECS:
                    _executor.submit(prewarm)
            with _lock:
                idle = time.time() - _last_activity
                busy = _inflight > 0
            if _model is not None and not busy and idle > IDLE_SECS:
                _executor.submit(free_model, f"idle {idle:.0f}s")
        except Exception:
            log.exception("monitor tick failed")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio

    app.state.loop = asyncio.get_running_loop()
    sweep_temp()
    log.info(
        "bridge on http://%s:%s model=%s idle=%ss warm=%s apis=%s",
        HOST, PORT, MODEL, IDLE_SECS, WARM_MODE,
        ",".join(n for n, on in (("deepgram", API_DEEPGRAM), ("openai", API_OPENAI)) if on),
    )
    if backend_name() != "faster-whisper":
        try:
            import mlx.core as mx

            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(256 * 1024 * 1024)
        except Exception:
            pass
    threading.Thread(target=monitor, name="idle-monitor", daemon=True).start()
    threading.Thread(target=parent_guard, name="parent-guard", daemon=True).start()
    yield


# --- serializers -----------------------------------------------------------


def disabled(flavor: str) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "message": f"the {flavor} API flavor is disabled in settings",
                "enabled": [
                    name
                    for name, on in (("deepgram", API_DEEPGRAM), ("openai", API_OPENAI))
                    if on
                ],
            }
        },
        status_code=404,
    )


def deepgram_payload(transcription: Transcription, raw: bytes) -> dict:
    duration = max(
        transcription.duration,
        max(
            (word.end for channel in transcription.channels for word in channel.words),
            default=0.0,
        ),
    )
    channels = [
        {
            "alternatives": [
                {
                    "transcript": channel.transcript,
                    "confidence": 1.0,
                    "words": [
                        {
                            "word": word.text,
                            "punctuated_word": word.text,
                            "start": word.start,
                            "end": word.end,
                            "confidence": 1.0,
                        }
                        for word in channel.words
                    ],
                }
            ],
            "detected_language": channel.language,
            "language_confidence": 1.0,
        }
        for channel in transcription.channels
    ]
    return {
        "metadata": {
            "transaction_key": "deprecated",
            "request_id": uuid.uuid4().hex,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "duration": duration,
            "channels": len(channels),
            "models": [MODEL],
            "model_info": {"name": MODEL},
        },
        "results": {"channels": channels},
    }


def openai_payload(transcription: Transcription, response_format: str):
    channel = transcription.channels[0] if transcription.channels else Channel("", "auto")
    headers = {"x-stt-bridge-notes": "; ".join(transcription.notes)} if transcription.notes else {}
    if response_format == "text":
        return PlainTextResponse(channel.transcript, headers=headers)

    segments = []
    for index, segment in enumerate(channel.segments):
        item = {
            "id": index,
            "start": segment.start,
            "end": segment.end,
            "text": segment.text,
            "words": [
                {"word": word.text, "start": word.start, "end": word.end}
                for word in segment.words
            ],
        }
        if segment.speaker is not None:
            item["speaker"] = segment.speaker
        segments.append(item)
    if response_format in ("", "json") and not segments:
        return JSONResponse({"text": channel.transcript}, headers=headers)
    return JSONResponse(
        {
            "task": "transcribe",
            "language": channel.language,
            "text": channel.transcript,
            "segments": segments,
            "words": [
                {"word": word.text, "start": word.start, "end": word.end}
                for word in channel.words
            ],
        },
        headers=headers,
    )


# --- routes ----------------------------------------------------------------

app = FastAPI(title="stt-bridge", lifespan=lifespan)


@app.middleware("http")
async def _log_requests(request: Request, call_next):
    response = await call_next(request)
    log.info("REQ %s %s -> %s", request.method, request.url.path, response.status_code)
    return response


@app.get("/")
@app.get("/v1")
@app.get("/v1/")
def root():
    with _lock:
        return {"status": "ok", "model": MODEL, "loaded": _model is not None}


@app.get("/health")
def health():
    with _lock:
        return {
            "status": "ok",
            "model": MODEL,
            "loaded": _model is not None,
            "idle_secs": round(time.time() - _last_activity, 1) if _last_activity else None,
            "idle_unload_secs": IDLE_SECS,
            "apis": [
                name
                for name, enabled in (("deepgram", API_DEEPGRAM), ("openai", API_OPENAI))
                if enabled
            ],
            "warm": WARM_MODE,
            "backend": backend_name(),
            "device": device_name(),
            "capabilities": _capabilities if _model is not None else None,
        }


@app.get("/v1/models")
@app.get("/models")
def models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


async def run(
    request: Request,
    paths: list[str],
    language: str,
    mode: str,
    hotwords=None,
    diarize: bool = False,
    session: str = "",
) -> Transcription:
    global _inflight, _last_activity
    with _lock:
        _inflight += 1
        _last_activity = time.time()
    try:
        loop = request.app.state.loop
        channels: list[Channel] = []
        notes: list[str] = []
        for path in paths:
            channel, channel_notes = await loop.run_in_executor(
                _executor,
                transcribe_request,
                path,
                language,
                mode,
                hotwords,
                diarize,
                session,
            )
            channels.append(channel)
            for note in channel_notes:
                if note not in notes:
                    notes.append(note)
        duration = max((c.duration for c in channels), default=0.0)
        return Transcription(channels=channels, duration=duration, notes=notes)
    finally:
        with _lock:
            _inflight -= 1
            _last_activity = time.time()
        for path in paths:
            try:
                os.unlink(path)
            except OSError:
                pass
        release_buffers()


def hotwords_from(values) -> list[str]:
    words: list[str] = []
    for value in values:
        if not value:
            continue
        for token in str(value).replace("\n", ",").split(","):
            token = token.strip()
            if token and token not in words:
                words.append(token)
    return words[:200]


@app.post("/v1/listen")
@app.post("/listen")
async def deepgram_listen(request: Request):
    if not API_DEEPGRAM:
        return disabled("deepgram")
    params = {k.lower(): v for k, v in request.query_params.items()}
    if int(request.headers.get("content-length") or 0) > MAX_BODY:
        return JSONResponse(
            {"err_code": "too_large", "err_msg": "audio exceeds 512 MB"}, status_code=413
        )
    raw = await request.body()
    if len(raw) > MAX_BODY:
        return JSONResponse(
            {"err_code": "too_large", "err_msg": "audio exceeds 512 MB"}, status_code=413
        )
    content_type = (request.headers.get("content-type") or "").lower()

    language = norm_language(params.get("language") or params.get("language_code"))
    if params.get("detect_language", "").lower() in ("true", "1"):
        language = norm_language("auto")
    mode = MODE_DEFAULT
    if params.get("filler_words", "").lower() in ("true", "1"):
        mode = "verbatim"
    diarize = params.get("diarize", "").lower() in ("true", "1", "yes", "on")
    session = str(params.get("session") or "")

    suffix = ".wav"
    for needle, ext in (
        ("mpeg", ".mp3"), ("mp3", ".mp3"), ("mp4", ".m4a"), ("webm", ".webm"),
        ("ogg", ".ogg"), ("flac", ".flac"), ("wav", ".wav"),
    ):
        if needle in content_type:
            suffix = ext
            break

    if "application/json" in content_type:
        try:
            payload = json.loads(raw or b"{}")
        except Exception:
            payload = {}
        url = (payload or {}).get("url")
        if not url:
            return JSONResponse(
                {"err_code": "bad_request", "err_msg": 'expected audio body or {"url": ...}'},
                status_code=400,
            )
        try:
            raw = safe_fetch(url)
        except Exception as exc:
            log.warning("refused url %s: %s", url, exc)
            return JSONResponse({"err_code": "bad_request", "err_msg": str(exc)}, status_code=400)
        suffix = Path(urllib.parse.urlparse(url).path).suffix or suffix

    log.info(
        "listen lang=%s ctype=%s bytes=%d requested_model=%s",
        language, content_type or "-", len(raw), params.get("model", "-"),
    )

    seed = tempfile.NamedTemporaryFile(prefix=TMP_PREFIX, suffix=suffix, delete=False)
    seed.write(raw)
    seed.close()

    paths = split_channels(seed.name)
    if paths != [seed.name]:
        try:
            os.unlink(seed.name)
        except OSError:
            pass

    try:
        hotwords = hotwords_from(
            [params.get("hotwords"), params.get("keywords"), params.get("keyterm")]
        )
        transcription = await run(
            request, paths, language, mode, hotwords, diarize, session
        )
    except Exception as exc:
        log.exception("listen failed")
        return JSONResponse(
            {"err_code": "transcription_failed", "err_msg": str(exc)}, status_code=500
        )

    headers = {"x-stt-bridge-notes": "; ".join(transcription.notes)} if transcription.notes else {}
    return JSONResponse(deepgram_payload(transcription, raw), headers=headers)


@app.post("/v1/audio/transcriptions")
@app.post("/audio/transcriptions")
async def openai_transcriptions(request: Request):
    if not API_OPENAI:
        return disabled("openai")
    if int(request.headers.get("content-length") or 0) > MAX_BODY:
        return JSONResponse(
            {"error": {"message": "audio exceeds 512 MB"}}, status_code=413
        )
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": {"message": "missing 'file' field"}}, status_code=400)

    language = norm_language(form.get("language"))
    response_format = str(form.get("response_format") or "").strip().lower()
    mode = str(form.get("transcript_mode") or MODE_DEFAULT).strip().lower()
    diarize = str(form.get("diarize") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    session = str(form.get("session") or "")
    if mode not in ("clean", "verbatim"):
        mode = MODE_DEFAULT

    suffix = Path(getattr(upload, "filename", "") or "audio.wav").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(prefix=TMP_PREFIX, suffix=suffix, delete=False)
    tmp.write(await upload.read())
    tmp.close()

    # OpenAI clients send one mixed recording, but a stereo upload would be
    # downmixed by the model (some reject it outright), so use channel 0.
    paths = split_channels(tmp.name)
    extra = [path for path in paths if path != tmp.name][1:]
    for path in extra:
        try:
            os.unlink(path)
        except OSError:
            pass
    if len(paths) > 1:
        log.info("openai input had %d channels; using the first", len(paths))

    try:
        hotwords = hotwords_from([form.get("hotwords"), form.get("prompt")])
        transcription = await run(
            request,
            [paths[0]],
            language,
            mode,
            hotwords,
            diarize,
            session,
        )
    except Exception as exc:
        log.exception("transcription failed")
        return JSONResponse({"error": {"message": str(exc)}}, status_code=500)
    if len(paths) > 1:
        transcription.notes.append(f"stereo input: channel 0 of {len(paths)}")

    return openai_payload(transcription, response_format)


@app.post("/{unknown:path}")
async def fallback_post(unknown: str, request: Request):
    path = "/" + unknown
    if path.rstrip("/").lower().endswith("listen"):
        return await deepgram_listen(request)
    if path.rstrip("/").lower().endswith(("audio/transcriptions", "transcriptions")):
        return await openai_transcriptions(request)
    log.warning("unhandled POST %s", path)
    return JSONResponse({"error": {"message": f"no handler for {path}"}}, status_code=404)


@app.get("/{unknown:path}")
async def fallback_get(unknown: str):
    return JSONResponse({"error": {"message": f"no handler for /{unknown}"}}, status_code=404)


@app.websocket("/{unknown:path}")
async def fallback_ws(websocket: WebSocket, unknown: str):
    await websocket.accept()
    log.warning("websocket attempt on /%s (batch only)", unknown)
    try:
        await websocket.send_json({"error": "this bridge only supports batch POST /v1/listen"})
    finally:
        await websocket.close(code=1000)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning", access_log=False)
