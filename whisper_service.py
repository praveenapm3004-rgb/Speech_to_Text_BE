"""
whisper_service.py — Shared Faster-Whisper model loader and audio decoding helpers.

Keeps a single lazy-loaded WhisperModel instance in memory across both
WebSocket streaming and REST audio-upload routes.
"""
import asyncio
import io
import logging
import av
import numpy as np

from config import settings
from language_catalog import WHISPER_LANGUAGE_CODE_SET

logger = logging.getLogger("speech_to_text.whisper")

_whisper_model = None
_model_lock = asyncio.Lock()

def _load_whisper_sync():
    from faster_whisper import WhisperModel

    logger.info(
        "Loading Faster-Whisper model=%s device=%s compute_type=%s",
        settings.whisper_model,
        settings.whisper_device,
        settings.whisper_compute_type,
    )
    model = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    logger.info("Faster-Whisper model loaded.")
    return model


async def get_whisper_async():
    """Return the shared WhisperModel instance, loading it once on first use."""
    global _whisper_model
    if _whisper_model is None:
        async with _model_lock:
            if _whisper_model is None:
                loop = asyncio.get_running_loop()
                _whisper_model = await loop.run_in_executor(None, _load_whisper_sync)
    return _whisper_model


def decode_audio_bytes_to_pcm16k(audio_bytes: bytes) -> np.ndarray:
    """
    Decode container bytes (WebM/Opus, WAV, MP3, OGG, M4A) into a 1D float32
    mono numpy array at 16,000 Hz using PyAV (bundled with faster-whisper).
    """
    container = av.open(io.BytesIO(audio_bytes))
    try:
        resampler = av.audio.resampler.AudioResampler(
            format="fltp",
            layout="mono",
            rate=16000,
        )
        chunks = []
        for frame in container.decode(audio=0):
            resampled_frames = resampler.resample(frame)
            for rf in resampled_frames:
                arr = rf.to_ndarray()
                if arr.ndim > 1:
                    arr = arr[0]
                chunks.append(arr)
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            if arr.ndim > 1:
                arr = arr[0]
            chunks.append(arr)
    finally:
        container.close()

    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def is_supported_whisper_language(language: str) -> bool:
    """Return whether Faster-Whisper recognizes a multilingual language code."""
    if language not in WHISPER_LANGUAGE_CODE_SET:
        return False
    return not settings.whisper_model.lower().endswith(".en") or language == "en"


