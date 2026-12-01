"""
websocket_manager.py — WebSocket-based near-real-time audio streaming & transcription.

Flow:
  1. Browser opens ws://<host>/ws/transcribe
  2. Client sends JSON {"type": "config", "language": "auto" | <Whisper code>}
  3. Client streams ordered MediaRecorder WebM/Opus chunks (~every second)
  4. Server appends chunks to session WebM buffer, decodes to 16kHz PCM via PyAV,
     and transcribes new audio in overlapping windows.
  5. Server progressively emits {"type": "segment", "text": ..., "language": ..., "is_final": false}.
  6. On {"type": "stop"}, server transcribes only the unprocessed tail and
     finalizes the accumulated transcript.
"""
import asyncio
import json
import logging
import time
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect

from whisper_service import (
    decode_audio_bytes_to_pcm16k,
    get_whisper_async,
)

logger = logging.getLogger("speech_to_text.ws")

SAMPLE_RATE = 16000
MIN_NEW_SAMPLES = SAMPLE_RATE * 3        # Process in context-rich, roughly 3-second windows
OVERLAP_SAMPLES = int(SAMPLE_RATE * 0.6)  # Revisit audio near chunk boundaries


def _remove_duplicate_prefix(prev_text: str, new_text: str, max_overlap_words: int = 8) -> str:
    """
    Strip overlapping words at the boundary between consecutive Whisper chunks.
    Matches the longest suffix of words in prev_text against a prefix of new_text.
    """
    if not prev_text or not new_text:
        return new_text.strip()

    prev_words = prev_text.strip().split()
    new_words = new_text.strip().split()
    if not prev_words or not new_words:
        return new_text.strip()

    max_k = min(max_overlap_words, len(prev_words), len(new_words))
    for k in range(max_k, 0, -1):
        tail = [w.lower().strip(".,!?।") for w in prev_words[-k:]]
        head = [w.lower().strip(".,!?।") for w in new_words[:k]]
        if tail == head:
            remaining = " ".join(new_words[k:]).strip()
            return remaining

    return new_text.strip()


async def handle_transcription_websocket(websocket: WebSocket):
    """Main WebSocket handler — mounted in main.py at /ws/transcribe."""
    await websocket.accept()

    full_webm_buffer = bytearray()
    processed_samples = 0
    accumulated_text = ""
    language_mode = "auto"
    detected_languages: set[str] = set()
    session_start = time.time()
    is_paused = False

    try:
        await websocket.send_json({
            "type": "status",
            "status": "loading_model",
            "text": "Connected. Preparing Faster-Whisper model…",
            "is_final": False,
        })

        model = await get_whisper_async()

        await websocket.send_json({
            "type": "status",
            "status": "ready",
            "text": "Model ready. Listening…",
            "is_final": False,
        })

        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            # ── Control messages (JSON) ───────────────────────────────────
            if "text" in message and message["text"] is not None:
                try:
                    control = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({
                        "type": "error",
                        "text": "Invalid WebSocket control message.",
                        "is_final": True,
                    })
                    continue

                msg_type = control.get("type")

                if msg_type == "config":
                    from whisper_service import is_supported_whisper_language

                    req_lang = str(control.get("language", "auto")).lower()
                    if req_lang == "auto" or is_supported_whisper_language(req_lang):
                        language_mode = req_lang
                    else:
                        await websocket.send_json({
                            "type": "error",
                            "text": f"Unsupported source language '{req_lang}'.",
                            "is_final": False,
                        })

                elif msg_type == "pause":
                    is_paused = True
                    await websocket.send_json({
                        "type": "status",
                        "status": "paused",
                        "text": "Recording paused.",
                        "is_final": False,
                    })

                elif msg_type == "resume":
                    is_paused = False
                    await websocket.send_json({
                        "type": "status",
                        "status": "listening",
                        "text": "Resumed listening…",
                        "is_final": False,
                    })

                elif msg_type == "stop":
                    await websocket.send_json({
                        "type": "status",
                        "status": "finalizing",
                        "text": "Finishing the last audio window…",
                        "is_final": False,
                    })
                    final_segment, total_duration = await _process_remaining_audio(
                        bytes(full_webm_buffer),
                        model,
                        language_mode,
                        processed_samples,
                        accumulated_text,
                    )
                    if final_segment and final_segment["text"]:
                        accumulated_text = (
                            f"{accumulated_text} {final_segment['text']}".strip()
                        )
                        if final_segment.get("language"):
                            detected_languages.add(final_segment["language"])

                    final_lang = _resolve_session_language(language_mode, detected_languages)
                    await websocket.send_json({
                        "type": "final",
                        "text": final_segment["text"] if final_segment else "",
                        "full_text": accumulated_text,
                        "language": final_lang,
                        "detected_languages": sorted(detected_languages),
                        "duration_sec": round(total_duration or (time.time() - session_start), 2),
                        "is_final": True,
                    })
                    break

            # ── Binary audio chunks ───────────────────────────────────────
            elif "bytes" in message and message["bytes"]:
                full_webm_buffer.extend(message["bytes"])

                result, new_processed_idx = await _process_incremental(
                    bytes(full_webm_buffer),
                    processed_samples,
                    model,
                    language_mode,
                    accumulated_text,
                )
                if new_processed_idx > processed_samples:
                    processed_samples = new_processed_idx

                if result and result["text"]:
                    accumulated_text = (accumulated_text + " " + result["text"]).strip()
                    if result.get("language"):
                        detected_languages.add(result["language"])
                    await websocket.send_json({
                        **result,
                        "full_text": accumulated_text,
                        "language": _resolve_session_language(
                            language_mode, detected_languages
                        ),
                        "is_final": False,
                    })

    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected.")
    except Exception as e:
        logger.exception("WebSocket transcription error: %s", e)
        try:
            await websocket.send_json({
                "type": "error",
                "text": f"Transcription error: {str(e)}",
                "is_final": True,
            })
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


def _resolve_session_language(
    language_mode: str, detected: set[str]
) -> str:
    if language_mode != "auto":
        return language_mode
    if len(detected) > 1:
        return "mixed"
    return next(iter(detected), "auto")


async def _process_incremental(
    webm_bytes: bytes,
    processed_samples: int,
    model,
    language_mode: str,
    prev_text: str,
) -> tuple[Optional[dict], int]:
    """Decode WebM stream and transcribe only if enough new audio has arrived."""
    loop = asyncio.get_running_loop()

    try:
        pcm = await loop.run_in_executor(None, decode_audio_bytes_to_pcm16k, webm_bytes)
    except Exception as e:
        logger.warning("Audio decode skipped (incomplete frame): %s", e)
        return None, processed_samples

    total_samples = len(pcm)
    if total_samples - processed_samples < MIN_NEW_SAMPLES:
        return None, processed_samples

    start_idx = max(0, processed_samples - OVERLAP_SAMPLES)
    audio_slice = pcm[start_idx:]

    result = await _transcribe_pcm(audio_slice, model, language_mode, prev_text)
    return result, total_samples


async def _process_remaining_audio(
    webm_bytes: bytes,
    model,
    language_mode: str,
    processed_samples: int,
    prev_text: str,
) -> tuple[Optional[dict], float]:
    """Transcribe only audio not covered by the live windows."""
    if not webm_bytes:
        return None, 0.0

    loop = asyncio.get_running_loop()
    try:
        pcm = await loop.run_in_executor(None, decode_audio_bytes_to_pcm16k, webm_bytes)
    except Exception as e:
        logger.exception("Final audio decode failed.")
        raise RuntimeError("Unable to decode the final audio chunk.") from e

    total_samples = len(pcm)
    duration_sec = total_samples / float(SAMPLE_RATE)
    if total_samples <= processed_samples:
        return None, duration_sec

    start_idx = max(0, processed_samples - OVERLAP_SAMPLES)
    remaining_audio = pcm[start_idx:]
    if len(remaining_audio) < int(SAMPLE_RATE * 0.3):
        return None, duration_sec

    result = await _transcribe_pcm(
        remaining_audio,
        model,
        language_mode,
        prev_text=prev_text,
        beam_size=5,
    )
    return result, duration_sec


async def _transcribe_pcm(
    audio_pcm,
    model,
    language_mode: str,
    prev_text: str,
    beam_size: int = 3,
) -> Optional[dict]:
    """Run Faster-Whisper on a 16kHz float32 numpy array."""
    if len(audio_pcm) < int(SAMPLE_RATE * 0.3):
        return None

    loop = asyncio.get_running_loop()

    def _run_whisper():
        lang_arg = None if language_mode == "auto" else language_mode
        segs, info = model.transcribe(
            audio_pcm,
            task="transcribe",
            language=lang_arg,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )
        text_parts = [seg.text.strip() for seg in segs]
        full_text = " ".join(t for t in text_parts if t)
        return full_text, getattr(info, "language", None)

    full_text, detected_lang = await loop.run_in_executor(None, _run_whisper)
    if not full_text:
        return None

    clean_text = _remove_duplicate_prefix(prev_text, full_text)
    if not clean_text:
        return None

    return {
        "type": "segment",
        "text": clean_text,
        "language": detected_lang or (language_mode if language_mode != "auto" else "auto"),
        "is_final": False,
    }
