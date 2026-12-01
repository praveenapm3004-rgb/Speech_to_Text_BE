"""
routers/audio.py — File-upload transcription endpoint (non-WebSocket path).

Allows uploading an audio file (webm, wav, mp3, ogg, m4a, flac) and returns
a saved transcription using the shared Faster-Whisper model.
"""
import asyncio
import json
import os
import tempfile
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

import crud
from audio_storage import store_audio_file
from config import settings
from database import get_db
from schemas import TranscriptionCreate, TranscriptionResponse
from whisper_service import get_whisper_async, is_supported_whisper_language

router = APIRouter(prefix="/api/audio", tags=["audio"])
MAX_UPLOAD_BYTES = settings.audio_max_bytes

ALLOWED_MIME_TYPES = {
    "audio/webm",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/ogg",
    "audio/mp4",
    "audio/x-m4a",
    "audio/m4a",
    "audio/flac",
    "video/webm",  # Some browsers label MediaRecorder webm as video/webm
}


@router.post("/transcribe", response_model=TranscriptionResponse, status_code=201)
async def transcribe_audio_file(
    file: UploadFile = File(...),
    title: str = Form("Untitled Recording"),
    language: Optional[str] = Form("auto"),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload an audio file and receive a saved transcription.
    Supported formats: webm, wav, mp3, ogg, m4a, flac.
    """
    base_mime = (file.content_type or "").split(";")[0].strip().lower()
    if base_mime and base_mime not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type '{base_mime}'.",
        )

    audio_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the configured size limit.")

    normalized_language = (language or "auto").strip().lower()
    language_supported = (
        normalized_language == "auto"
        or is_supported_whisper_language(normalized_language)
    )
    if not language_supported:
        raise HTTPException(status_code=422, detail="Unsupported Faster-Whisper source language.")

    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
    stored_audio_path = (
        store_audio_file(audio_bytes, file.filename or suffix)
        if settings.save_audio_files
        else None
    )
    tmp_path = None
    record_saved = False
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        model = await get_whisper_async()
        loop = asyncio.get_running_loop()

        def _run():
            lang_arg = None if normalized_language == "auto" else normalized_language
            segments, info = model.transcribe(
                tmp_path,
                task="transcribe",
                language=lang_arg,
                beam_size=5,
                vad_filter=True,
            )
            full_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
            duration = getattr(info, "duration", None)
            detected = getattr(info, "language", None)
            return full_text, duration, detected

        full_text, duration, detected = await loop.run_in_executor(None, _run)
        if not full_text:
            raise HTTPException(status_code=422, detail="No speech detected in audio file.")

        resolved_lang = (
            (detected or "auto")
            if normalized_language == "auto"
            else normalized_language
        )

        payload = TranscriptionCreate(
            title=title or "Untitled Recording",
            original_text=full_text,
            language=resolved_lang,
            duration_sec=round(float(duration), 2) if duration is not None else None,
        )
        record = await crud.create_transcription(db, payload, audio_path=stored_audio_path)
        record_saved = True
        return record
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        if stored_audio_path and not record_saved:
            from audio_storage import remove_audio_file

            remove_audio_file(stored_audio_path)


@router.post("/save", response_model=TranscriptionResponse, status_code=201)
async def save_recording_with_audio(
    file: UploadFile = File(...),
    title: str = Form("Untitled Recording"),
    original_text: str = Form(...),
    language: Optional[str] = Form(None),
    target_language: Optional[str] = Form(None),
    translated_text: Optional[str] = Form(None),
    translations_json: Optional[str] = Form(None),
    duration_sec: Optional[float] = Form(None),
    db: AsyncSession = Depends(get_db),
):
    """Save a completed recording and transcript, optionally persisting its audio."""
    if not settings.save_audio_files:
        raise HTTPException(status_code=409, detail="Audio file persistence is disabled.")

    base_mime = (file.content_type or "").split(";")[0].strip().lower()
    if base_mime and base_mime not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported audio type '{base_mime}'.")
    audio_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the configured size limit.")

    audio_path = store_audio_file(audio_bytes, file.filename or "recording.webm")
    try:
        try:
            translations = json.loads(translations_json) if translations_json else []
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=422,
                detail="Translations must be a valid JSON array.",
            ) from exc
        payload = TranscriptionCreate(
            title=title,
            original_text=original_text,
            language=language,
            target_language=target_language,
            translated_text=translated_text,
            duration_sec=duration_sec,
            translations=translations,
        )
        return await crud.create_transcription(db, payload, audio_path=audio_path)
    except Exception:
        from audio_storage import remove_audio_file

        remove_audio_file(audio_path)
        raise
