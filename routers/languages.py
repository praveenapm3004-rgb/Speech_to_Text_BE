"""Language catalogs for Faster-Whisper and local NLLB-200."""
import asyncio
import logging

from fastapi import APIRouter

from config import settings
from translation_service import (
    TranslationError,
    get_supported_target_languages,
    MODEL_ID,
)

logger = logging.getLogger("speech_to_text.languages")
router = APIRouter(prefix="/api", tags=["languages"])


@router.get("/languages")
async def get_language_catalog():
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    supported_codes = (
        ("en",)
        if settings.whisper_model.lower().endswith(".en")
        else _LANGUAGE_CODES
    )
    source_languages = [
        {"code": code, "name": code}
        for code in supported_codes
    ]

    translation_languages = []
    translation_error = None
    try:
        translation_languages = await asyncio.to_thread(get_supported_target_languages)
    except TranslationError as exc:
        logger.warning("NLLB language catalog unavailable: %s", exc)
        translation_error = str(exc)

    return {
        "source_languages": source_languages,
        "target_languages": translation_languages,
        "translation_model": MODEL_ID,
        "translation_available": bool(translation_languages),
        "translation_error": translation_error,
        "audio_persistence_enabled": settings.save_audio_files,
    }
