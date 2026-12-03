"""Language catalogs for Faster-Whisper and local NLLB-200.

The catalog is served from static constants. This endpoint must never
download tokenizer files or initialize an AI model, so it stays cheap and
safe on memory-constrained hosts.
"""
from fastapi import APIRouter
from config import settings
from language_catalog import WHISPER_LANGUAGE_CODES
from translation_service import (
    MODEL_ID,
    get_supported_target_languages,
)

router = APIRouter(prefix="/api", tags=["languages"])


@router.get("/languages")
async def get_language_catalog():
    supported_codes = (
        ("en",)
        if settings.whisper_model.lower().endswith(".en")
        else WHISPER_LANGUAGE_CODES
    )
    source_languages = [
        {"code": code, "name": code}
        for code in supported_codes
    ]

    # Static catalog — no tokenizer download or model initialization happens here.
    target_languages = get_supported_target_languages()

    return {
        "source_languages": source_languages,
        "target_languages": target_languages,
        "translation_model": MODEL_ID,
        "translation_available": bool(target_languages),
        "translation_error": None,
        "audio_persistence_enabled": settings.save_audio_files,
    }
