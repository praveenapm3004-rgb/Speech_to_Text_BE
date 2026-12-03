"""Text translation endpoint backed by local NLLB-200 inference."""
import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, validator

from translation_service import (
    TranslationError,
    UnsupportedLanguageError,
    translate_text,
)

logger = logging.getLogger("speech_to_text.translation")

router = APIRouter(prefix="/api/translate", tags=["translation"])


class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)
    source_language: Optional[str] = "auto"
    detected_language: Optional[str] = "auto"
    target_language: str

    @validator("text")
    def text_must_not_be_blank(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text cannot be blank.")
        return cleaned


class TranslationResponse(BaseModel):
    success: bool
    original_text: str
    translated_text: str
    source_language: str
    detected_source_languages: str
    target_language: str


@router.post("", response_model=TranslationResponse)
async def translate_transcription(payload: TranslationRequest):
    source = (payload.source_language or "auto").strip().lower() or "auto"
    detected = (payload.detected_language or "auto").strip().lower() or "auto"
    try:
        translated, detected_sources = await asyncio.to_thread(
            translate_text,
            payload.text,
            source,
            payload.target_language,
            detected,
        )
    except UnsupportedLanguageError as exc:
        logger.warning("Rejected unsupported translation request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TranslationError as exc:
        status_code = (
            503
            if "load nllb" in str(exc).lower()
            or "could not load" in str(exc).lower()
            or "out of memory" in str(exc).lower()
            else 502
        )
        logger.error(
            "Translation request failed (status=%d, target=%s): %s",
            status_code,
            payload.target_language,
            exc,
        )
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    return TranslationResponse(
        success=True,
        original_text=payload.text,
        translated_text=translated,
        source_language=source,
        detected_source_languages=detected_sources,
        target_language=payload.target_language,
    )
