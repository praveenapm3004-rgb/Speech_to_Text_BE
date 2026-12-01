"""
schemas.py — Pydantic v1 request/response schemas.

Kept separate from ORM models to maintain clean frontend/backend contract.
orm_mode = True enables .from_orm() conversion from SQLAlchemy objects.
"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, validator


class TranscriptionTranslationInput(BaseModel):
    target_language: str
    translated_text: str

    @validator("target_language")
    def target_language_non_blank(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Target language cannot be empty.")
        return cleaned

    @validator("translated_text")
    def translated_text_non_blank(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Translated text cannot be empty.")
        return cleaned


class TranscriptionTranslationResponse(TranscriptionTranslationInput):
    id: int
    transcription_id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        orm_mode = True


# ── Shared base ───────────────────────────────────────────────────────────────
class TranscriptionBase(BaseModel):
    title: str = "Untitled Recording"
    original_text: str
    language: Optional[str] = None
    target_language: Optional[str] = None
    translated_text: Optional[str] = None
    duration_sec: Optional[float] = None
    word_count: Optional[int] = None

    @validator("title", pre=True, always=True)
    def normalize_title(cls, v):
        if not v or not str(v).strip():
            return "Untitled Recording"
        return str(v).strip()[:255]


# ── Create ────────────────────────────────────────────────────────────────────
class TranscriptionCreate(TranscriptionBase):
    """Payload sent by the frontend when saving a completed transcription."""
    translations: list[TranscriptionTranslationInput] = Field(default_factory=list)

    @validator("original_text")
    def text_must_not_be_empty(cls, v):
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Transcription text cannot be empty.")
        return cleaned

    @validator("duration_sec")
    def duration_non_negative(cls, v):
        if v is not None and v < 0:
            raise ValueError("Duration cannot be negative.")
        return v


# ── Update (partial) ──────────────────────────────────────────────────────────
class TranscriptionUpdate(BaseModel):
    """PATCH payload — all fields optional."""
    title: Optional[str] = None
    edited_text: Optional[str] = None
    language: Optional[str] = None
    target_language: Optional[str] = None
    translated_text: Optional[str] = None
    translations: Optional[list[TranscriptionTranslationInput]] = None

    @validator("title")
    def title_non_blank(cls, v):
        if v is not None:
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("Title cannot be empty.")
            return cleaned[:255]
        return v


# ── Full response ─────────────────────────────────────────────────────────────
class TranscriptionResponse(TranscriptionBase):
    """Shape returned from GET / POST / PATCH endpoints."""
    id: int
    edited_text: Optional[str] = None
    audio_path: Optional[str] = None
    translations: list[TranscriptionTranslationResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime

    class Config:
        orm_mode = True  # Pydantic v1 — enables .from_orm()


# ── List wrapper ──────────────────────────────────────────────────────────────
class TranscriptionListResponse(BaseModel):
    items: list[TranscriptionResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


# ── Dashboard stats ───────────────────────────────────────────────────────────
class DashboardStats(BaseModel):
    total_recordings: int
    total_transcriptions: int
    total_words: int
    total_duration_sec: float
    avg_duration_sec: float
    language_breakdown: dict  # {"en": 10, "ur": 5, "mixed": 2}
    recent_activity: list[dict]  # last 7 days [{"day": "2026-11-30", "count": 2}, ...]


# ── WebSocket message types ───────────────────────────────────────────────────
class WSSegment(BaseModel):
    """Shape of each streamed transcription segment."""
    type: str           # "segment" | "final" | "error" | "status"
    text: str
    language: Optional[str] = None
    full_text: Optional[str] = None
    start: Optional[float] = None
    end: Optional[float] = None
    is_final: bool = False
