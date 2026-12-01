"""
models.py — SQLAlchemy ORM models.

Transcription is the central entity of this application.
Using SQLAlchemy 2.0 mapped_column / Mapped syntax for type safety.
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class Transcription(Base):
    """
    Stores every completed transcription session.

    Columns
    -------
    id            Auto-increment primary key.
    title         User-editable label (defaults to "Untitled Recording").
    original_text Full raw transcription text from Whisper.
    edited_text   User-edited version; NULL until the user makes edits.
    language      ISO 639-1 code detected by Whisper (e.g. "hi", "en").
    target_language Target language selected for translation.
    translated_text Text returned by the local translation model.
    audio_path    Optional relative path for a persisted recording.
    duration_sec  Audio duration in seconds.
    word_count    Computed on save (len(text.split())).
    created_at    Timestamp of when the transcription was saved.
    updated_at    Auto-updated on every row modification.
    """
    __tablename__ = "transcriptions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="Untitled Recording")
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    edited_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    language: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    target_language: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    translated_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    audio_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    duration_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    word_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        server_default=func.now(),
    )
    translations: Mapped[list["TranscriptionTranslation"]] = relationship(
        back_populates="transcription",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return f"<Transcription id={self.id} title='{self.title}' lang='{self.language}'>"


class TranscriptionTranslation(Base):
    """Stores one target-language translation for a saved transcription."""

    __tablename__ = "transcription_translations"
    __table_args__ = (
        UniqueConstraint(
            "transcription_id",
            "target_language",
            name="uq_transcription_target_language",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcription_id: Mapped[int] = mapped_column(
        ForeignKey("transcriptions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_language: Mapped[str] = mapped_column(String(50), nullable=False)
    translated_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        server_default=func.now(),
    )
    transcription: Mapped["Transcription"] = relationship(
        back_populates="translations"
    )
