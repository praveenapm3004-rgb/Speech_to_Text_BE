"""
routers/transcriptions.py — CRUD REST endpoints for Transcription records.
"""
from math import ceil
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from audio_storage import remove_audio_file
import crud
from database import get_db
from schemas import (
    TranscriptionCreate,
    TranscriptionListResponse,
    TranscriptionResponse,
    TranscriptionUpdate,
)

router = APIRouter(prefix="/api/transcriptions", tags=["transcriptions"])


@router.get("", response_model=TranscriptionListResponse)
async def list_transcriptions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: Optional[str] = Query(None),
    language: Optional[str] = Query(None),
    sort: str = Query("newest", regex="^(newest|oldest|longest|title)$"),
    db: AsyncSession = Depends(get_db),
):
    items, total = await crud.list_transcriptions(
        db,
        page=page,
        page_size=page_size,
        search=search,
        language=language,
        sort=sort,
    )
    return TranscriptionListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=ceil(total / page_size) if total else 0,
    )


@router.post("", response_model=TranscriptionResponse, status_code=201)
async def create_transcription(
    payload: TranscriptionCreate,
    db: AsyncSession = Depends(get_db),
):
    return await crud.create_transcription(db, payload)


@router.get("/{record_id}", response_model=TranscriptionResponse)
async def get_transcription(record_id: int, db: AsyncSession = Depends(get_db)):
    record = await crud.get_transcription(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return record


@router.patch("/{record_id}", response_model=TranscriptionResponse)
async def update_transcription(
    record_id: int,
    payload: TranscriptionUpdate,
    db: AsyncSession = Depends(get_db),
):
    record = await crud.update_transcription(db, record_id, payload)
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return record


@router.delete("/{record_id}", status_code=204)
async def delete_transcription(record_id: int, db: AsyncSession = Depends(get_db)):
    record = await crud.get_transcription(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    audio_path = record.audio_path
    deleted = await crud.delete_transcription(db, record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Transcription not found")
    if audio_path:
        try:
            remove_audio_file(audio_path)
        except (OSError, ValueError):
            import logging

            logging.getLogger("speech_to_text.audio").exception(
                "Could not remove stored audio for transcription %s.", record_id
            )
