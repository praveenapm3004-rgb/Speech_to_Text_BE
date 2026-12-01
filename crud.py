"""
crud.py — Database CRUD operations (async).

All functions receive an AsyncSession injected by FastAPI's dependency system.
Keeping DB logic here (not in routes) makes the code testable and clean.
"""
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from models import Transcription, TranscriptionTranslation
from schemas import TranscriptionCreate, TranscriptionUpdate


def _upsert_translation(
    record: Transcription,
    target_language: str,
    translated_text: str,
) -> None:
    existing = next(
        (
            translation
            for translation in record.translations
            if translation.target_language == target_language
        ),
        None,
    )
    if existing:
        existing.translated_text = translated_text
        existing.updated_at = datetime.utcnow()
        return

    record.translations.append(
        TranscriptionTranslation(
            target_language=target_language,
            translated_text=translated_text,
        )
    )


# ── Create ────────────────────────────────────────────────────────────────────
async def create_transcription(
    db: AsyncSession, payload: TranscriptionCreate, audio_path: Optional[str] = None
) -> Transcription:
    word_count = payload.word_count if payload.word_count is not None else len(payload.original_text.split())
    record = Transcription(
        title=payload.title,
        original_text=payload.original_text,
        language=payload.language,
        target_language=payload.target_language,
        translated_text=payload.translated_text,
        audio_path=audio_path,
        duration_sec=payload.duration_sec,
        word_count=word_count,
    )
    for translation in payload.translations:
        _upsert_translation(
            record,
            translation.target_language,
            translation.translated_text,
        )
    if payload.translations and not record.target_language:
        latest = payload.translations[-1]
        record.target_language = latest.target_language
        record.translated_text = latest.translated_text

    db.add(record)
    await db.commit()
    return await get_transcription(db, record.id)


# ── Read (single) ─────────────────────────────────────────────────────────────
async def get_transcription(db: AsyncSession, record_id: int) -> Optional[Transcription]:
    result = await db.execute(
        select(Transcription).where(Transcription.id == record_id)
    )
    return result.scalar_one_or_none()


# ── Read (paginated list with search, language filter, and sorting) ───────────
async def list_transcriptions(
    db: AsyncSession,
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
    language: Optional[str] = None,
    sort: str = "newest",
) -> tuple[list[Transcription], int]:
    query = select(Transcription)

    # Filters
    filters = []
    if search:
        term = f"%{search.strip()}%"
        filters.append(
            or_(
                Transcription.title.ilike(term),
                Transcription.original_text.ilike(term),
                Transcription.edited_text.ilike(term),
                Transcription.translated_text.ilike(term),
            )
        )
    if language:
        filters.append(Transcription.language == language)

    if filters:
        query = query.where(*filters)

    # Total count
    count_q = select(func.count()).select_from(query.subquery())
    total = (await db.execute(count_q)).scalar_one()

    # Sort order
    sort_map = {
        "newest": desc(Transcription.created_at),
        "oldest": asc(Transcription.created_at),
        "longest": desc(func.coalesce(Transcription.duration_sec, 0.0)),
        "title": asc(Transcription.title),
    }
    order_clause = sort_map.get(sort, desc(Transcription.created_at))

    # Paginated rows
    rows = (
        await db.execute(
            query.order_by(order_clause)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()

    return list(rows), total


# ── Update ────────────────────────────────────────────────────────────────────
async def update_transcription(
    db: AsyncSession, record_id: int, payload: TranscriptionUpdate
) -> Optional[Transcription]:
    record = await get_transcription(db, record_id)
    if not record:
        return None

    update_data = payload.dict(exclude_unset=True)
    translations = update_data.pop("translations", None)
    for field, value in update_data.items():
        setattr(record, field, value)

    for translation in translations or []:
        _upsert_translation(
            record,
            translation["target_language"],
            translation["translated_text"],
        )

    # Keep word_count synced with active text
    active_text = record.edited_text if record.edited_text is not None else record.original_text
    record.word_count = len((active_text or "").split())
    record.updated_at = datetime.utcnow()

    await db.commit()
    return await get_transcription(db, record_id)


# ── Delete ────────────────────────────────────────────────────────────────────
async def delete_transcription(db: AsyncSession, record_id: int) -> bool:
    record = await get_transcription(db, record_id)
    if not record:
        return False
    await db.delete(record)
    await db.commit()
    return True


# ── Dashboard statistics ──────────────────────────────────────────────────────
async def get_dashboard_stats(db: AsyncSession) -> dict:
    # Aggregate totals
    totals = await db.execute(
        select(
            func.count(Transcription.id).label("total"),
            func.coalesce(func.sum(Transcription.word_count), 0).label("total_words"),
            func.coalesce(func.sum(Transcription.duration_sec), 0.0).label("total_duration"),
        )
    )
    row = totals.one()
    total_count = int(row.total or 0)
    total_duration = float(row.total_duration or 0.0)
    avg_duration = round(total_duration / total_count, 2) if total_count > 0 else 0.0

    # Language breakdown
    lang_q = await db.execute(
        select(Transcription.language, func.count(Transcription.id))
        .group_by(Transcription.language)
    )
    language_breakdown = {lang or "unknown": int(cnt) for lang, cnt in lang_q.all()}

    # Last 7 days activity (zero-filled for continuous chart series)
    today = datetime.utcnow().date()
    start_day = today - timedelta(days=6)
    activity_q = await db.execute(
        select(
            func.date(Transcription.created_at).label("day"),
            func.count(Transcription.id).label("count"),
        )
        .where(Transcription.created_at >= datetime.combine(start_day, datetime.min.time()))
        .group_by(func.date(Transcription.created_at))
        .order_by("day")
    )
    counts_by_day = {str(day): int(cnt) for day, cnt in activity_q.all()}

    recent_activity = []
    for offset in range(7):
        d = start_day + timedelta(days=offset)
        key = str(d)
        recent_activity.append({"day": key, "count": counts_by_day.get(key, 0)})

    return {
        "total_recordings": total_count,
        "total_transcriptions": total_count,
        "total_words": int(row.total_words or 0),
        "total_duration_sec": total_duration,
        "avg_duration_sec": avg_duration,
        "language_breakdown": language_breakdown,
        "recent_activity": recent_activity,
    }
