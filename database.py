"""
database.py — Async SQLAlchemy engine, session factory, and Base model.

Key design decisions:
- Uses aiomysql driver for async MySQL access.
- create_database_if_not_exists() runs at startup to safely ensure the
  target DB exists (CREATE DATABASE IF NOT EXISTS — never destructive).
- Base is shared across all ORM models via import.
"""
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy import inspect
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy import text

from config import settings


# ── Async engine ─────────────────────────────────────────────────────────────
engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,        # Detect stale connections
    pool_recycle=3600,         # Recycle connections every hour
    pool_size=10,
    max_overflow=20,
)

# ── Session factory ───────────────────────────────────────────────────────────
AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── Declarative base ─────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── Dependency injection helper (used in route handlers) ─────────────────────
async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ── Safe DB bootstrap ─────────────────────────────────────────────────────────
async def create_database_if_not_exists() -> None:
    """
    Connect to MySQL at the root level (no database selected) and issue
    CREATE DATABASE IF NOT EXISTS.  This is intentionally non-destructive —
    it will never drop or alter an existing database.
    """
    root_engine = create_async_engine(
        settings.database_url_no_db,
        echo=False,
        isolation_level="AUTOCOMMIT",
    )
    try:
        async with root_engine.connect() as conn:
            await conn.execute(
                text(f"CREATE DATABASE IF NOT EXISTS `{settings.db_name}` "
                     f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            )
    finally:
        await root_engine.dispose()


async def create_tables() -> None:
    """Create tables and safely add new nullable columns to existing tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        columns = await conn.run_sync(
            lambda sync_conn: {
                column["name"]
                for column in inspect(sync_conn).get_columns("transcriptions")
            }
        )
        additive_columns = {
            "target_language": "VARCHAR(50) NULL",
            "translated_text": "TEXT NULL",
            "audio_path": "VARCHAR(1024) NULL",
        }
        for column_name, definition in additive_columns.items():
            if column_name not in columns:
                await conn.execute(
                    text(
                        f"ALTER TABLE transcriptions ADD COLUMN "
                        f"{column_name} {definition}"
                    )
                )
