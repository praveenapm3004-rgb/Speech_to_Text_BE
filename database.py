
"""
database.py — Async SQLAlchemy engine, session factory, and Base model.

- Uses aiomysql for async MySQL access.
- Enables SSL automatically for TiDB Cloud.
- Keeps local MySQL connections working without requiring SSL.
- Safely creates the database if it does not exist.
"""

import ssl

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from config import settings


# ── Detect database host ────────────────────────────────────────────────────

db_host = make_url(settings.database_url).host or ""

# TiDB Cloud requires secure TLS connections.
is_tidb_cloud = db_host.endswith("tidbcloud.com")

# Use certificate verification.
ssl_context = ssl.create_default_context() if is_tidb_cloud else None

# Apply SSL only for TiDB Cloud.
connect_args = {"ssl": ssl_context} if ssl_context else {}


# ── Async engine ─────────────────────────────────────────────────────────────

engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
    pool_recycle=3600,
    pool_size=10,
    max_overflow=20,
    connect_args=connect_args,
)


# ── Session factory ──────────────────────────────────────────────────────────

AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── Declarative base ─────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ── Dependency injection helper ─────────────────────────────────────────────

async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ── Safe DB bootstrap ────────────────────────────────────────────────────────

async def create_database_if_not_exists() -> None:
    """
    Connect without selecting a database and safely create it if necessary.
    Never drops or alters an existing database.
    """

    root_engine = create_async_engine(
        settings.database_url_no_db,
        echo=False,
        isolation_level="AUTOCOMMIT",
        connect_args=connect_args,
    )

    try:
        async with root_engine.connect() as conn:
            await conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{settings.db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
    finally:
        await root_engine.dispose()


# ── Create tables ────────────────────────────────────────────────────────────

async def create_tables() -> None:
    """Create tables and safely add missing nullable columns."""

    async with engine.begin() as conn:

        await conn.run_sync(Base.metadata.create_all)

        columns = await conn.run_sync(
            lambda sync_conn: {
                column["name"]
                for column in inspect(sync_conn).get_columns(
                    "transcriptions"
                )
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
