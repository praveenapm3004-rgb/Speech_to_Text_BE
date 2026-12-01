"""
main.py — FastAPI application entry point.

Startup sequence:
  1. Load settings from .env
  2. Connect to MySQL (root level) and CREATE DATABASE IF NOT EXISTS
  3. Create ORM tables (safe — IF NOT EXISTS semantics)
  4. Mount routers and WebSocket handler
  5. Begin serving

Run with:
    cd backend
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""
import logging

from fastapi import Depends, FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import create_database_if_not_exists, create_tables, engine, get_db
from routers import audio, languages, stats, transcriptions, translation
from websocket_manager import handle_transcription_websocket

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("speech_to_text")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Speech to Text API",
    description="Multilingual real-time speech transcription powered by Faster-Whisper.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def on_startup():
    logger.info("Starting Speech to Text API...")
    logger.info(f"   DB: {settings.db_host}:{settings.db_port}/{settings.db_name}")
    logger.info(f"   Whisper model: {settings.whisper_model} ({settings.whisper_device})")

    try:
        await create_database_if_not_exists()
        logger.info("Database '%s' ready.", settings.db_name)
    except Exception as e:
        logger.error("Database initialization failed: %s", e)
        raise

    await create_tables()
    logger.info("Tables created or verified.")
    logger.info("Server ready.")


@app.on_event("shutdown")
async def on_shutdown():
    logger.info("Shutting down.")
    await engine.dispose()

# ── REST Routers ──────────────────────────────────────────────────────────────
app.include_router(transcriptions.router)
app.include_router(stats.router)
app.include_router(audio.router)
app.include_router(languages.router)
app.include_router(translation.router)


# ── WebSocket ─────────────────────────────────────────────────────────────────
@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket):
    await handle_transcription_websocket(websocket)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["health"])
async def health(db: AsyncSession = Depends(get_db)):
    try:
        await db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.exception("Database health check failed.")
        raise HTTPException(status_code=503, detail="MySQL is unavailable.") from exc
    return {"status": "ok", "database": "connected", "version": "1.0.0"}


# ── Dev entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
    )
