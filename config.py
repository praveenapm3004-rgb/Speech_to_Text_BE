# """
# config.py — Application settings loaded from .env
# Uses pydantic v1 BaseSettings for type-validated config.
# """
# import os
# from functools import lru_cache
# from urllib.parse import quote_plus

# from pydantic import BaseSettings, validator


# class Settings(BaseSettings):
#     # Database
#     db_host: str = "localhost"
#     db_port: int = 3306
#     db_user: str = "root"
#     db_password: str
#     db_name: str = "speech_to_text_db"

#     # Application
#     app_host: str = "0.0.0.0"
#     app_port: int = 8000
#     debug: bool = True

#     # Faster-Whisper
#     whisper_model: str = "small"
#     whisper_device: str = "cpu"
#     whisper_compute_type: str = "int8"

#     # Local NLLB-200 translation
#     nllb_device: str = "auto"
#     nllb_cpu_threads: int = 4
#     nllb_cache_dir: str = os.path.join(
#         os.path.dirname(os.path.abspath(__file__)),
#         "model_cache",
#     )

#     # Optional local audio persistence
#     save_audio_files: bool = True
#     audio_storage_dir: str = "audio_uploads"
#     audio_max_bytes: int = 100 * 1024 * 1024

#     # CORS
#     frontend_url: str = "http://localhost:5173"

#     @validator("db_name")
#     def database_name_is_safe(cls, value):
#         if not value or not value.replace("_", "").isalnum():
#             raise ValueError("DB_NAME may contain only letters, numbers, and underscores.")
#         return value

#     @validator("nllb_device")
#     def supported_nllb_device(cls, value):
#         device = value.strip().lower()
#         if device not in {"auto", "cpu", "cuda"}:
#             raise ValueError("NLLB_DEVICE must be 'auto', 'cpu', or 'cuda'.")
#         return device

#     @validator("nllb_cpu_threads")
#     def positive_nllb_cpu_threads(cls, value):
#         if value < 1:
#             raise ValueError("NLLB_CPU_THREADS must be at least 1.")
#         return value

#     @property
#     def database_url(self) -> str:
#         """Async MySQL URL for SQLAlchemy."""
#         return (
#             f"mysql+aiomysql://{quote_plus(self.db_user)}:{quote_plus(self.db_password)}"
#             f"@{self.db_host}:{self.db_port}/{self.db_name}"
#         )

#     @property
#     def database_url_no_db(self) -> str:
#         """Root-level URL (no DB name) used to CREATE DATABASE IF NOT EXISTS."""
#         return (
#             f"mysql+aiomysql://{quote_plus(self.db_user)}:{quote_plus(self.db_password)}"
#             f"@{self.db_host}:{self.db_port}"
#         )

#     class Config:
#         env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
#         env_file_encoding = "utf-8"


# @lru_cache()
# def get_settings() -> Settings:
#     return Settings()


# settings = get_settings()

"""
config.py — Application settings loaded from .env.

Uses Pydantic v1 BaseSettings for type-validated configuration.
Supports local development and Render deployment.
"""

import os
from functools import lru_cache
from urllib.parse import quote_plus
from typing import Optional

from pydantic import BaseSettings, validator


class Settings(BaseSettings):

    # ── Database ────────────────────────────────────────────────────────────

    db_host: str = "localhost"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str
    db_name: str = "speech_to_text_db"

    # Optional CA certificate path for TiDB Cloud.
    db_ssl_ca: Optional[str] = None

    # ── Application ─────────────────────────────────────────────────────────

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = True

    # ── Faster-Whisper ───────────────────────────────────────────────────────

    whisper_model: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # ── Local NLLB-200 translation ──────────────────────────────────────────

    nllb_device: str = "auto"
    nllb_cpu_threads: int = 4

    nllb_cache_dir: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "model_cache",
    )

    # ── Audio persistence ───────────────────────────────────────────────────

    save_audio_files: bool = True
    audio_storage_dir: str = "audio_uploads"
    audio_max_bytes: int = 100 * 1024 * 1024

    # ── CORS ─────────────────────────────────────────────────────────────────

    frontend_url: str = "http://localhost:5173"

    # ── Validators ──────────────────────────────────────────────────────────

    @validator("db_name")
    def database_name_is_safe(cls, value):
        if not value or not value.replace("_", "").isalnum():
            raise ValueError(
                "DB_NAME may contain only letters, numbers, and underscores."
            )
        return value

    @validator("nllb_device")
    def supported_nllb_device(cls, value):
        device = value.strip().lower()

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(
                "NLLB_DEVICE must be 'auto', 'cpu', or 'cuda'."
            )

        return device

    @validator("nllb_cpu_threads")
    def positive_nllb_cpu_threads(cls, value):
        if value < 1:
            raise ValueError(
                "NLLB_CPU_THREADS must be at least 1."
            )

        return value

    # ── Database URLs ───────────────────────────────────────────────────────

    @property
    def database_url(self) -> str:
        """Async MySQL URL with database name."""

        return (
            f"mysql+aiomysql://"
            f"{quote_plus(self.db_user)}:"
            f"{quote_plus(self.db_password)}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def database_url_no_db(self) -> str:
        """Async MySQL URL without database name."""

        return (
            f"mysql+aiomysql://"
            f"{quote_plus(self.db_user)}:"
            f"{quote_plus(self.db_password)}"
            f"@{self.db_host}:{self.db_port}"
        )

    # ── Environment configuration ───────────────────────────────────────────

    class Config:
        env_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            ".env",
        )

        env_file_encoding = "utf-8"

        case_sensitive = False


# ── Cached application settings ─────────────────────────────────────────────

@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
