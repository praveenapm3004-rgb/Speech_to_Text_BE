"""Safe optional storage for uploaded and recorded audio files."""
from pathlib import Path
from uuid import uuid4

from config import settings

ALLOWED_AUDIO_EXTENSIONS = {".webm", ".wav", ".mp3", ".ogg", ".m4a", ".mp4", ".flac"}


def _storage_root() -> Path:
    configured = Path(settings.audio_storage_dir)
    if not configured.is_absolute():
        configured = Path(__file__).resolve().parent / configured
    return configured.resolve()


def store_audio_file(audio_bytes: bytes, filename: str) -> str:
    """Persist bytes under a random name and return a root-relative storage key."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        suffix = ".webm"

    root = _storage_root()
    root.mkdir(parents=True, exist_ok=True)
    name = f"{uuid4().hex}{suffix}"
    (root / name).write_bytes(audio_bytes)
    return name


def remove_audio_file(storage_key: str) -> None:
    """Remove only a file directly under the configured audio storage root."""
    root = _storage_root()
    candidate = (root / storage_key).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Invalid stored audio path.") from exc
    if candidate.is_file():
        candidate.unlink()
