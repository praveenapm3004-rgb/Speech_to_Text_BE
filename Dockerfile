# syntax=docker/dockerfile:1
# Dockerfile for Hugging Face Spaces (Docker SDK).
# The app listens on port 7860, which is the port HF Spaces exposes by default.

FROM python:3.11-slim

# System libraries:
#   libgomp1 -> required by ctranslate2 (Faster-Whisper backend)
#   ffmpeg   -> audio decoding for uploaded/streamed audio
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user (Hugging Face Spaces best practice).
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR $HOME/app

# Install the CPU-only PyTorch build first. The default PyPI wheel bundles CUDA
# (~2.5 GB); the CPU wheel is far smaller and is all this app needs.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# Remaining Python dependencies. torch is already satisfied above, so it is skipped.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application code.
COPY --chown=user:user . .

USER user

EXPOSE 7860

# IMPORTANT: HF Spaces does not inject $PORT. The app must listen on 7860
# (matching app_port in README.md).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
