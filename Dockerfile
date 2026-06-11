# ─────────────────────────────────────────────────────────────────────────────
# Virtual Try-On Service – Dockerfile
# Optimised for Render.com deployment
#
# CPU build (free tier / Render Starter):
#   docker build -t virtual-tryon .
#
# GPU build (Render GPU / RunPod):
#   docker build --build-arg BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime \
#                -t virtual-tryon-gpu .
# ─────────────────────────────────────────────────────────────────────────────

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

# ── System deps ──────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python env ───────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# ── Install Python deps ───────────────────────────────────────────────────────
# Copy requirements first so Docker layer cache is reused on code-only changes.
COPY requirements.txt .

# For CPU-only: install standard torch (smaller image)
# For GPU: the base image already has CUDA torch; skip reinstalling it.
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY . .

# Create output and cache directories
RUN mkdir -p /tmp/tryon_outputs /app/.cache/huggingface

# ── Pre-download model weights at build time (optional but recommended) ───────
# Uncomment to bake weights into the image (~5 GB larger image, but faster cold start):
#
# ARG HF_TOKEN=""
# RUN python -c "
# from huggingface_hub import snapshot_download
# snapshot_download('yisol/IDM-VTON', token='${HF_TOKEN}' or None)
# snapshot_download('mattmdjaga/segformer_b2_clothes')
# "

# ── Port ─────────────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Health check ─────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Entrypoint ───────────────────────────────────────────────────────────────
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "30"]
