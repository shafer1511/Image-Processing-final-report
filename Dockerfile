# Hugging Face Spaces (Docker SDK) & local container image
# Intelligent Media Restoration & Semantic Archiving Studio — Group 204
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    STUDIO_RUNTIME_DIR=/tmp/studio_runtime \
    HF_HOME=/app/models_cache/huggingface

# System libraries required by OpenCV (cv2) and PyTorch runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user compatible with Hugging Face Spaces Docker SDK (UID 1000)
RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

COPY studio/ ./studio/
COPY static/ ./static/
COPY scripts/ ./scripts/
COPY data/samples/ ./data/samples/
COPY docs/ ./docs/
COPY README.md ./README.md

# Optional build-time model preloading:
# docker build --build-arg PRELOAD_MODELS=1 -t studio-group-204 .
ARG PRELOAD_MODELS=0
RUN mkdir -p /app/models_cache/huggingface /app/data/archive /app/data/sessions /tmp/studio_runtime && \
    if [ "$PRELOAD_MODELS" = "1" ]; then python scripts/download_models.py; fi && \
    chown -R user:user /app /tmp/studio_runtime

USER user

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "studio.app:app", "--host", "0.0.0.0", "--port", "7860"]
