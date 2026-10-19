FROM python:3.10-slim

WORKDIR /app

# Configure PyPI mirror and HuggingFace mirror environment variables
ENV PIP_INDEX_URL=https://mirror-pypi.runflare.com/simple
ENV HF_ENDPOINT=https://hf-mirror.com

RUN useradd -m appuser

COPY requirements.txt .

# Use the configured PyPI mirror (removed --no-index)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY --chown=appuser src/ ./src/

USER appuser

CMD ["uvicorn", "src.web.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]