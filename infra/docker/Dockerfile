









FROM python:3.10-slim-bookworm AS builder

WORKDIR /build
COPY requirements.txt .
# Network is flaky — retry the whole pip install up to 5 times.
RUN for i in 1 2 3 4 5; do \
      pip install --no-cache-dir --retries 5 --timeout 120 \
          --prefix=/install -r requirements.txt && break; \
      echo "pip install attempt $i failed — retrying in 10s"; \
      sleep 10; \
    done

FROM python:3.10-slim-bookworm

# Runtime deps for opencv-headless (minimal) + netcat for connectivity testing.
# Network is flaky — retry apt-get install up to 5 times.
RUN (apt-get update || \
     (sed -i 's|deb.debian.org|ftp.debian.org|g' \
        /etc/apt/sources.list.d/debian.sources /etc/apt/sources.list 2>/dev/null; \
      apt-get update)) \
    && for i in 1 2 3 4 5; do \
         apt-get install -y --no-install-recommends \
           libglib2.0-0 libxcb1 libxext6 libgl1 netcat-openbsd && break; \
         echo "apt install attempt $i failed — retrying in 10s"; \
         sleep 10; \
       done \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create non-root user EARLY (never changes → stays cached).
# COPY --chown below sets ownership in one pass, so no `chown -R` step
# is needed (that was walking 76MB of cache files → ~400s builds).
RUN useradd -m appuser && mkdir -p /app/models /app/data /app/logs && chown appuser /app/models /app/data /app/logs

# Copy only installed packages from builder (no pip cache, no build tools)
COPY --from=builder /install /usr/local

COPY --chown=appuser src/ ./src/

USER appuser

CMD ["uvicorn", "src.web.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]