# Unbreakable Eye — Project State Summary

**Last updated:** July 26, 2026
**Profile:** headmaster
**Repo:** `/home/esi/unbreakable-eye` (GitHub: mralamdari/unbreakable-eye)

---

## What Works (End-to-End Pipeline Verified)

```
Cameras → YOLO → ByteTrack → Crops → OSNet → Embeddings → DB Writer → PostgreSQL
```

- **146 customers, 492 embeddings** in DB (live data from July 25 session)
- Cross-camera Re-ID working (cam 1 + cam 11 share identities)
- Embedding eviction (max 12 per customer) working
- `last_seen` timestamps updating per frame

---

## Core Architecture

| Component | Tech | Key Files |
|-----------|------|-----------|
| Detection | YOLO ONNX (UltralyticsONNXDetector) | `src/vision/detectors/ultralytics_yolo_onnx.py` |
| Tracking | ByteTrack (supervision) | `src/engine/pipeline.py:batched_detector_worker` |
| Re-ID | OSNet ONNX (shared embedder) | `src/engine/pipeline.py:shared_embedder_worker` |
| Database | PostgreSQL + async writer | `src/core/database.py`, `src/core/db_writer.py` |
| API | FastAPI | `src/api/main.py` |
| Deployment | Docker Compose | `docker-compose.yml` |

---

## Known Issues (Last Session)

1. **Re-ID threshold too strict** → 146 customer IDs for ~5-6 real people
   - Check `REID_THRESHOLD` and `DIVERSITY_THRESHOLD` in `src/core/config.py`
   - Need to lower threshold so same person matches existing customer

2. **Batched detector bug** (fixed in session 20260726)
   - Line 1487 in `src/engine/pipeline.py`: debug `print()` referenced vars before assignment
   - Fixed: moved `logger.debug` after variable assignments

---

## Test Suite Status

- **59/59 unit tests pass** (CI green)
- Files: `tests/unit/test_exceptions.py`, `test_alert_rate_limiter.py`, `test_heatmap.py`, `test_zone_dwell.py`
- CI workflow fixed (`.github/workflows/ci.yml`) — was commented out, onnxruntime version wrong
- Run locally: `cd /home/esi/unbreakable-eye && .venv/bin/python -m pytest tests/unit -v`

---

## Docker Stack

```bash
docker compose up -d
# Services: api, db, redis, worker (pipeline), telegram-bot
```

Key containers:
- `unbreakable_eye_api` — FastAPI
- `unbreakable_eye_db` — PostgreSQL
- `unbreakable_eye_worker` — pipeline (detection → tracking → Re-ID → DB)

---

## Models (in `models/`)

| Model | Path | Notes |
|-------|------|-------|
| YOLO | `models/yolo_onnx/yolo12s.onnx` | Primary (also have yolo11n, yolov8n) |
| OSNet | `models/osnet/osnet_x1_0.onnx` | Re-ID embedder |

---

## Next Priority Items

1. **Fix Re-ID threshold** — tune so 5-6 people = 5-6 customer IDs
2. **Clean debug logs** — remove excessive `logger.info`/`print` from pipeline
3. **Add Prometheus `/metrics`** — now that pipeline works
4. **Telegram module** — alerts, reports, Cloudflare Worker
5. **Analytics writer** — hourly aggregation, retention
6. **OpenVINO export** — for Jetson/edge deployment
7. **README polish + demo GIF** — for open-source launch

---

## Commands Quick Reference

```bash
# Start stack
cd /home/esi/unbreakable-eye && docker compose up -d

# View pipeline logs
docker logs -f unbreakable_eye_worker

# Check DB
docker exec -it unbreakable_eye_db psql -U app -d unbreakable_eye -c "SELECT COUNT(*) FROM customers;"

# Run tests
.venv/bin/python -m pytest tests/unit -v

# Test detector standalone
.venv/bin/python scripts/test_batch_detector.py
```

---

## Hermes Agent Context (This Profile)

- **Profile:** `headmaster` → `~/.hermes/profiles/headmaster/`
- **Persona skills loaded:** `devops-mode` (primary for this project), `business-mode`, `jobhunter-mode`
- **Telegram topics:** HeadMaster (50417), JobHunter (50421), DevOps (50419), Business (50423)
- **Known gotcha:** If all topics respond identically → check `AGENTS.md` + `SOUL.md` in profile dir (hardcode identity, override `dm_topics`)
- **Web search:** Tavily backend needs API key in `.env` (`export TAVILY_API_KEY="***"`)

---

## How to Restore Context in New Session

1. `cd /home/esi/unbreakable-eye`
2. Read this file: `cat PROJECT_STATE.md`
3. Check git status: `git status`
4. Run pipeline test: `.venv/bin/python scripts/test_batch_detector.py`
5. Continue from "Next Priority Items" above