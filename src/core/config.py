from pathlib import Path
from enum import Enum
from typing import Literal
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.exceptions import ModelConfigError

# 1. Enums: Provide strict types for model architecture and device
class ModelType(str, Enum):
    YOLOX       = "yolox"
    DFINE       = "dfine"        # type-safe discriminator — HF repo stays in HF_MODEL_REPONAME
    RFDETR      = "rfdetr"       # type-safe discriminator — HF repo stays in HF_MODEL_REPONAME
    ULTRALYTICS = "ultralytics"
    OPENVINO    = "openvino"
    YOLO_ONNX   = "yolo_onnx"
    

class Device(str, Enum):
    CPU = "cpu"
    CUDA = "cuda" # Standard PyTorch name for GPU
    GPU = "gpu"   # Common alias or for OpenVINO

class Settings(BaseSettings):
    # --- APP INFO ---
    PROJECT_NAME: str = "Unbreakable Eye"
    
    # --- LOGGING ---
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO" # DEBUG, INFO, WARNING, ERROR
    LOG_JSON: bool = False  # Set to True for structured logs in production

    # --- INPUT ---
    RTSP_URL: str = "0" # "0" for webcam, or actual RTSP link

    SECRET_KEY: str = ""  # Must be set in .env — no default for security

    PERSON_CLASS_ID: int = 0
    TORSO_RATIO: float = 2/3
    WORKING_HEIGHT: int = 384
    WORKING_WIDTH: int = 512

    # #53.3% of the full image & H%64=W%64=0
    # WORKING_HEIGHT: int = 384
    # WORKING_WIDTH:  int = 576
    
    # #71.1% of the full image & H%64=W%64=0
    # WORKING_HEIGHT: int = 512
    # WORKING_WIDTH:  int = 768
    
    WORKING_CHANNELS: int = 3

    SHOW_DEBUG_OVERLAY: bool = False  # True = dev/ops HUD, False = clean client view
    GT_COMPARE_ENABLED: bool = False
    GT_COMPARE_JSON_PATH: str = 'comparison_outputs/gt_match.json'
    PRED_RECORD_ENABLED: bool = False  # opt-in pred sqlite recording (was hardcoded True)

    # --- CROP DUMP (Re-ID debugging) ---
    # Saves the exact person crops fed to the embedding model, organized by
    # camera + tracker ID. Purpose: visually debug why a person's Customer ID
    # changes when they bend/turn. Files land in CROP_DUMP_DIR/cam{N}/tracker_{tid}/
    CROP_DUMP_ENABLED: bool = False
    CROP_DUMP_DIR: str = "data/annotations"
    CROP_DUMP_EVERY_N: int = 5        # save every Nth frame per track
    CROP_DUMP_MAX_PER_TRACK: int = 60 # cap per tracker (oldest deleted first)
    
    
    # Display/native resolution — used for display SHM and crop extraction
    NATIVE_WIDTH:     int = 1920
    NATIVE_HEIGHT:    int = 1080

    @property
    def NATIVE_SHAPE(self) -> tuple[int, int, int]:
        return (self.NATIVE_HEIGHT, self.NATIVE_WIDTH, self.WORKING_CHANNELS)

    @property
    def NATIVE_BYTES(self) -> int:
        return self.NATIVE_HEIGHT * self.NATIVE_WIDTH * self.WORKING_CHANNELS

    @property
    def FRAME_SHAPE(self) -> tuple[int, int, int]:
        if self.WORKING_HEIGHT % 64 or self.WORKING_WIDTH % 64:
            raise ModelConfigError(
                f"WORKING_HEIGHT/WORKING_WIDTH must be multiples of 64 for "
                f"attention-based YOLO models (e.g. YOLOv12) — got "
                f"{self.WORKING_HEIGHT}x{self.WORKING_WIDTH}. Nearest safe values: "
                f"{round(self.WORKING_HEIGHT / 64) * 64}x{round(self.WORKING_WIDTH / 64) * 64}."
            )
        return (self.WORKING_HEIGHT, self.WORKING_WIDTH, self.WORKING_CHANNELS)

    @property
    def FRAME_BYTES(self) -> int:
        return self.WORKING_HEIGHT * self.WORKING_WIDTH * self.WORKING_CHANNELS

    # --- Dataset ---
    POSTGRES_HOST:     str = "localhost"
    POSTGRES_PORT:     int = 5432
    POSTGRES_DB:       str = "unbreakable_eye"
    POSTGRES_USER:     str = "app"
    POSTGRES_PASSWORD: str = ""
    POSTGRES_POOL_MIN: int = 2
    POSTGRES_POOL_MAX: int = 10

    # --- HARDWARE ---
    DEVICE: Device = Device.CPU
    HF_MODEL_FILENAME: str =  "onnx/model_quantized.onnx"
    HF_MODEL_REPONAME: str =  "onnx-community"
    LAMBDA_DISTANCE: float      = 0.005
    SOFT_SPEED_THRESHOLD: float = 300.0
    LAMBDA_SPATIAL: float       = 0.001
    SIZE_RATIO_GATE: float      = 2.0

    # --- MODEL IDENTIFIER & ARCHITECTURE ---
    MODEL_ID: str = "models/yolo_onnx/yolo12s.onnx"
    # --- FEATURE EXTRACTOR MODELS ---
    FEATURE_EXTRACTOR_MODEL: str = 'models/osnet/osnet_ain_x1_0.onnx'
    EMBEDDING_DIM: int = 512
    KNN_N: int = 200
    HF_INPUT_SIZE: int = 640
    # This explicitly tells the system WHAT TYPE of model it is.
    # CRITICAL: This is used to route to the correct model handler and infer default filenames.
    MODEL_ARCH: ModelType = ModelType.YOLO_ONNX

    # --- THRESHOLDS ---
    # Tuned 2026-09: REID 0.7->0.45 fixes ID fragmentation (146 IDs for ~6 people).
    # Lower = more merging. DIVERSITY 0.6->0.35 stores fewer near-duplicate exemplars.
    REID_THRESHOLD: float = 0.45
    DIVERSITY_THRESHOLD: float = 0.35
    EMA_ALPHA: float = 0.1  # EMA blending: 0.9*centroid + 0.1*new_emb. 0 = disabled.
    CONF_THRESHOLD: float = 0.45
    IOU_THRES: float = 0.45
    NMS_THRESHOLD: float = 0.45
    
    CLASS_AGNOSTIC: bool = True # YOLOX specific

    # --- PRIVACY ---
    PRIVACY_BLUR: bool = False
    PRIVACY_BLUR_KERNEL: int = 51

    # --- HEATMAP ---
    HEATMAP_ENABLED: bool = True
    HEATMAP_RETENTION_SECONDS: int = 3600
    HEATMAP_OPACITY: float = 0.25
    HEATMAP_RADIUS: int = 40
    HEATMAP_DECAY_RATE: float = 0.95

    # --- ANALYTICS RETENTION ---
    RAW_RETENTION_DAYS: int = 7
    AGGREGATE_RETENTION_DAYS: int = 30
    ANALYTICS_BATCH_SIZE: int = 100
    ANALYTICS_FLUSH_INTERVAL: float = 5.0

    # --- ZONES ---
    DEFAULT_ZONE_NAME: str = "Full Frame"

    # --- WEB ---
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # --- CHATBOT (Phase 5) ---
    # The shopkeeper pastes their own free API key in the UI. It is encrypted
    # at rest and never seen by the application owner. Each provider is one
    # of: "gemini" (recommended, free tier via Google AI Studio), "openrouter"
    # (free-model aggregator), "groq" (fast inference, free tier).
    CHATBOT_ENABLED: bool = False
    CHATBOT_PROVIDER: Literal["gemini", "openrouter", "groq", "mock"] = "gemini"
    CHATBOT_MODEL: str = "gemini-2.0-flash"
    CHATBOT_API_KEY: str = ""           # user-provided; never sent to any other host
    CHATBOT_DAILY_LIMIT: int = 200      # per user, hard cap
    CHATBOT_MAX_RESULT_ROWS: int = 1000 # hard LIMIT injected into every SQL query
    CHATBOT_QUERY_TIME_BOUND_DAYS: int = 90
    CHATBOT_SYSTEM_PROMPT_PATH: str = "src/chatbot/prompts.py"

    # --- COMPUTED PROPERTIES ---
    # BASE_DIR is fundamental for resolving local paths
    BASE_DIR: str = str(Path(__file__).resolve().parents[2])
    # Pydantic Settings configuration (essential for .env loading)
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore" # Ignore unknown variables in .env without crashing
    )

    @field_validator("SECRET_KEY")
    @classmethod
    def _warn_empty_secret(cls, v: str) -> str:
        if not v:
            import warnings
            warnings.warn("SECRET_KEY is empty — set it in .env before production use")
        return v

    @field_validator("POSTGRES_PASSWORD")
    @classmethod
    def _warn_empty_pg(cls, v: str) -> str:
        if not v:
            import warnings
            warnings.warn("POSTGRES_PASSWORD is empty — set it in .env")
        return v

    @property
    def DISPLAY_SHAPE(self) -> tuple[int, int, int]:
        return (self.NATIVE_HEIGHT, self.NATIVE_WIDTH, self.WORKING_CHANNELS)

    @property
    def DISPLAY_BYTES(self) -> int:
        return self.NATIVE_HEIGHT * self.NATIVE_WIDTH * self.WORKING_CHANNELS

# Instantiate settings once at startup
settings = Settings()