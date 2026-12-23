"""Centralized runtime configuration for VoxScholar.

Single source of truth for canonical defaults across storage, providers,
audio wire format, and agent bounds. Values are loaded from environment
variables or a local ``.env`` file and validated eagerly at startup so
misconfigurations fail fast rather than mid-turn.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Canonical protocol constants shared across API, voice, and storage layers.
CANONICAL_SAMPLE_RATE_HZ: int = 16_000
CANONICAL_SAMPLE_WIDTH_BYTES: int = 2  # 16-bit signed LE mono PCM (s16le)
CANONICAL_CHANNELS: int = 1
CANONICAL_FRAME_DURATION_MS: int = 32
CANONICAL_FRAME_SAMPLES: int = 512  # 16000 Hz * 0.032 s
CANONICAL_FRAME_BYTES: int = CANONICAL_FRAME_SAMPLES * CANONICAL_SAMPLE_WIDTH_BYTES  # 1024 B
BINARY_TTS_HEADER_FORMAT: str = ">III"  # big-endian uint32: (turn_id, generation_id, seq)
BINARY_TTS_HEADER_BYTES: int = 12
TTS_CANCEL_EVENT: str = "tts_cancel"


class Settings(BaseSettings):
    """Typed, validated application settings loaded from `.env` / environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # --- App & Runtime ---
    APP_ENV: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    AUTH_MODE: Literal["none", "api_key"] = "none"
    API_KEY: str | None = None
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:5173,http://localhost:8000"
    MAX_WS_SESSIONS_PER_WORKER: int = Field(default=10, ge=1, le=500)
    MAX_UPLOAD_SIZE_MB: int = Field(default=50, ge=1, le=500)
    INGESTION_MAX_WORKERS: int = Field(default=2, ge=1, le=32)
    VOICE_ML_MAX_WORKERS: int = Field(default=4, ge=1, le=64)
    UPLOAD_DIR: str = "./data/uploads"

    # --- Storage Backend ---
    STORAGE_BACKEND: Literal["memory", "postgres"] = "memory"
    DATABASE_URL: str = "postgresql+asyncpg://voxscholar:voxscholar@localhost:5432/voxscholar"
    DB_POOL_SIZE: int = Field(default=10, ge=1, le=100)
    DB_MAX_OVERFLOW: int = Field(default=10, ge=0, le=100)

    # --- Embedding Provider (Canonical: BAAI/bge-base-en-v1.5, dim=768) ---
    EMBEDDING_PROVIDER: Literal["mock", "local_st", "openai"] = "mock"
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    EMBEDDING_DIM: int = Field(default=768, ge=1)

    # --- LLM Provider ---
    LLM_PROVIDER: Literal["mock", "ollama", "openai", "anthropic"] = "mock"
    LLM_MODEL: str = "qwen2.5:14b-instruct"
    LLM_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=2.0)
    LLM_REQUEST_TIMEOUT_S: float = Field(default=30.0, gt=0.0)
    MAX_CRITIC_LOOPS: int = Field(default=2, ge=0, le=2)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None

    # --- Speech-to-Text (STT) Provider ---
    STT_PROVIDER: Literal["mock", "faster_whisper", "deepgram"] = "mock"
    STT_MODEL: str = "small"
    STT_DEVICE: Literal["cpu", "cuda", "auto"] = "cpu"
    STT_COMPUTE_TYPE: Literal["int8", "float16", "float32"] = "int8"
    STT_LANGUAGE: str = "en"
    DEEPGRAM_API_KEY: str | None = None

    # --- Text-to-Speech (TTS) Provider ---
    TTS_PROVIDER: Literal["mock", "kokoro", "piper", "elevenlabs"] = "mock"
    TTS_MODEL: str = "kokoro-82m"
    TTS_VOICE: str = "af_heart"
    SAMPLE_RATE_HZ: int = Field(default=CANONICAL_SAMPLE_RATE_HZ, ge=8000, le=48000)
    ELEVENLABS_API_KEY: str | None = None
    ELEVENLABS_VOICE_ID: str | None = None

    # --- Voice Activity Detection ---
    VAD_PROVIDER: Literal["silero", "energy", "mock"] = "silero"
    VAD_EOS_SILENCE_MS: int = Field(default=550, ge=100, le=5000)
    VAD_BARGE_IN_THRESHOLD: float = Field(default=0.75, ge=0.0, le=1.0)
    VAD_BARGE_IN_MIN_SPEECH_MS: int = Field(default=180, ge=32, le=2000)

    # --- External Research Search ---
    SEARCH_PROVIDER: Literal["none", "arxiv", "tavily"] = "none"
    EXTERNAL_SEARCH_TIMEOUT_S: float = Field(default=4.0, gt=0.0)
    EXTERNAL_SEARCH_MAX_RESULTS: int = Field(default=5, ge=1, le=20)
    TAVILY_API_KEY: str | None = None

    # --- Evaluation Harness ---
    EVAL_JUDGE_PROVIDER: Literal["mock", "openai", "ollama", "anthropic"] = "mock"
    EVAL_JUDGE_MODEL: str = "gpt-4o-mini"
    EVAL_FAITHFULNESS_THRESHOLD: float = Field(default=0.95, ge=0.0, le=1.0)

    # --- Observability & Tracing ---
    OTEL_EXPORTER: Literal["none", "console", "phoenix", "langsmith"] = "none"
    OTEL_SERVICE_NAME: str = "voxscholar-api"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = "http://localhost:4317"
    OTEL_LOG_CONTENT: bool = False
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str | None = None
    LANGSMITH_PROJECT: str = "voxscholar-mvp"

    @field_validator("ALLOWED_ORIGINS")
    @classmethod
    def _strip_origins(cls, value: str) -> str:
        return ",".join(origin.strip() for origin in value.split(",") if origin.strip())

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def allowed_origins_list(self) -> list[str]:
        """Parsed list of CORS origins."""
        if not self.ALLOWED_ORIGINS:
            return []
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached ``Settings`` instance."""
    return Settings()
