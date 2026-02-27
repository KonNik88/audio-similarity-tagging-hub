from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from qdrant_client import QdrantClient

from .metrics import MLFLOW_LOG_LATENCY, now
from src.audiohub.mlflowx import AsyncMlflowLogger


def _env(key: str, default: str) -> str:
    v = os.getenv(key)
    return default if v is None or v == "" else v


def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except Exception:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except Exception:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = _env("APP_NAME", "audiohub-api")

    # k8s: QDRANT_URL=http://qdrant:6333, локально: http://localhost:6333
    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = _env("QDRANT_COLLECTION", "fsd50k_cnn14_clip_v2")
    qdrant_timeout: float = _env_float("QDRANT_TIMEOUT", 10.0)

    # k8s: MLFLOW_TRACKING_URI=http://mlflow:5000 (если включишь), локально: http://localhost:5000
    mlflow_tracking_uri: str = _env("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow_experiment: str = _env("MLFLOW_EXPERIMENT", "audiohub_api")
    mlflow_enabled: bool = _env_bool("MLFLOW_ENABLED", True)

    mlflow_sample_rate: float = _env_float("MLFLOW_SAMPLE_RATE", 0.2)
    mlflow_queue_max: int = _env_int("MLFLOW_QUEUE_MAX", 10_000)
    mlflow_run_name: str = _env("MLFLOW_RUN_NAME", "api-session")

    max_top_k: int = _env_int("MAX_TOP_K", 50)
    max_vector_dim: int = _env_int("MAX_VECTOR_DIM", 4096)


class MLflowLogger:
    """
    Быстрый API-логгер: enqueue в очередь.
    Реальная запись в MLflow происходит в отдельном worker thread (AsyncMlflowLogger).
    """
    def __init__(self, s: Settings):
        self.enabled = bool(s.mlflow_enabled)
        self._async = None

        if self.enabled:
            self._async = AsyncMlflowLogger(
                enabled=True,
                tracking_uri=s.mlflow_tracking_uri,
                experiment=s.mlflow_experiment,
                run_name=s.mlflow_run_name,
                sample_rate=s.mlflow_sample_rate,
                queue_max=s.mlflow_queue_max,
            )

    def start(self) -> None:
        if self._async:
            self._async.start()

    def shutdown(self) -> None:
        if self._async:
            self._async.shutdown()

    def log_retrieval(self, *, top_k: int, dim: int, latency_ms: float, status: str) -> None:
        if not self._async:
            return

        t0 = now()
        try:
            self._async.log(
                metrics={"latency_ms": float(latency_ms)},
                params={},
                tags={"endpoint": "/retrieve", "status": str(status)},
            )
        finally:
            MLFLOW_LOG_LATENCY.observe(now() - t0)


_settings: Optional[Settings] = None
_qdrant: Optional[QdrantClient] = None
_mllog: Optional[MLflowLogger] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def get_qdrant() -> QdrantClient:
    global _qdrant
    s = get_settings()
    if _qdrant is None:
        _qdrant = QdrantClient(url=s.qdrant_url, timeout=s.qdrant_timeout)
    return _qdrant


def get_mlflow_logger() -> MLflowLogger:
    global _mllog
    if _mllog is None:
        s = get_settings()
        _mllog = MLflowLogger(s)
        try:
            _mllog.start()
        except Exception:
            pass
    return _mllog


def shutdown_mlflow_logger() -> None:
    global _mllog
    if _mllog is not None:
        try:
            _mllog.shutdown()
        except Exception:
            pass
    _mllog = None
