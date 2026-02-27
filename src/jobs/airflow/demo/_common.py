from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Cfg:
    workspace: Path
    runs_dir: Path

    api_health_url: str
    api_retrieve_url: str

    prom_url: str
    loki_url: str

    mlflow_tracking_uri: str
    mlflow_experiment: str

    emb_path: Path


def load_cfg() -> Cfg:
    workspace = Path(os.getenv("AUDIOHUB_WORKSPACE", "/opt/airflow/workspace"))
    runs_dir = Path(os.getenv("AUDIOHUB_RUNS_DIR", str(workspace / "artifacts" / "demo_runs")))

    api_health_url = os.getenv("API_HEALTH_URL", "http://host.docker.internal:8001/health")
    api_retrieve_url = os.getenv("API_RETRIEVE_URL", "http://host.docker.internal:8001/retrieve")

    prom_url = os.getenv("PROM_URL", "http://prometheus:9090")
    loki_url = os.getenv("LOKI_URL", "http://loki:3100")

    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow_experiment = os.getenv("MLFLOW_EXPERIMENT", "audiohub_demo")

    emb_path = Path(os.getenv("EMB_PATH", str(workspace / "artifacts" / "embeddings" / "fsd50k_cnn14_clip_emb_v2_fixed.npy")))

    return Cfg(
        workspace=workspace,
        runs_dir=runs_dir,
        api_health_url=api_health_url,
        api_retrieve_url=api_retrieve_url,
        prom_url=prom_url,
        loki_url=loki_url,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment=mlflow_experiment,
        emb_path=emb_path,
    )


def run_dir(cfg: Cfg, run_id: str) -> Path:
    d = cfg.runs_dir / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "snapshots").mkdir(exist_ok=True)
    return d


def now_ms() -> int:
    return int(time.time() * 1000)
