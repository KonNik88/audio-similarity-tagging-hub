from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.audiohub.mlflowx import AsyncMlflowLogger


@dataclass
class MlflowLoggerConfig:
    enabled: bool
    tracking_uri: str
    experiment: str
    run_name: str = "api-session"
    sample_rate: float = 0.2
    queue_max: int = 10_000


class NullMlflowLogger:
    def start(self) -> None:
        return

    def shutdown(self) -> None:
        return

    def log_retrieval(self, top_k: int, dim: int, latency_ms: float, status: str) -> None:
        return


class ApiMlflowLogger:
    """
    Обёртка над AsyncMlflowLogger: API вызывает log_retrieval(),
    а внутри это enqueue в очередь (MLflow пишется воркером).
    """
    def __init__(self, cfg: MlflowLoggerConfig):
        self.cfg = cfg
        self._async: Optional[AsyncMlflowLogger] = None

        if cfg.enabled:
            self._async = AsyncMlflowLogger(
                enabled=True,
                tracking_uri=cfg.tracking_uri,
                experiment=cfg.experiment,
                run_name=cfg.run_name,
                sample_rate=cfg.sample_rate,
                queue_max=cfg.queue_max,
            )

    def start(self) -> None:
        if self._async:
            # Важно: старт воркера
            self._async.start()

            # Важно: параметры логируем ОДИН раз, а не на каждый запрос.

    def shutdown(self) -> None:
        if self._async:
            self._async.shutdown()

    def log_retrieval(self, top_k: int, dim: int, latency_ms: float, status: str) -> None:
        """
        Никаких start_run/log_* синхронно тут быть не должно.
        Только enqueue.
        """
        if not self._async:
            return

        # В MLflow логируем минимум: latency как метрика.
        # top_k и dim — лучше как tags/params НЕ писать каждый раз (лишний overhead и кардинальность).
        self._async.log(
            metrics={"retrieve_latency_ms": float(latency_ms)},
            params={},  # принципиально пусто per-request
            tags={"endpoint": "/retrieve", "status": str(status)},
        )
