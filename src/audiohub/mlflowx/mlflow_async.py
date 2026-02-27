import random
import threading
import time
from dataclasses import dataclass
from queue import Queue, Full, Empty
from typing import Optional, Dict, Any

import mlflow
from prometheus_client import Counter, Gauge, Histogram

MLFLOW_ENQUEUED = Counter("audiohub_mlflow_enqueued_total", "MLflow events enqueued")
MLFLOW_DROPPED = Counter("audiohub_mlflow_dropped_total", "MLflow events dropped (queue full)")
MLFLOW_WORKER_ERRORS = Counter("audiohub_mlflow_worker_errors_total", "MLflow worker errors")
MLFLOW_QUEUE_SIZE = Gauge("audiohub_mlflow_queue_size", "MLflow queue size")
MLFLOW_WORKER_LAT = Histogram("audiohub_mlflow_worker_log_latency_seconds", "MLflow log latency in worker")

@dataclass
class MlflowEvent:
    metrics: Dict[str, float]
    params: Dict[str, Any]
    tags: Dict[str, str]

class AsyncMlflowLogger:
    def __init__(
        self,
        enabled: bool,
        tracking_uri: str,
        experiment: str,
        run_name: str = "api-session",
        sample_rate: float = 0.2,
        queue_max: int = 10_000,
    ):
        self.enabled = enabled
        self.sample_rate = float(sample_rate)
        self.q: Queue[MlflowEvent] = Queue(maxsize=int(queue_max))
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

        if self.enabled:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment)
            # Один run на сессию (не на запрос!)
            self._run = mlflow.start_run(run_name=run_name)
        else:
            self._run = None

    def start(self):
        if not self.enabled:
            return
        self._t = threading.Thread(target=self._worker, daemon=True)
        self._t.start()

    def shutdown(self, timeout: float = 3.0):
        if not self.enabled:
            return
        self._stop.set()
        if self._t:
            self._t.join(timeout=timeout)
        # Завершаем run
        try:
            mlflow.end_run()
        except Exception:
            pass

    def log(self, metrics: Dict[str, float], params: Dict[str, Any], tags: Dict[str, str]):
        if not self.enabled:
            return
        if self.sample_rate < 1.0 and random.random() > self.sample_rate:
            return
        ev = MlflowEvent(metrics=metrics, params=params, tags=tags)
        try:
            self.q.put_nowait(ev)
            MLFLOW_ENQUEUED.inc()
            MLFLOW_QUEUE_SIZE.set(self.q.qsize())
        except Full:
            MLFLOW_DROPPED.inc()

    def _worker(self):
        while not self._stop.is_set():
            try:
                ev = self.q.get(timeout=0.2)
            except Empty:
                continue

            t0 = time.perf_counter()
            try:
                # Логируем только агрегаты/важное
                if ev.params:
                    mlflow.log_params(ev.params)
                if ev.tags:
                    mlflow.set_tags(ev.tags)
                if ev.metrics:
                    mlflow.log_metrics(ev.metrics)
            except Exception:
                MLFLOW_WORKER_ERRORS.inc()
            finally:
                MLFLOW_WORKER_LAT.observe(time.perf_counter() - t0)
                self.q.task_done()
                MLFLOW_QUEUE_SIZE.set(self.q.qsize())
