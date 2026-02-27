import time
from prometheus_client import Counter, Histogram

REQS_TOTAL = Counter(
    "audiohub_requests_total",
    "Total HTTP requests",
    ["endpoint", "method", "status"],
)

RETRIEVAL_LATENCY = Histogram(
    "audiohub_retrieval_latency_seconds",
    "Qdrant retrieval latency",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
)

MLFLOW_LOG_LATENCY = Histogram(
    "audiohub_mlflow_log_latency_seconds",
    "MLflow logging latency",
    buckets=(0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
)

def now() -> float:
    return time.perf_counter()
