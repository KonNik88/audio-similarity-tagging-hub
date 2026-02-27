from __future__ import annotations

import argparse
import json
import time

import requests

from ._common import load_cfg, run_dir


def prom_query(prom_url: str, query: str) -> dict:
    r = requests.get(f"{prom_url}/api/v1/query", params={"query": query}, timeout=10)
    r.raise_for_status()
    return r.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--window", default="1m")  # окно для rate()
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    # RPS по /retrieve 200
    q_rps = f'sum(rate(audiohub_requests_total{{endpoint="/retrieve",status="200"}}[{args.window}]))'
    # p95/p99 latency по histogram bucket
    q_p95 = f'histogram_quantile(0.95, sum(rate(audiohub_retrieval_latency_seconds_bucket[{args.window}])) by (le))'
    q_p99 = f'histogram_quantile(0.99, sum(rate(audiohub_retrieval_latency_seconds_bucket[{args.window}])) by (le))'

    snapshot = {
        "ts": int(time.time()),
        "queries": {
            "rps": q_rps,
            "p95": q_p95,
            "p99": q_p99,
        },
        "results": {
            "rps": prom_query(cfg.prom_url, q_rps),
            "p95": prom_query(cfg.prom_url, q_p95),
            "p99": prom_query(cfg.prom_url, q_p99),
        },
    }

    extra = {}
    for name in [
        "audiohub_mlflow_queue_size",
        "audiohub_mlflow_dropped_total",
        "audiohub_mlflow_worker_errors_total",
    ]:
        try:
            extra[name] = prom_query(cfg.prom_url, name)
        except Exception:
            extra[name] = {"status": "error", "note": "metric not found or query failed"}
    snapshot["results"].update(extra)

    path = d / "snapshots" / "prometheus_snapshot.json"
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
