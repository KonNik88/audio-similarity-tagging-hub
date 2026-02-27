from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow

from ._common import load_cfg, run_dir


def load_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment)

    bench_np = load_json(d / "bench_nopayload.json")
    bench_pl = load_json(d / "bench_payload.json")

    with mlflow.start_run(run_name=f"demo-run-{args.run_id}"):
        mlflow.set_tag("project", "audiohub")
        mlflow.set_tag("pipeline", "demo_run")
        mlflow.set_tag("run_id", args.run_id)

        if bench_np:
            for k in ["avg_ms", "p95_ms", "p99_ms", "errors"]:
                mlflow.log_metric(f"bench_nopayload_{k}", float(bench_np[k]))
        if bench_pl:
            for k in ["avg_ms", "p95_ms", "p99_ms", "errors"]:
                mlflow.log_metric(f"bench_payload_{k}", float(bench_pl[k]))

        # артефакты: весь каталог прогона (json/txt/snapshots/report)
        mlflow.log_artifacts(str(d), artifact_path="demo_run")

    print("MLflow run logged OK")


if __name__ == "__main__":
    main()
