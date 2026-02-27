from __future__ import annotations

import argparse
import time

import requests

from ._common import load_cfg, run_dir


def wait_ok(url: str, timeout_s: float, name: str) -> None:
    t0 = time.time()
    last_err = None
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                return
            last_err = f"{name}: status={r.status_code} body={r.text[:200]}"
        except Exception as e:
            last_err = f"{name}: {e}"
        time.sleep(1.0)
    raise RuntimeError(f"Timeout waiting {name}: {url}. Last error: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    # API на хосте
    wait_ok(cfg.api_health_url, args.timeout, "api/health")

    # Контейнерные сервисы
    wait_ok(f"{cfg.prom_url}/-/ready", args.timeout, "prometheus")
    wait_ok(f"{cfg.loki_url}/ready", args.timeout, "loki")
    wait_ok(cfg.mlflow_tracking_uri, args.timeout, "mlflow")

    (d / "ready.ok").write_text("OK\n", encoding="utf-8")
    print("READY: OK")


if __name__ == "__main__":
    main()
