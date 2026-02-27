from __future__ import annotations

import argparse
import json
import time

import requests

from ._common import load_cfg, run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--lookback_sec", type=int, default=600)  # 10 минут
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    marker_path = d / "marker.txt"
    marker = marker_path.read_text(encoding="utf-8").strip() if marker_path.exists() else "LOKI_SMOKE_TEST"

    query = f'{{job="audiohub-api"}} |= "{marker}"'

    end_ns = int(time.time() * 1e9)
    start_ns = int((time.time() - args.lookback_sec) * 1e9)

    params = {
        "query": query,
        "start": str(start_ns),
        "end": str(end_ns),
        "limit": "2000",
        "direction": "forward",
    }
    r = requests.get(f"{cfg.loki_url}/loki/api/v1/query_range", params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    out = {
        "ts": int(time.time()),
        "query": query,
        "result": data,
    }

    path = d / "snapshots" / "loki_snapshot.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
