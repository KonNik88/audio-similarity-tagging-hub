from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from ._common import load_cfg, run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    log_path = Path(cfg.workspace / "logs" / "api.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    marker = f"LOKI_SMOKE_TEST run_id={args.run_id} ts={datetime.now(timezone.utc).isoformat()}"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(marker + "\n")

    (d / "marker.txt").write_text(marker + "\n", encoding="utf-8")
    print(marker)


if __name__ == "__main__":
    main()
