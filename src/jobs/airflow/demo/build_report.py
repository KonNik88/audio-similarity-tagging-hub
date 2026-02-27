from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._common import load_cfg, run_dir


def read_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    bench_np = read_json(d / "bench_nopayload.json")
    bench_pl = read_json(d / "bench_payload.json")

    lines = []
    lines.append(f"# AudioHub demo run: {args.run_id}\n")
    lines.append("## Bench results\n")

    def fmt(b: dict | None, title: str) -> None:
        if not b:
            lines.append(f"- **{title}**: (missing)\n")
            return
        lines.append(
            f"- **{title}**: avg={b['avg_ms']:.2f}ms p95={b['p95_ms']:.2f}ms p99={b['p99_ms']:.2f}ms "
            f"max={b['max_ms']:.2f}ms errors={b['errors']}\n"
        )

    fmt(bench_np, "no payload")
    fmt(bench_pl, "with payload")

    lines.append("\n## Snapshots\n")
    lines.append("- Prometheus: `snapshots/prometheus_snapshot.json`\n")
    lines.append("- Loki: `snapshots/loki_snapshot.json`\n")

    report_path = d / "report.md"
    report_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
