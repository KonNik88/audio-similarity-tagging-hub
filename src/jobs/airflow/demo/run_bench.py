from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from ._common import load_cfg, run_dir

LINE_RE = re.compile(
    r"OK=(?P<ok>\d+)/(?P<n>\d+)\s+errors=(?P<errors>\d+)\s+payload=(?P<payload>True|False)\s+top_k=(?P<topk>\d+)"
    r"\s+\|\s+avg_ms=(?P<avg>[\d.]+)\s+p50_ms=(?P<p50>[\d.]+)\s+p95_ms=(?P<p95>[\d.]+)\s+p99_ms=(?P<p99>[\d.]+)\s+max_ms=(?P<max>[\d.]+)"
)


def parse_line(s: str) -> dict:
    m = LINE_RE.search(s.strip())
    if not m:
        raise ValueError(f"Cannot parse bench output: {s}")
    d = m.groupdict()
    return {
        "ok": int(d["ok"]),
        "n": int(d["n"]),
        "errors": int(d["errors"]),
        "payload": d["payload"] == "True",
        "topk": int(d["topk"]),
        "avg_ms": float(d["avg"]),
        "p50_ms": float(d["p50"]),
        "p95_ms": float(d["p95"]),
        "p99_ms": float(d["p99"]),
        "max_ms": float(d["max"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--payload", choices=["true", "false"], required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--row", type=int, default=0)
    args = ap.parse_args()

    cfg = load_cfg()
    d = run_dir(cfg, args.run_id)

    bench_path = Path(cfg.workspace / "bench.py")
    if not bench_path.exists():
        raise FileNotFoundError(f"bench.py not found at {bench_path}")

    payload_flag = ["--payload"] if args.payload == "true" else []

    cmd = [
        "python",
        str(bench_path),
        "--url",
        cfg.api_retrieve_url,
        "--vec",
        str(cfg.emb_path),
        "--n",
        str(args.n),
        "--topk",
        str(args.topk),
        "--row",
        str(args.row),
    ] + payload_flag

    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()

    if p.returncode != 0:
        raise RuntimeError(f"bench.py failed rc={p.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}")

    # берём последнюю непустую строку как основную
    lines = [ln for ln in out.splitlines() if ln.strip()]
    last = lines[-1] if lines else out
    metrics = parse_line(last)

    kind = "payload" if metrics["payload"] else "nopayload"
    (d / f"bench_{kind}.txt").write_text(out + "\n", encoding="utf-8")
    (d / f"bench_{kind}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"BENCH {kind}: {metrics}")


if __name__ == "__main__":
    main()
