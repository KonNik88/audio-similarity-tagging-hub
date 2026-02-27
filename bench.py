# D:\ML\AudioNN\bench.py
import argparse
import statistics as st
import time

import numpy as np
import requests


def pct(xs, p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = int(round((p / 100.0) * (len(xs) - 1)))
    k = max(0, min(k, len(xs) - 1))
    return xs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001/retrieve")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--payload", action="store_true")
    ap.add_argument(
        "--vec",
        default=r"D:\ML\AudioNN\artifacts\embeddings\fsd50k_cnn14_clip_emb_v2_fixed.npy",
    )
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    x = np.load(args.vec)
    v = x[args.row].tolist()

    sess = requests.Session()

    # warmup
    for _ in range(5):
        sess.post(args.url, json={"vector": v, "top_k": args.topk, "with_payload": args.payload}, timeout=args.timeout)

    times = []
    errors = 0
    for i in range(args.n):
        t0 = time.perf_counter()
        r = sess.post(
            args.url,
            json={"vector": v, "top_k": args.topk, "with_payload": args.payload},
            timeout=args.timeout,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            errors += 1
            if errors <= 3:
                print("ERR", i, r.status_code, r.text[:200])
            continue
        times.append(dt)

    if not times:
        print("No successful requests. errors=", errors)
        return

    print(
        f"OK={len(times)}/{args.n} errors={errors} payload={args.payload} top_k={args.topk}"
        f" | avg_ms={st.mean(times):.2f}"
        f" p50_ms={pct(times,50):.2f}"
        f" p95_ms={pct(times,95):.2f}"
        f" p99_ms={pct(times,99):.2f}"
        f" max_ms={max(times):.2f}"
    )


if __name__ == "__main__":
    main()
