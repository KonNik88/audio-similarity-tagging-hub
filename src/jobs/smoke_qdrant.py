from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import List

import numpy as np
from qdrant_client import QdrantClient


@dataclass
class SmokeResult:
    ok: bool
    points: int
    dim: int
    avg_ms: float
    p95_ms: float
    top1_score: float


def percentile(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    arr = np.array(sorted(values), dtype=float)
    k = int(np.ceil((p / 100.0) * len(arr))) - 1
    k = max(0, min(k, len(arr) - 1))
    return float(arr[k])


def main() -> None:
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection = os.getenv("QDRANT_COLLECTION", "fsd50k_cnn14_clip_v2")
    emb_path = os.getenv(
        "EMB_PATH",
        r"D:\ML\AudioNN\artifacts\embeddings\fsd50k_cnn14_clip_emb_v2_fixed.npy",
    )

    # knobs
    warmup = int(os.getenv("SMOKE_WARMUP", "20"))
    n_queries = int(os.getenv("SMOKE_N_QUERIES", "200"))
    k = int(os.getenv("SMOKE_TOPK", "10"))

    print(f"[smoke_qdrant] url={qdrant_url}")
    print(f"[smoke_qdrant] collection={collection}")
    print(f"[smoke_qdrant] emb_path={emb_path}")
    print(f"[smoke_qdrant] warmup={warmup} n_queries={n_queries} topk={k}")

    client = QdrantClient(url=qdrant_url)

    # collection exists + info
    info = client.get_collection(collection)
    points = int(info.points_count or 0)
    vec_cfg = info.config.params.vectors
    dim = int(vec_cfg.size)

    print(f"[smoke_qdrant] points={points} dim={dim} distance={vec_cfg.distance}")

    # load embeddings
    emb = np.load(emb_path, mmap_mode="r")
    if emb.ndim != 2 or emb.shape[1] != dim:
        raise RuntimeError(f"Embeddings shape mismatch: got {emb.shape}, expected (*,{dim})")
    if not np.isfinite(emb[0]).all():
        raise RuntimeError("Embeddings contain non-finite values")

    # warmup
    for i in range(min(warmup, emb.shape[0])):
        _ = client.query_points(collection_name=collection, query=emb[i].tolist(), limit=k)

    # timed queries (measure client-perceived latency)
    lat_ms: List[float] = []
    top1_score = None

    for i in range(min(n_queries, emb.shape[0])):
        t0 = time.perf_counter()
        res = client.query_points(collection_name=collection, query=emb[i].tolist(), limit=k)
        dt = (time.perf_counter() - t0) * 1000.0
        lat_ms.append(dt)

        if top1_score is None:
            # first query sanity: top1 should be near 1.0 for self-match in cosine space
            top1_score = float(res.points[0].score)

    avg_ms = float(np.mean(lat_ms))
    p95_ms = percentile(lat_ms, 95.0)

    print(f"[smoke_qdrant] avg_ms={avg_ms:.2f} p95_ms={p95_ms:.2f} qps={1000.0/avg_ms:.2f}")
    print(f"[smoke_qdrant] top1_score_first_query={top1_score:.5f}")

    # basic assertions
    if points <= 0:
        raise RuntimeError("Collection is empty")
    if not (0.95 <= top1_score <= 1.000001):
        raise RuntimeError(f"Unexpected top1 score: {top1_score}")

    print("[smoke_qdrant] OK")


if __name__ == "__main__":
    main()
