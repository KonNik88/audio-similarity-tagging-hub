from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


# -----------------------------
# Config (env-overridable)
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # D:\ML\AudioNN

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "fsd50k_cnn14_clip_v2")

EMB_RAW_PATH = Path(os.getenv(
    "EMB_RAW_PATH",
    str(PROJECT_ROOT / "artifacts" / "embeddings" / "fsd50k_cnn14_clip_emb_v2.npy")
))
EMB_FIXED_PATH = Path(os.getenv(
    "EMB_FIXED_PATH",
    str(PROJECT_ROOT / "artifacts" / "embeddings" / "fsd50k_cnn14_clip_emb_v2_fixed.npy")
))
META_PATH = Path(os.getenv(
    "META_PATH",
    str(PROJECT_ROOT / "artifacts" / "embeddings" / "meta_embeddings_v2.parquet")
))

VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "2048"))
DISTANCE = os.getenv("QDRANT_DISTANCE", "cosine").lower()  # cosine|dot|euclid

BATCH = int(os.getenv("QDRANT_BATCH", "256"))
TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "300"))
RECREATE = os.getenv("QDRANT_RECREATE", "1") == "1"

HNSW_EF_CONSTRUCT = int(os.getenv("HNSW_EF_CONSTRUCT", "128"))
HNSW_M = int(os.getenv("HNSW_M", "16"))


# -----------------------------
# Helpers
# -----------------------------
def _distance() -> qm.Distance:
    if DISTANCE == "cosine":
        return qm.Distance.COSINE
    if DISTANCE == "dot":
        return qm.Distance.DOT
    if DISTANCE in ("euclid", "euclidean"):
        return qm.Distance.EUCLID
    raise ValueError(f"Unsupported distance: {DISTANCE}")


def load_meta(meta_path: Path) -> pd.DataFrame:
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta parquet not found: {meta_path}")
    meta = pd.read_parquet(meta_path)

    if "emb_idx" not in meta.columns:
        meta = meta.copy()
        meta["emb_idx"] = np.arange(len(meta), dtype=np.int64)

    return meta.reset_index(drop=True)


def load_embeddings_with_fix(
    raw_path: Path,
    fixed_path: Path,
    n_expected: int,
    d: int,
) -> np.ndarray:
    """
    If fixed exists -> np.load(fixed)
    Else raw is treated as float32 dump and converted to real .npy (fixed)
    """
    if fixed_path.exists():
        emb = np.load(fixed_path)
        emb = np.asarray(emb, dtype=np.float32)
        if emb.shape != (n_expected, d):
            raise ValueError(f"Fixed embeddings shape mismatch: {emb.shape} vs {(n_expected, d)}")
        return emb

    if not raw_path.exists():
        raise FileNotFoundError(f"Embeddings raw file not found: {raw_path}")

    size_bytes = raw_path.stat().st_size
    expected_bytes = n_expected * d * 4
    if size_bytes != expected_bytes:
        raise ValueError(
            "RAW embeddings file size mismatch.\n"
            f"size_bytes={size_bytes}\nexpected_bytes={expected_bytes}\npath={raw_path}"
        )

    emb = np.fromfile(raw_path, dtype=np.float32).reshape(n_expected, d)
    np.save(fixed_path, emb.astype(np.float32))
    return emb


def _is_missing_scalar(x: Any) -> bool:
    # For scalar types only (str, int, float). For list/ndarray it will throw in pd.isna.
    try:
        return bool(pd.isna(x))
    except Exception:
        return False


def normalize_labels(value: Any) -> Optional[List[str]]:
    """
    Convert labels_list into a JSON-serializable list[str] if possible.
    Return None if missing/empty.
    """
    if value is None:
        return None

    # pandas can store missing as NaN (float)
    if isinstance(value, float) and np.isnan(value):
        return None

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        return [str(x) for x in value]

    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return [str(x) for x in value.tolist()]

    # Sometimes parquet stores list-like as string
    if isinstance(value, str):
        s = value.strip()
        if s == "" or s.lower() == "nan":
            return None
        # Не парсим строку в список (чтобы не вносить неоднозначность).
        # Но можно хранить как single-string, если хочешь — оставим в отдельном поле.
        return [s]

    # Fallback: store as string
    if _is_missing_scalar(value):
        return None
    return [str(value)]


def build_payload(row: pd.Series) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"emb_idx": int(row["emb_idx"])}

    if "split" in row:
        v = row["split"]
        if not _is_missing_scalar(v):
            payload["split"] = str(v)

    if "labels_list" in row:
        labels = normalize_labels(row["labels_list"])
        if labels is not None:
            payload["labels"] = labels

    return payload


def iter_points(emb: np.ndarray, meta: pd.DataFrame, start: int, end: int) -> List[qm.PointStruct]:
    points: List[qm.PointStruct] = []
    for i in range(start, end):
        payload = build_payload(meta.iloc[i])
        points.append(qm.PointStruct(
            id=int(i),
            vector=emb[i].tolist(),
            payload=payload
        ))
    return points


def ensure_collection(client: QdrantClient) -> None:
    exists = client.collection_exists(COLLECTION)

    if RECREATE and exists:
        print("[bootstrap_qdrant] deleting existing collection...")
        client.delete_collection(COLLECTION)

    if (not exists) or RECREATE:
        print("[bootstrap_qdrant] creating collection...")
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=qm.VectorParams(size=VECTOR_SIZE, distance=_distance()),
            hnsw_config=qm.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
            optimizers_config=qm.OptimizersConfigDiff(default_segment_number=2, indexing_threshold=20000),
        )
    else:
        print("[bootstrap_qdrant] collection exists; RECREATE=0, keeping it.")


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    print(f"[bootstrap_qdrant] qdrant_url={QDRANT_URL}")
    print(f"[bootstrap_qdrant] collection={COLLECTION}")
    print(f"[bootstrap_qdrant] meta_path={META_PATH}")
    print(f"[bootstrap_qdrant] emb_raw_path={EMB_RAW_PATH}")
    print(f"[bootstrap_qdrant] emb_fixed_path={EMB_FIXED_PATH}")

    meta = load_meta(META_PATH)
    n = len(meta)

    emb = load_embeddings_with_fix(EMB_RAW_PATH, EMB_FIXED_PATH, n_expected=n, d=VECTOR_SIZE)
    emb = np.asarray(emb, dtype=np.float32)

    print(f"[bootstrap_qdrant] embeddings: shape={emb.shape}, dtype={emb.dtype}, finite={np.isfinite(emb).all()}")

    client = QdrantClient(url=QDRANT_URL, timeout=TIMEOUT)
    ensure_collection(client)

    total = n
    print(f"[bootstrap_qdrant] uploading points: total={total}, batch={BATCH}")

    for start in range(0, total, BATCH):
        end = min(start + BATCH, total)
        pts = iter_points(emb, meta, start, end)
        client.upsert(collection_name=COLLECTION, points=pts, wait=True)

        # лог каждые ~20 батчей и в конце
        if (start // BATCH) % 20 == 0 or end == total:
            print(f"[bootstrap_qdrant] uploaded {end}/{total}")

    info = client.get_collection(COLLECTION)
    print(f"[bootstrap_qdrant] done. points_count={info.points_count}")


if __name__ == "__main__":
    main()
