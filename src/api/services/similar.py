from __future__ import annotations

from typing import List, Sequence
from qdrant_client import QdrantClient


def query_similar(
    client: QdrantClient,
    *,
    collection: str,
    vector: List[float],
    top_k: int,
    with_payload: bool = True,
):
    # qdrant-client 1.16.x -> query_points
    res = client.query_points(
        collection_name=collection,
        query=vector,
        limit=top_k,
        with_payload=with_payload,
    )
    return res.points
