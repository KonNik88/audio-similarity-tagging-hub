from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class RetrieveRequest(BaseModel):
    vector: List[float] = Field(..., description="Query vector (e.g., 2048 floats)")
    top_k: int = Field(default=10, ge=1, le=200)
    with_payload: bool = True


class PointOut(BaseModel):
    id: int
    score: float
    payload: Optional[Dict[str, Any]] = None


class RetrieveResponse(BaseModel):
    collection: str
    top_k: int
    points: List[PointOut]


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    collection: str
    points: int
    dim: int
    distance: str
