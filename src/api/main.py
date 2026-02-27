from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from .deps import (
    get_settings,
    get_qdrant,
    get_mlflow_logger,
    shutdown_mlflow_logger,
)

from .schemas import RetrieveRequest, RetrieveResponse, PointOut, HealthResponse
from .metrics import REQS_TOTAL, RETRIEVAL_LATENCY, now
from .services.similar import query_similar


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title=s.app_name)

    @app.on_event("startup")
    def _startup():
        get_mlflow_logger()

    @app.on_event("shutdown")
    def _shutdown():
        # корректно гасим воркер и закрываем run
        shutdown_mlflow_logger()

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        try:
            resp = await call_next(request)
            status = str(resp.status_code)
        except Exception:
            status = "500"
            raise
        finally:
            REQS_TOTAL.labels(endpoint=request.url.path, method=request.method, status=status).inc()
        return resp

    @app.get("/metrics")
    def metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", response_model=HealthResponse)
    def health():
        q = get_qdrant()
        try:
            info = q.get_collection(s.qdrant_collection)
            return HealthResponse(
                status="ok",
                qdrant=s.qdrant_url,
                collection=s.qdrant_collection,
                points=int(info.points_count),
                dim=int(info.config.params.vectors.size),
                distance=str(info.config.params.vectors.distance.value)
                if hasattr(info.config.params.vectors.distance, "value")
                else str(info.config.params.vectors.distance),
            )
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"qdrant not ready: {e}")

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(req: RetrieveRequest):
        q = get_qdrant()
        mllog = get_mlflow_logger()

        dim = len(req.vector)
        if dim <= 0 or dim > s.max_vector_dim:
            raise HTTPException(status_code=400, detail=f"bad vector dim={dim}")

        top_k = min(req.top_k, s.max_top_k)

        t0 = now()
        try:
            points = query_similar(
                q,
                collection=s.qdrant_collection,
                vector=req.vector,
                top_k=top_k,
                with_payload=req.with_payload,
            )
        except Exception as e:
            ms = 1000.0 * (now() - t0)
            # Важно: это теперь enqueue, а не синхронный MLflow
            try:
                mllog.log_retrieval(top_k=top_k, dim=dim, latency_ms=ms, status="error")
            except Exception:
                pass
            raise HTTPException(status_code=500, detail=str(e))

        dt = now() - t0
        RETRIEVAL_LATENCY.observe(dt)
        ms = 1000.0 * dt

        # Важно: это enqueue, а не синхронный MLflow
        try:
            mllog.log_retrieval(top_k=top_k, dim=dim, latency_ms=ms, status="ok")
        except Exception:
            pass

        out = [
            PointOut(id=int(p.id), score=float(p.score), payload=(p.payload if req.with_payload else None))
            for p in points
        ]
        return RetrieveResponse(collection=s.qdrant_collection, top_k=top_k, points=out)

    return app


app = create_app()
