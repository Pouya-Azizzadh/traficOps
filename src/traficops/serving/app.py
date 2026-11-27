"""FastAPI application for TrafiCops forecasting.

Import-safe: importing this module builds the app object but performs NO model
loading, training, or data ingestion. The model is loaded once at application
startup (lifespan) via a provider, and reused for all requests.

Endpoints:
  GET  /health   liveness
  GET  /ready    readiness (model loaded)
  GET  /model/info
  POST /predict  24-hour forecast
  GET  /metrics  Prometheus metrics
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from traficops.config import get_settings
from traficops.serving.inference import inverse_scale, predict_scaled, preprocess_input
from traficops.serving.model_loader import ModelBundle, load_default_bundle
from traficops.serving.schemas import PredictRequest, PredictResponse
from traficops.utils.exceptions import TrafficMLOpsError
from traficops.utils.logging import get_logger

logger = get_logger(__name__)

REQUESTS = Counter(
    "traficops_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)
LATENCY = Histogram(
    "traficops_request_latency_seconds", "Request latency", ["endpoint"]
)
PREDICTIONS = Counter("traficops_predictions_total", "Total predictions served")

Provider = Callable[[], ModelBundle]


def create_app(provider: Provider | None = None) -> FastAPI:
    """Build the FastAPI app. ``provider`` loads the model (default: env-based)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.bundle = (provider or load_default_bundle)()
            logger.info(
                "Model loaded: %s v%s (%s)",
                app.state.bundle.name,
                app.state.bundle.version,
                app.state.bundle.source,
            )
        except TrafficMLOpsError as exc:
            # Dev convenience: allow startup without a model (readiness stays 503).
            if os.environ.get("TRAFFICOPS_ALLOW_NO_MODEL", "").lower() in ("1", "true", "yes"):
                logger.warning("Starting without a model (TRAFFICOPS_ALLOW_NO_MODEL): %s", exc)
                app.state.bundle = None
            else:
                raise
        yield

    app = FastAPI(title="TrafiCops API", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError):
        # Return a sanitized 422 (do not echo invalid input, which may contain NaN/Inf).
        return JSONResponse(status_code=422, content={"detail": "validation error"})

    @app.middleware("http")
    async def _metrics(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        endpoint = request.url.path
        REQUESTS.labels(request.method, endpoint, response.status_code).inc()
        LATENCY.labels(endpoint).observe(elapsed)
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        bundle = getattr(app.state, "bundle", None)
        if bundle is None:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return JSONResponse({"status": "ready", "model": bundle.name, "version": bundle.version})

    @app.get("/model/info")
    def model_info() -> dict:
        b: ModelBundle | None = getattr(app.state, "bundle", None)
        if b is None:
            return {"status": "no_model"}
        return {
            "name": b.name,
            "version": b.version,
            "source": b.source,
            "input_window": b.input_window,
            "horizon": b.horizon,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        b: ModelBundle | None = getattr(app.state, "bundle", None)
        if b is None:
            return JSONResponse({"detail": "model not loaded"}, status_code=503)
        try:
            x = preprocess_input(req.input_window, b.scaler, b.input_window)
            scaled = predict_scaled(b.model, x)
            forecast = inverse_scale(b.scaler, scaled)
        except TrafficMLOpsError as exc:
            logger.error("Prediction error: %s", exc)
            return JSONResponse({"detail": str(exc)}, status_code=400)
        PREDICTIONS.inc()
        return PredictResponse(
            series_id=req.series_id,
            forecast=[float(v) for v in forecast.tolist()],
            horizon=b.horizon,
            timestamps=req.timestamps,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


# Module-level app for `uvicorn traficops.serving.app:app` (no model load on import).
app = create_app()