"""FastAPI ASGI application for containerized production deployment."""

from __future__ import annotations

import base64
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from gesture_spell_api.engine import LABELS, GestureCNNEngine
from gesture_spell_api.preprocessing import preprocess_png
from gesture_spell_api.server import (
    MAX_UPLOAD_BYTES,
    STATIC_INDEX_PATH,
    VERSION,
    create_default_engine,
)

app = FastAPI(
    title="Gesture Spell Recognition API",
    version=VERSION,
    description=(
        "Zero-TensorFlow CNN gesture classifier (Triangle -> Meteor, Zigzag -> Wind, "
        "Circle -> Barrier) with multi-signal out-of-distribution stroke rejection."
    ),
)


@lru_cache(maxsize=1)
def get_engine() -> GestureCNNEngine:
    return create_default_engine()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not Path(STATIC_INDEX_PATH).exists():
        raise HTTPException(status_code=404, detail="Canvas UI missing.")
    return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "serviceVersion": VERSION,
        "runtime": "pure-numpy",
        "modelReady": True,
        "modelVersion": engine.model_version,
        "labels": list(LABELS),
        "confidenceThreshold": engine.policy.confidence_threshold,
    }


@app.get("/ready")
def ready() -> dict[str, str]:
    get_engine()
    return {"status": "ready"}


async def _predict_impl(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    req_id = request.query_params.get("request_id") or str(uuid.uuid4())

    if "application/json" in content_type:
        payload = await request.json()
        raw_b64 = str(payload.get("image_base64", ""))
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            png_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
        if payload.get("request_id"):
            req_id = str(payload["request_id"])
    elif "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("image") or form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing 'image' or 'file' upload field.")
        png_bytes = await upload.read()
    else:
        png_bytes = await request.body()

    if not png_bytes:
        raise HTTPException(status_code=400, detail="Empty request body.")
    if len(png_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum PNG upload is 1 MiB.")

    try:
        tensor = preprocess_png(png_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return get_engine().predict(tensor, request_id=req_id).to_dict()


@app.post("/predict")
async def predict_compat(request: Request) -> dict[str, Any]:
    return await _predict_impl(request)


@app.post("/api/v1/predict")
async def predict_v1(request: Request) -> dict[str, Any]:
    return await _predict_impl(request)
