"""One inference slot by default, including request parsing and rendering."""

import asyncio
import json
import logging
import os
import secrets
import time

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .engine import Capacity, Engine, Level, Options, Profile, Result, models, prep

app = FastAPI()
engine = Engine()
slots = asyncio.Semaphore(int(os.getenv("MAX_INFLIGHT", "1")))
log = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def limits(request: Request, call_next):
    key = os.getenv("API_KEY", "")
    if request.url.path not in ("/health", "/ready"):
        if not key and os.getenv("ENV") == "production":
            return JSONResponse({"error": "missing_server_key"}, 503)
        if key and not secrets.compare_digest(
            request.headers.get("x-api-key", "").encode(), key.encode()
        ):
            return JSONResponse({"error": "unauthorized"}, 401)
    if request.method != "POST":
        return await call_next(request)
    limit = 2 * prep.MAX_BYTES + 100000
    length = request.headers.get("content-length", "")
    if (
        len(length) > 12
        or not length.isascii()
        or not length.isdigit()
        or "transfer-encoding" in request.headers
    ):
        return JSONResponse({"error": "length_required"}, 411)
    if int(request.headers["content-length"]) > limit:
        return JSONResponse({"error": "body_limit"}, 413)
    if slots.locked():
        return JSONResponse({"error": "busy"}, 429)
    async with slots:
        start = time.monotonic()
        response = await call_next(request)
        log.info(
            json.dumps(
                {
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round(1000 * (time.monotonic() - start)),
                }
            )
        )
        return response


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/ready")
def ready():
    if os.getenv("ENV") == "production" and not os.getenv("API_KEY"):
        raise HTTPException(503, "key_missing")
    try:
        models.session(engine.path or models.ROOT / "nano.onnx")
    except Exception as exc:
        raise HTTPException(503, "model_unavailable") from exc
    return {"ready": True}


@app.get("/v1/model-info")
def info():
    return {
        "version": engine.version,
        "provider": "CPUExecutionProvider",
        "classes": models.CLASSES if engine.path else ["bottle_box"],
        "interval_calibrated": False,
    }


@app.post("/v1/analyze")
def analyze(
    photo: UploadFile,
    second: UploadFile | None = None,
    nominal_capacity_ml: float | None = Form(None),
    level: float | None = Form(None),
    mode: str = Form("AUTO"),
    height_mm: float | None = Form(None),
    marker_mm: float | None = Form(None),
    shape: str | None = Form(None),
    full: float = Form(0.09),
    diagnostics: bool = Form(False),
    ocr: bool = Form(True),
    camera: str | None = Form(None),
) -> Result:
    try:
        parameters = {k: v for k, v in locals().items() if k in Options.model_fields}
        if camera:
            calibration = json.loads(camera)
            if not isinstance(calibration, dict) or not set(calibration) <= {
                "intrinsics",
                "distortion",
            }:
                raise ValueError("invalid camera")
            parameters.update(calibration)
        options = Options(**parameters)

        def read(f):
            data = f.file.read(prep.MAX_BYTES + 1)
            if len(data) > prep.MAX_BYTES:
                raise HTTPException(413, "file_limit")
            return data

        return engine.analyze(
            read(photo), read(second) if second else None, **options.model_dump()
        )
    except ValueError as exc:
        raise HTTPException(422, "invalid_image_or_parameters") from exc
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(503, "model_unavailable") from exc


class Correction(BaseModel):
    profile: Profile
    level: Level
    nominal_capacity_ml: Capacity | None = None


@app.post("/v1/recalculate")
def correct(body: Correction) -> Result:
    from .engine import recalculate

    result = recalculate(body.profile, body.level, body.nominal_capacity_ml)
    result.model_version = engine.version
    return result
