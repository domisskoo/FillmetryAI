"""One inference slot by default, including request parsing and rendering."""

import asyncio
import hmac
import json
import logging
import os
import secrets
import threading
import time
from collections import deque

import cv2 as cv
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .engine import Capacity, Engine, Level, Options, Profile, Result, models, prep

app = FastAPI()
engine = Engine()
slots = asyncio.Semaphore(int(os.getenv("MAX_INFLIGHT", "1")))
log = logging.getLogger("uvicorn.error")


# Per-process, intentionally independent from the client-facing API key.
SIGNING_KEY = secrets.token_bytes(32)
requests = deque()
workers = threading.BoundedSemaphore(int(os.getenv("MAX_INFLIGHT", "1")))


def require_review() -> bool:
    """Server policy is independent of request parameters."""
    return os.getenv("REQUIRE_REVIEW", "0") != "0"


def sign(profile: Profile) -> str:
    return hmac.digest(SIGNING_KEY, profile.model_dump_json().encode(), "sha256").hex()


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"error": "invalid_parameters"}, 422)


@app.middleware("http")
async def limits(request: Request, call_next):
    key = os.getenv("API_KEY", "")
    if request.url.path not in ("/health", "/ready"):
        if not key and os.getenv("ENV") != "local":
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
    now = time.monotonic()
    while requests and requests[0] < now - 60:
        requests.popleft()
    if len(requests) >= int(os.getenv("RATE_PER_MINUTE", "60")):
        return JSONResponse({"error": "rate_limit"}, 429, headers={"Retry-After": "60"})
    if slots.locked():
        return JSONResponse({"error": "busy"}, 429)
    requests.append(now)
    await slots.acquire()
    start = time.monotonic()
    try:
        async with asyncio.timeout(float(os.getenv("REQUEST_TIMEOUT", "30"))):
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    return JSONResponse({"error": "body_limit"}, 413)
                body.extend(chunk)
            if len(body) != int(length):
                return JSONResponse({"error": "length_mismatch"}, 400)
            request._body = bytes(body)
            del body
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
    except TimeoutError:
        return JSONResponse({"error": "timeout"}, 504)
    finally:
        slots.release()


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/ready")
def ready():
    if os.getenv("ENV") != "local" and not os.getenv("API_KEY"):
        raise HTTPException(503, "key_missing")
    try:
        engine.ready()
    except Exception as exc:
        raise HTTPException(503, "model_unavailable") from exc
    return {"ready": True}


@app.get("/v1/model-info")
def info():
    return {
        "version": engine.version,
        "sha256": engine.digest,
        "provider": "CPUExecutionProvider",
        "classes": models.CLASSES if engine.path else ["bottle_box"],
        "interval_calibrated": False,
        "require_review": require_review(),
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
    full: float | None = Form(None),
    min_reliability: float = Form(0.42),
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

        # A timed-out HTTP request must not release a still-running native inference slot.
        if not workers.acquire(blocking=False):
            raise HTTPException(429, "busy")
        try:
            result = engine.analyze(
                read(photo),
                read(second) if second else None,
                require_review=require_review(),
                **options.model_dump(),
            )
        finally:
            workers.release()
        if result.profile:
            result.profile_signature = sign(result.profile)
        return result
    except (ValueError, cv.error, RecursionError) as exc:
        raise HTTPException(422, "invalid_image_or_parameters") from exc
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(503, "model_unavailable") from exc


class Correction(BaseModel):
    profile_signature: str | None = None
    profile: Profile
    level: Level
    nominal_capacity_ml: Capacity | None = None


@app.post("/v1/recalculate")
def correct(body: Correction) -> Result:
    from .engine import recalculate

    result = recalculate(body.profile, body.level, body.nominal_capacity_ml)
    if body.profile_signature is not None:
        if not secrets.compare_digest(
            sign(body.profile).encode(), body.profile_signature.encode()
        ):
            raise HTTPException(422, "invalid_or_expired_profile")
        result.model_version = body.profile.origin
        result.provenance = "verified_profile"
        result.profile_signature = body.profile_signature
        result.warnings.extend(body.profile.assumptions)
    else:
        result.provenance = "client_profile"
        result.warnings.append("unverified_client_profile")
    result.status = "manual_review_required"
    result.manual_review_required = True
    result.warnings.append("manual_level")
    return result
