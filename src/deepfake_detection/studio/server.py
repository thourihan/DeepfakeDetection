"""Small same-origin image adapter; the inference service owns all model work."""

from __future__ import annotations

import base64
import logging
import warnings
from contextlib import asynccontextmanager
from io import BytesIO
from ipaddress import ip_address
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from ..settings import load_config, select_models

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
logger = logging.getLogger(__name__)


def png_url(image) -> str:
    output = BytesIO()
    Image.fromarray(image).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode(
        "ascii"
    )


class Studio:
    """One service per requested model, loaded once; one analysis at a time."""

    def __init__(self, config, download_missing):
        self.config = config
        self.download_missing = download_missing
        self.services = {}
        self.lock = Lock()

    def analyze(self, content, models):
        from .. import InferenceResult, InferenceService
        from ..visualization import render_comparison

        if not self.lock.acquire(blocking=False):
            raise HTTPException(
                409, "An analysis is running. Try again when it finishes."
            )
        try:
            image = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    image = Image.open(BytesIO(content))
                    if image.format not in {"JPEG", "PNG", "WEBP"}:
                        image.close()
                        raise ValueError("Unsupported image format")
                    if image.width * image.height > MAX_IMAGE_PIXELS:
                        image.close()
                        raise ValueError("Image dimensions are too large")
                    image.load()
            except (
                OSError,
                ValueError,
                Image.DecompressionBombWarning,
                Image.DecompressionBombError,
            ) as error:
                if image is not None:
                    image.close()
                raise HTTPException(
                    400, "Use a valid JPEG, PNG or WebP image up to 20 megapixels."
                ) from error

            predictions = []
            devices = set()
            with image:
                for name in models:
                    try:
                        if name not in self.services:
                            self.services[name] = InferenceService(
                                self.config,
                                models=[name],
                                download_missing=self.download_missing,
                            )
                        service = self.services[name]
                        predictions.extend(service.predict(image).predictions)
                        devices.add(str(service.device))
                    except Exception as error:
                        logger.exception("Studio analysis failed for model %s", name)
                        raise HTTPException(
                            503,
                            f"Model '{name}' could not run. Check the server log and configured weights.",
                        ) from error
            result = InferenceResult(tuple(predictions))
            return {
                "id": uuid4().hex,
                **result.to_dict(),
                "effective_device": ", ".join(sorted(devices)),
                "predictions": [
                    {**prediction.to_dict(), "overlay": png_url(prediction.overlay)}
                    for prediction in predictions
                ],
                "comparison": png_url(render_comparison(result)),
            }
        finally:
            self.lock.release()


def create_app(config_path=None, *, download_missing=False, allowed_hosts=()):
    """Build a studio app; model initialization waits until the first analysis."""
    studio = Studio(load_config(config_path), download_missing)
    hosts = {"localhost", "127.0.0.1", "::1"}
    if isinstance(allowed_hosts, str):
        raise ValueError(
            "allowed_hosts must be a sequence of hostnames or IP addresses"
        )
    for host in allowed_hosts:
        if not host or any(char in host for char in "*/?#@\\ \t\r\n"):
            raise ValueError(
                "Allowed hosts must be exact hostnames or IP addresses, without a port"
            )
        if ":" in host:
            try:
                ip_address(host)
            except ValueError as error:
                raise ValueError("Allowed hosts must not include a port") from error
        hosts.add(host.lower().rstrip("."))

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            studio.services.clear()

    app = FastAPI(
        title="Deepfake Detection Studio",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        try:
            hostname = (request.url.hostname or "").lower().rstrip(".")
        except ValueError:
            hostname = ""
        if hostname not in hosts:
            return JSONResponse(
                {"detail": "This host is not allowed."}, status_code=400
            )
        if request.method == "POST":
            origin = request.headers.get("origin")
            expected = f"{request.url.scheme}://{request.headers.get('host', '')}"
            if (
                request.headers.get("x-studio-request") != "1"
                or (origin is not None and origin != expected)
                or request.headers.get("sec-fetch-site", "same-origin")
                not in {"same-origin", "none"}
            ):
                return JSONResponse(
                    {"detail": "Use the studio from the same address."},
                    status_code=403,
                )
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/models")
    def models():
        return {
            "models": [
                {"name": name, "display_name": model.display_name}
                for name, model in studio.config.models.items()
            ],
            "selection": studio.config.selection,
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        }

    @app.post("/api/analyze")
    async def analyze(request: Request):
        try:
            names = select_models(
                request.query_params.getlist("model"), studio.config.models
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        content_type = request.headers.get("content-type", "").split(";")[0]
        if content_type not in {
            "image/jpeg",
            "image/png",
            "image/webp",
            "application/octet-stream",
        }:
            raise HTTPException(415, "Upload a JPEG, PNG or WebP image.")
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "The image must be 10 MB or smaller.")
            content.extend(chunk)
        return await run_in_threadpool(studio.analyze, bytes(content), names)

    app.mount(
        "/",
        StaticFiles(directory=Path(__file__).with_name("static"), html=True),
        name="studio",
    )
    return app
