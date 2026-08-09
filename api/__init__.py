"""
Spatial Reasoning API — FastAPI Application.

Run with:
    uvicorn api:app --reload --port 8000

Security:
    All endpoints (except /api/health) require an API key.
    Pass it via the X-API-Key header.
"""

import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.routes import router
from api import inference as inference_module

# Load .env (python-dotenv is optional; degrade to a no-op when absent so the
# app stays importable without the dotenv extra).
try:  # pragma: no cover - trivial import shim
    from dotenv import load_dotenv
except Exception:  # ImportError or any load failure
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

# API key for authentication — set in .env or auto-generated on first run
API_KEY = os.environ.get("API_KEY", "")
if not API_KEY:
    API_KEY = secrets.token_urlsafe(32)
    print(f"\n⚠️  No API_KEY set in .env — generated a temporary one:")
    print(f"   API_KEY={API_KEY}")
    print(f"   Add this to your .env file to persist it.\n")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Load the grounded model once at startup when ``MODEL_DIR`` is configured.

    The model is loaded exactly once and reused for all requests (R8.1). If
    ``MODEL_DIR`` is set but the model cannot be loaded, the error propagates
    so the service fails to start rather than serving un-backed predictions
    (R8.2). When ``MODEL_DIR`` is unset the service stays unconfigured and
    ``/api/predict`` responds 503 until a model is provided.
    """
    model_dir = os.environ.get("MODEL_DIR", "")
    if model_dir and inference_module.get_inference_service() is None:
        # Propagates ModelUnavailableError on failure (fail-to-start).
        inference_module.configure_inference_service(model_dir)
    yield


app = FastAPI(
    title="Self-Learning Spatial Reasoning API",
    description="REST API for predictions, performance tracking, and training runs — backed by Supabase.",
    version="1.0.0",
    lifespan=_lifespan,
)

# CORS: only allow localhost by default — add your frontend domain if needed
ALLOWED_ORIGINS = os.environ.get(
    "CORS_ORIGINS", "http://localhost:3000,http://localhost:8000,http://127.0.0.1:8000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    """
    Require X-API-Key header on all routes except /api/health and /docs.
    """
    public_paths = {"/api/health", "/docs", "/openapi.json", "/redoc"}
    if request.url.path not in public_paths:
        key = request.headers.get("X-API-Key")
        if key != API_KEY:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

    response = await call_next(request)
    return response


app.include_router(router)
