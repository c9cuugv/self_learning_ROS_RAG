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

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from api.routes import router


# Load .env
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

# API key for authentication — set in .env or auto-generated on first run
API_KEY = os.environ.get("API_KEY", "")
if not API_KEY:
    API_KEY = secrets.token_urlsafe(32)
    print(f"\n⚠️  No API_KEY set in .env — generated a temporary one:")
    print(f"   API_KEY={API_KEY}")
    print(f"   Add this to your .env file to persist it.\n")


app = FastAPI(
    title="Self-Learning Spatial Reasoning API",
    description="REST API for predictions, performance tracking, and training runs — backed by Supabase.",
    version="1.0.0",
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
