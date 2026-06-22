"""
Klever API entrypoint.

Run with:  ANTHROPIC_API_KEY=sk-... uvicorn api.main:app --reload
Open:      http://localhost:8000
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from storage.db import create_tables

_STATIC_DIR = Path(__file__).parent.parent / "static"
_UPLOADS_DIR = Path("uploads")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    create_tables()
    _UPLOADS_DIR.mkdir(exist_ok=True)
    app.state.concurrency_limit = int(os.environ.get("KLEVER_CONCURRENCY_LIMIT", "10"))
    yield


app = FastAPI(
    title="Klever",
    description="AI agent that builds specialised AI agents for businesses.",
    version="0.1.0",
    lifespan=lifespan,
)

# API routes first so they take precedence over static mounts.
app.include_router(router, prefix="/api/v1")

# Serve JS/CSS assets.
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the single-page chat UI."""
    return FileResponse(str(_STATIC_DIR / "index.html"))
