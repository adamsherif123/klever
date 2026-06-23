"""
Klever API entrypoint.

Run with:  ANTHROPIC_API_KEY=sk-... uvicorn api.main:app --reload
Open:      http://localhost:8000
"""

from __future__ import annotations

import logging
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
_logger = logging.getLogger(__name__)


def _init_sheets_connector(creds_file: str, token_file: str):
    """Load GoogleSheetsConnector from an existing token without triggering
    the browser OAuth flow.  Returns None if credentials are missing or invalid."""
    if not Path(creds_file).exists():
        _logger.info(
            "Google Sheets: credentials file '%s' not found; feature disabled.",
            creds_file,
        )
        return None
    if not Path(token_file).exists():
        _logger.info(
            "Google Sheets: not authorized yet. Open the app and click Connect Google Sheets."
        )
        return None
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        from core.sheets_connector import SCOPES, GoogleSheetsConnector

        creds = Credentials.from_authorized_user_file(token_file, SCOPES)
        if not creds.valid:
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                _logger.info(
                    "Google Sheets: token expired. POST /api/v1/sheets/auth to re-authorize."
                )
                return None

        connector = GoogleSheetsConnector.__new__(GoogleSheetsConnector)
        connector._sheets = build("sheets", "v4", credentials=creds)
        connector._drive = build("drive", "v3", credentials=creds)
        _logger.info("Google Sheets: ready")
        return connector
    except Exception as exc:
        _logger.warning(
            "Google Sheets: failed to load token (%s). POST /api/v1/sheets/auth to re-authorize.",
            exc,
        )
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    create_tables()
    _UPLOADS_DIR.mkdir(exist_ok=True)
    app.state.concurrency_limit = int(os.environ.get("KLEVER_CONCURRENCY_LIMIT", "10"))

    _creds_file = os.environ.get("GOOGLE_CREDENTIALS_FILE", "google_credentials.json")
    _token_file = os.environ.get("GOOGLE_TOKEN_FILE", "google_token.json")
    app.state.sheets_connector = _init_sheets_connector(_creds_file, _token_file)
    app.state.google_credentials_file = _creds_file
    app.state.google_token_file = _token_file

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
