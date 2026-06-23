"""Google Sheets integration via OAuth 2.0 web-based flow."""

from __future__ import annotations

import logging
import os
import secrets
from typing import Optional

_logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
]

# Keyed by the random `state` string sent to Google.
# Each value is the Flow object waiting for the code exchange.
_pending_flows: dict[str, object] = {}


class GoogleSheetsConnector:
    """Wraps the Sheets and Drive APIs behind simple, testable methods.

    Auth is handled via a web-based OAuth popup (no blocking browser calls):
      1. get_auth_url()  → returns the Google sign-in URL
      2. exchange_code() → completes the exchange, saves the token, returns
                           a ready GoogleSheetsConnector

    __init__ is only called when a saved token_file already exists.
    """

    def __init__(self, credentials_file: str, token_file: str) -> None:
        """Load connector from an existing saved token.  Does not trigger any OAuth flow."""
        if not os.path.exists(token_file):
            raise FileNotFoundError(f"Token file not found: {token_file}")

        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials.from_authorized_user_file(token_file, SCOPES)
        if not creds.valid:
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                raise ValueError("Stored credentials are expired and cannot be refreshed.")

        self._sheets = build("sheets", "v4", credentials=creds)
        self._drive = build("drive", "v3", credentials=creds)

    # ------------------------------------------------------------------
    # OAuth helpers
    # ------------------------------------------------------------------

    @staticmethod
    def get_auth_url(credentials_file: str, redirect_uri: str) -> str:
        """Generate a Google authorization URL and stash the flow for later exchange.

        Returns the URL the user's browser should be sent to.
        """
        from google_auth_oauthlib.flow import Flow

        flow = Flow.from_client_secrets_file(
            credentials_file,
            scopes=SCOPES,
            redirect_uri=redirect_uri,
        )
        state = secrets.token_urlsafe(24)
        _pending_flows[state] = flow

        auth_url, _ = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            state=state,
            prompt="consent",
        )
        return auth_url

    @staticmethod
    def exchange_code(
        code: str,
        state: str,
        credentials_file: str,
        token_file: str,
    ) -> "GoogleSheetsConnector":
        """Complete the OAuth code exchange, save the token, return a ready connector."""
        flow = _pending_flows.pop(state, None)
        if flow is None:
            raise ValueError(f"Unknown or expired OAuth state: {state!r}")

        from googleapiclient.discovery import build

        flow.fetch_token(code=code)  # type: ignore[attr-defined]
        creds = flow.credentials  # type: ignore[attr-defined]

        with open(token_file, "w") as fh:
            fh.write(creds.to_json())

        connector = GoogleSheetsConnector.__new__(GoogleSheetsConnector)
        connector._sheets = build("sheets", "v4", credentials=creds)
        connector._drive = build("drive", "v3", credentials=creds)
        return connector

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_sheets(self) -> list[dict]:
        """Return up to 20 Google Sheets the authorised user can see."""
        try:
            result = (
                self._drive.files()
                .list(
                    q="mimeType='application/vnd.google-apps.spreadsheet'",
                    pageSize=20,
                    fields="files(id, name)",
                )
                .execute()
            )
            return [
                {"id": f["id"], "name": f["name"]}
                for f in result.get("files", [])
            ]
        except Exception as exc:
            _logger.warning("Drive API list failed: %s", exc)
            return []

    def get_sheet_headers(
        self, spreadsheet_id: str, sheet_name: str = "Sheet1"
    ) -> list[str]:
        """Read the first row of the named tab; return as a list of strings."""
        result = (
            self._sheets.spreadsheets()
            .values()
            .get(spreadsheetId=spreadsheet_id, range=f"'{sheet_name}'!1:1")
            .execute()
        )
        rows = result.get("values", [])
        return [str(v) for v in rows[0]] if rows else []

    def append_rows(
        self,
        spreadsheet_id: str,
        rows: list[list],
        sheet_name: str = "Sheet1",
    ) -> int:
        """Append rows to the sheet; returns the number of rows written."""
        result = (
            self._sheets.spreadsheets()
            .values()
            .append(
                spreadsheetId=spreadsheet_id,
                range=f"'{sheet_name}'!A1",
                valueInputOption="USER_ENTERED",
                body={"values": rows},
            )
            .execute()
        )
        return result.get("updates", {}).get("updatedRows", len(rows))

    def ensure_headers(
        self,
        spreadsheet_id: str,
        headers: list[str],
        sheet_name: str = "Sheet1",
    ) -> None:
        """Write headers if the sheet is empty; log a warning if they differ."""
        existing = self.get_sheet_headers(spreadsheet_id, sheet_name)
        if not existing:
            self.append_rows(spreadsheet_id, [headers], sheet_name)
        elif existing != headers:
            _logger.warning(
                "Sheet %s!%s has different headers — not overwriting. "
                "Existing: %s  Expected: %s",
                spreadsheet_id,
                sheet_name,
                existing,
                headers,
            )
