"""Tests for Google Sheets connector and API endpoints.

All Google API calls are mocked — no real network requests are made.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.sheets_connector import GoogleSheetsConnector
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Project, RunHistory, Spec

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

_MINIMAL_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "extract_fill",
    "problem_summary": "Extract invoice data",
    "inputs": [{"name": "invoice", "file_type": "application/pdf", "description": "Invoice"}],
    "outputs": [{"name": "data", "file_type": "application/json", "description": "Data"}],
    "decision_logic": ["Extract vendor", "Extract amount"],
    "tools_required": [],
    "edge_cases": [],
    "success_criteria": ["Fields extracted"],
    "test_cases": [],
    "expected_output_fields": ["vendor_name", "total_amount"],
}

_MINIMAL_AGENT_CONFIG = {
    "system_prompt": "You are an extraction agent.",
    "tools": [],
    "few_shot_examples": [],
    "metadata": {"template_id": "extract_fill"},
}


@pytest.fixture()
def test_db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def test_client(test_db_session):
    def override():
        yield test_db_session

    app.dependency_overrides[get_db] = override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture()
def mock_connector():
    """A fully-mocked GoogleSheetsConnector (no real API calls)."""
    connector = GoogleSheetsConnector.__new__(GoogleSheetsConnector)
    connector._sheets = MagicMock()
    connector._drive = MagicMock()
    return connector


def _setup_project_with_agent(client, session):
    """Create a minimal project + spec + agent; return project_id."""
    proj = client.post("/api/v1/projects", json={"name": "Test"}).json()
    pid = proj["id"]
    spec = Spec(project_id=pid, spec_data=_MINIMAL_SPEC_DATA, version=1)
    session.add(spec)
    session.flush()
    agent = GeneratedAgent(
        project_id=pid,
        spec_id=spec.id,
        template_id="extract_fill",
        agent_config=_MINIMAL_AGENT_CONFIG,
    )
    session.add(agent)
    session.commit()
    return pid


# ---------------------------------------------------------------------------
# GoogleSheetsConnector unit tests (bypass __init__ via __new__)
# ---------------------------------------------------------------------------


class TestConnectorListSheets:
    def test_returns_correct_format(self, mock_connector):
        mock_connector._drive.files().list().execute.return_value = {
            "files": [
                {"id": "abc123", "name": "My Sheet"},
                {"id": "xyz789", "name": "Another Sheet"},
            ]
        }
        result = mock_connector.list_sheets()
        assert result == [
            {"id": "abc123", "name": "My Sheet"},
            {"id": "xyz789", "name": "Another Sheet"},
        ]

    def test_returns_empty_list_on_api_error(self, mock_connector):
        mock_connector._drive.files().list().execute.side_effect = Exception("API error")
        result = mock_connector.list_sheets()
        assert result == []


class TestConnectorAppendRows:
    def test_calls_api_with_correct_params_and_returns_count(self, mock_connector):
        mock_connector._sheets.spreadsheets().values().append().execute.return_value = {
            "updates": {"updatedRows": 3}
        }
        rows = [["A", "B"], ["1", "2"], ["3", "4"]]
        count = mock_connector.append_rows("sheet-id-1", rows, "Sheet1")

        assert count == 3
        mock_connector._sheets.spreadsheets().values().append.assert_called_with(
            spreadsheetId="sheet-id-1",
            range="'Sheet1'!A1",
            valueInputOption="USER_ENTERED",
            body={"values": rows},
        )

    def test_sheet_name_with_spaces_is_quoted_in_range(self, mock_connector):
        mock_connector._sheets.spreadsheets().values().append().execute.return_value = {
            "updates": {"updatedRows": 1}
        }
        mock_connector.append_rows("sid", [["val"]], "Sheet Name With Spaces")
        mock_connector._sheets.spreadsheets().values().append.assert_called_with(
            spreadsheetId="sid",
            range="'Sheet Name With Spaces'!A1",
            valueInputOption="USER_ENTERED",
            body={"values": [["val"]]},
        )

    def test_sheet_name_with_parentheses_is_quoted_in_range(self, mock_connector):
        mock_connector._sheets.spreadsheets().values().append().execute.return_value = {
            "updates": {"updatedRows": 1}
        }
        mock_connector.append_rows("sid", [["val"]], "Results (2024)")
        mock_connector._sheets.spreadsheets().values().append.assert_called_with(
            spreadsheetId="sid",
            range="'Results (2024)'!A1",
            valueInputOption="USER_ENTERED",
            body={"values": [["val"]]},
        )

    def test_falls_back_to_len_rows_if_updatedRows_missing(self, mock_connector):
        mock_connector._sheets.spreadsheets().values().append().execute.return_value = {}
        rows = [["x"], ["y"]]
        count = mock_connector.append_rows("sid", rows)
        assert count == 2


class TestConnectorEnsureHeaders:
    def test_writes_headers_to_empty_sheet(self, mock_connector):
        mock_connector.get_sheet_headers = MagicMock(return_value=[])
        mock_connector.append_rows = MagicMock(return_value=1)

        mock_connector.ensure_headers("sid", ["Name", "Amount"])

        mock_connector.append_rows.assert_called_once_with(
            "sid", [["Name", "Amount"]], "Sheet1"
        )

    def test_skips_write_when_headers_already_match(self, mock_connector):
        mock_connector.get_sheet_headers = MagicMock(return_value=["Name", "Amount"])
        mock_connector.append_rows = MagicMock()

        mock_connector.ensure_headers("sid", ["Name", "Amount"])

        mock_connector.append_rows.assert_not_called()

    def test_logs_warning_but_does_not_overwrite_on_mismatch(self, mock_connector):
        mock_connector.get_sheet_headers = MagicMock(return_value=["OldCol"])
        mock_connector.append_rows = MagicMock()

        mock_connector.ensure_headers("sid", ["NewCol"])

        mock_connector.append_rows.assert_not_called()


# ---------------------------------------------------------------------------
# GET /sheets/list — route tests
# ---------------------------------------------------------------------------


class TestListSheetsRoute:
    def test_returns_503_when_connector_is_none(self, test_client):
        prev = test_client.app.state.sheets_connector
        test_client.app.state.sheets_connector = None
        try:
            resp = test_client.get("/api/v1/sheets/list")
            assert resp.status_code == 503
        finally:
            test_client.app.state.sheets_connector = prev

    def test_returns_sheet_list_when_connector_available(self, test_client, mock_connector):
        mock_connector._drive.files().list().execute.return_value = {
            "files": [{"id": "id1", "name": "Sales Data"}]
        }
        test_client.app.state.sheets_connector = mock_connector
        try:
            resp = test_client.get("/api/v1/sheets/list")
            assert resp.status_code == 200
            assert resp.json() == [{"id": "id1", "name": "Sales Data"}]
        finally:
            test_client.app.state.sheets_connector = None


# ---------------------------------------------------------------------------
# GET /sheets/status — connection check
# ---------------------------------------------------------------------------


class TestSheetsStatus:
    def test_returns_false_when_connector_is_none(self, test_client):
        prev = test_client.app.state.sheets_connector
        test_client.app.state.sheets_connector = None
        try:
            resp = test_client.get("/api/v1/sheets/status")
            assert resp.status_code == 200
            assert resp.json() == {"connected": False}
        finally:
            test_client.app.state.sheets_connector = prev

    def test_returns_true_when_connector_is_set(self, test_client, mock_connector):
        test_client.app.state.sheets_connector = mock_connector
        try:
            resp = test_client.get("/api/v1/sheets/status")
            assert resp.status_code == 200
            assert resp.json() == {"connected": True}
        finally:
            test_client.app.state.sheets_connector = None


# ---------------------------------------------------------------------------
# OAuth flow routes: GET /sheets/auth and GET /sheets/callback
# ---------------------------------------------------------------------------


class TestOAuthFlow:
    def test_get_auth_url_static_method_returns_google_url(self):
        """get_auth_url returns a URL containing accounts.google.com."""
        mock_flow = MagicMock()
        mock_flow.authorization_url.return_value = (
            "https://accounts.google.com/o/oauth2/auth?scope=test",
            "state-token",
        )
        with patch("google_auth_oauthlib.flow.Flow.from_client_secrets_file", return_value=mock_flow), \
             patch("core.sheets_connector.secrets.token_urlsafe", return_value="test-state"):
            url = GoogleSheetsConnector.get_auth_url("creds.json", "http://localhost/callback")

        assert "accounts.google.com" in url

    def test_exchange_code_valid_state_returns_connector(self, mock_connector):
        """exchange_code with a known state returns a GoogleSheetsConnector."""
        from core.sheets_connector import _pending_flows

        mock_flow = MagicMock()
        mock_flow.credentials.to_json.return_value = '{"token": "fake"}'
        _pending_flows["good-state"] = mock_flow

        with patch("googleapiclient.discovery.build", return_value=MagicMock()), \
             patch("builtins.open", MagicMock()):
            connector = GoogleSheetsConnector.exchange_code(
                code="auth-code",
                state="good-state",
                credentials_file="creds.json",
                token_file="token.json",
            )

        assert isinstance(connector, GoogleSheetsConnector)
        mock_flow.fetch_token.assert_called_once_with(code="auth-code")
        assert "good-state" not in _pending_flows

    def test_exchange_code_invalid_state_raises_value_error(self):
        """exchange_code with an unknown state raises ValueError."""
        with pytest.raises(ValueError, match="Unknown or expired"):
            GoogleSheetsConnector.exchange_code(
                code="x", state="no-such-state",
                credentials_file="c.json", token_file="t.json",
            )

    def test_get_sheets_auth_redirects_to_google(self, test_client, tmp_path):
        """GET /sheets/auth returns a redirect to a Google OAuth URL."""
        creds = tmp_path / "creds.json"
        creds.write_text("{}")
        test_client.app.state.google_credentials_file = str(creds)

        with patch(
            "api.routes.GoogleSheetsConnector.get_auth_url",
            return_value="https://accounts.google.com/o/oauth2/auth?test=1",
        ):
            resp = test_client.get("/api/v1/sheets/auth", follow_redirects=False)

        assert resp.status_code == 307
        assert "accounts.google.com" in resp.headers["location"]

    def test_get_sheets_callback_valid_saves_connector_and_returns_html(
        self, test_client, mock_connector
    ):
        """GET /sheets/callback with valid code+state sets app.state and returns success HTML."""
        with patch(
            "api.routes.GoogleSheetsConnector.exchange_code",
            return_value=mock_connector,
        ):
            resp = test_client.get(
                "/api/v1/sheets/callback?code=mycode&state=mystate"
            )

        assert resp.status_code == 200
        assert "connected successfully" in resp.text
        assert test_client.app.state.sheets_connector is mock_connector
        # Cleanup
        test_client.app.state.sheets_connector = None

    def test_get_sheets_callback_invalid_state_returns_400(self, test_client):
        """GET /sheets/callback with unknown state returns 400."""
        with patch(
            "api.routes.GoogleSheetsConnector.exchange_code",
            side_effect=ValueError("Unknown or expired OAuth state"),
        ):
            resp = test_client.get(
                "/api/v1/sheets/callback?code=bad&state=invalid"
            )

        assert resp.status_code == 400

    def test_get_sheets_callback_missing_code_returns_400(self, test_client):
        """GET /sheets/callback with no code parameter returns 400."""
        resp = test_client.get("/api/v1/sheets/callback?state=something")
        assert resp.status_code == 400

    def test_get_sheets_callback_google_error_returns_400(self, test_client):
        """GET /sheets/callback when Google sends error= returns 400."""
        resp = test_client.get(
            "/api/v1/sheets/callback?error=access_denied&state=s"
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# POST /projects/{id}/run/sheets — route tests
# ---------------------------------------------------------------------------

_FAKE_PDF = b"%PDF-1.4 fake content for testing"


class TestRunSheetsRoute:
    def test_returns_503_when_not_configured(self, test_client, test_db_session):
        pid = _setup_project_with_agent(test_client, test_db_session)
        prev = test_client.app.state.sheets_connector
        test_client.app.state.sheets_connector = None
        try:
            resp = test_client.post(
                f"/api/v1/projects/{pid}/run/sheets",
                data={"spreadsheet_id": "abc"},
                files=[("files", ("test.pdf", _FAKE_PDF, "application/pdf"))],
            )
            assert resp.status_code == 503
        finally:
            test_client.app.state.sheets_connector = prev

    def test_returns_400_when_no_agent_built(self, test_client, test_db_session, mock_connector):
        proj = test_client.post("/api/v1/projects", json={"name": "Empty"}).json()
        test_client.app.state.sheets_connector = mock_connector
        try:
            resp = test_client.post(
                f"/api/v1/projects/{proj['id']}/run/sheets",
                data={"spreadsheet_id": "abc"},
                files=[("files", ("test.pdf", _FAKE_PDF, "application/pdf"))],
            )
            assert resp.status_code == 400
            assert "agent" in resp.json()["detail"].lower()
        finally:
            test_client.app.state.sheets_connector = None

    def test_writes_rows_and_saves_run_history(self, test_client, test_db_session, mock_connector):
        pid = _setup_project_with_agent(test_client, test_db_session)

        # Mock the sandbox so we don't need a real AI call
        from core.sandbox import FileResult

        fake_result = FileResult(
            filename="invoice.pdf",
            status="ok",
            extracted_fields={"vendor_name": "Acme", "total_amount": "100"},
            review_flag="OK",
            raw_response='{"vendor_name":"Acme","total_amount":"100"}',
        )

        mock_connector.ensure_headers = MagicMock()
        mock_connector.append_rows = MagicMock(return_value=1)
        test_client.app.state.sheets_connector = mock_connector

        async def _fake_run(config, paths, spec, **kw):
            yield fake_result

        try:
            with patch("api.routes.Sandbox") as MockSandbox:
                MockSandbox.return_value.run_on_files = _fake_run
                resp = test_client.post(
                    f"/api/v1/projects/{pid}/run/sheets",
                    data={"spreadsheet_id": "sheet-xyz", "sheet_name": "Results"},
                    files=[("files", ("invoice.pdf", _FAKE_PDF, "application/pdf"))],
                )
        finally:
            test_client.app.state.sheets_connector = None

        assert resp.status_code == 200
        data = resp.json()
        assert data["rows_written"] == 1
        assert data["spreadsheet_id"] == "sheet-xyz"
        assert data["sheet_name"] == "Results"
        assert data["ok_count"] == 1
        assert data["spreadsheet_url"] == "https://docs.google.com/spreadsheets/d/sheet-xyz"

        # Verify RunHistory was saved
        run = (
            test_db_session.query(RunHistory)
            .filter(RunHistory.project_id == pid)
            .first()
        )
        assert run is not None
        assert run.ok_count == 1
        assert run.file_count == 1

    def test_ensure_headers_called_before_append(self, test_client, test_db_session, mock_connector):
        """ensure_headers must be called before append_rows."""
        pid = _setup_project_with_agent(test_client, test_db_session)

        from core.sandbox import FileResult

        fake_result = FileResult(
            filename="f.pdf",
            status="ok",
            extracted_fields={"vendor_name": "Corp"},
            review_flag="OK",
            raw_response='{"vendor_name":"Corp"}',
        )
        call_order: list[str] = []
        mock_connector.ensure_headers = MagicMock(side_effect=lambda *a, **kw: call_order.append("ensure"))
        mock_connector.append_rows = MagicMock(side_effect=lambda *a, **kw: call_order.append("append") or 1)
        test_client.app.state.sheets_connector = mock_connector

        async def _fake_run(config, paths, spec, **kw):
            yield fake_result

        try:
            with patch("api.routes.Sandbox") as MockSandbox:
                MockSandbox.return_value.run_on_files = _fake_run
                test_client.post(
                    f"/api/v1/projects/{pid}/run/sheets",
                    data={"spreadsheet_id": "s1"},
                    files=[("files", ("f.pdf", _FAKE_PDF, "application/pdf"))],
                )
        finally:
            test_client.app.state.sheets_connector = None

        assert call_order == ["ensure", "append"]
