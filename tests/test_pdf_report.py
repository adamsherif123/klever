"""Tests for core/pdf_report.py and the /run/pdf + /runs/{id}/pdf routes."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from unittest.mock import patch

import pdfplumber
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.pdf_report import _display_title, _safe_text, build_report
from core.sandbox import FileResult, FLAG_ERROR, FLAG_MISSING, FLAG_OK
from core.spec_schema import AgentSpec, IOSpec
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Project, RunHistory, Spec
from templates.base import AgentConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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
    def _override():
        try:
            yield test_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _spec(fields: list[str] | None = None) -> AgentSpec:
    return AgentSpec(
        task_type="extract_fill",
        problem_summary="Extract invoice fields from PDF invoices",
        inputs=[IOSpec(name="invoice", file_type="application/pdf", description="Invoice")],
        outputs=[IOSpec(name="data", file_type="application/json", description="Fields")],
        decision_logic=["Extract all fields"],
        expected_output_fields=fields or [],
    )


def _ok_result(filename: str, fields: dict) -> FileResult:
    return FileResult(
        filename=filename,
        status="ok",
        extracted_fields=fields,
        review_flag=FLAG_OK,
        error_message=None,
        raw_response=json.dumps(fields),
    )


def _review_result(filename: str, fields: dict) -> FileResult:
    return FileResult(
        filename=filename,
        status="review_missing_fields",
        extracted_fields=fields,
        review_flag=FLAG_MISSING,
        error_message=None,
        raw_response=json.dumps(fields),
    )


def _error_result(filename: str, msg: str) -> FileResult:
    return FileResult(
        filename=filename,
        status="error",
        extracted_fields={},
        review_flag=FLAG_ERROR,
        error_message=msg,
        raw_response="",
    )


def _meta(ok: int = 1, review: int = 0, error: int = 0) -> dict:
    total = ok + review + error
    return {
        "agent_name": "Invoice Extractor",
        "run_date": "2026-06-21 10:00 UTC",
        "ok": ok,
        "review": review,
        "error": error,
        "total": total,
    }


def _extract_text(pdf_bytes: bytes) -> str:
    """Extract all text from a PDF bytes object using pdfplumber."""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _setup_project_with_agent(test_client, test_db_session, fields=None) -> str:
    """Create a project, inject a Spec and GeneratedAgent, return project_id."""
    proj = test_client.post("/api/v1/projects", json={"name": "Test"}).json()
    project_id = proj["id"]
    spec = _spec(fields)
    spec_row = Spec(project_id=project_id, spec_data=spec.model_dump(), version=1)
    test_db_session.add(spec_row)
    test_db_session.flush()
    config = AgentConfig(
        system_prompt="You are an extraction agent.",
        tools=[],
        few_shot_examples=[],
        metadata={"template_id": "extract_fill"},
    )
    agent_row = GeneratedAgent(
        project_id=project_id,
        spec_id=spec_row.id,
        template_id="extract_fill",
        agent_config=config.model_dump(),
    )
    test_db_session.add(agent_row)
    test_db_session.commit()
    return project_id


def _make_async_gen(results):
    async def _agen(*args, **kwargs):
        for r in results:
            yield r
    return _agen


# ---------------------------------------------------------------------------
# Unit tests: _safe_text
# ---------------------------------------------------------------------------


class TestSafeText:
    def test_ascii_unchanged(self):
        assert _safe_text("hello world") == "hello world"

    def test_pound_sign_preserved(self):
        assert _safe_text("£2,650.00") == "£2,650.00"

    def test_accented_latin_preserved(self):
        assert _safe_text("José García") == "José García"

    def test_em_dash_replaced_not_raised(self):
        result = _safe_text("Jan—Feb")
        assert isinstance(result, str)
        assert "—" not in result  # replaced, not raised

    def test_smart_quote_replaced_not_raised(self):
        result = _safe_text("“hello”")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Unit tests: _display_title
# ---------------------------------------------------------------------------


class TestDisplayTitle:
    def test_strips_extension(self):
        assert _display_title("invoice_001.pdf") == "invoice_001"

    def test_uuid_stem_falls_back_to_full_filename(self):
        uuid_name = "3f6c8a2b-1234-5678-abcd-ef1234567890.pdf"
        assert _display_title(uuid_name) == uuid_name

    def test_no_extension_unchanged(self):
        assert _display_title("meeting_notes") == "meeting_notes"


# ---------------------------------------------------------------------------
# Unit tests: build_report
# ---------------------------------------------------------------------------


class TestBuildReport:
    def test_returns_bytes_starting_with_pdf_magic(self):
        pdf = build_report([], _spec(), _meta(ok=0))
        assert isinstance(pdf, bytes)
        assert pdf.startswith(b"%PDF")

    def test_empty_results_returns_valid_pdf(self):
        pdf = build_report([], _spec(), _meta(ok=0))
        text = _extract_text(pdf)
        assert "No files processed" in text

    def test_summary_block_agent_name_present(self):
        pdf = build_report([_ok_result("inv.pdf", {"total": "100"})], _spec(), _meta())
        text = _extract_text(pdf)
        assert "Invoice Extractor" in text

    def test_summary_counts_present(self):
        results = [
            _ok_result("a.pdf", {"total": "100"}),
            _review_result("b.pdf", {}),
            _error_result("c.pdf", "parse failed"),
        ]
        pdf = build_report(results, _spec(), _meta(ok=1, review=1, error=1))
        text = _extract_text(pdf)
        assert "1 OK" in text
        assert "1 review" in text
        assert "1 error" in text

    def test_file_display_title_in_pdf(self):
        pdf = build_report(
            [_ok_result("contract_jan.pdf", {"vendor": "Acme"})],
            _spec(),
            _meta(),
        )
        text = _extract_text(pdf)
        assert "contract_jan" in text

    def test_ok_result_field_labels_appear(self):
        fields = ["invoice_number", "invoice_date", "total_amount_due"]
        result = _ok_result("inv.pdf", {
            "invoice_number": "INV-001",
            "invoice_date": "2026-01-01",
            "total_amount_due": "£500",
        })
        pdf = build_report([result], _spec(fields), _meta())
        text = _extract_text(pdf)
        assert "Invoice Number" in text
        assert "Invoice Date" in text
        assert "Total Amount Due" in text

    def test_error_result_shows_error_message(self):
        result = _error_result("bad.pdf", "Could not parse PDF — file is corrupted")
        pdf = build_report([result], _spec(), _meta(ok=0, error=1))
        text = _extract_text(pdf)
        assert "Could not parse PDF" in text

    def test_review_result_shows_review_flag(self):
        result = _review_result("partial.pdf", {"vendor": "Acme"})
        pdf = build_report([result], _spec(), _meta(ok=0, review=1))
        text = _extract_text(pdf)
        assert FLAG_MISSING in text

    def test_field_order_matches_collect_field_keys(self):
        """Labels in the PDF must appear in the same order as _collect_field_keys."""
        from api.routes import _collect_field_keys, _to_field_header

        fields = ["invoice_number", "invoice_date", "subtotal", "vat", "total_amount_due"]
        result = _ok_result("inv.pdf", {k: f"val_{k}" for k in fields})
        spec = _spec(fields)

        pdf = build_report([result], spec, _meta())
        text = _extract_text(pdf)

        expected_keys = _collect_field_keys([result], preferred_order=fields)
        positions = [text.find(_to_field_header(k)) for k in expected_keys]
        assert all(p >= 0 for p in positions), "All labels must appear in PDF"
        assert positions == sorted(positions), "Label order must match _collect_field_keys order"

    def test_unicode_safety_no_raise(self):
        result = _ok_result(
            "supplier_report.pdf",
            {
                "supplier": "Martínez & Co",   # accented name in latin-1 range
                "total": "£2,650.00",           # £ sign
                "notes": "See section 3—details",  # em-dash (non-latin-1)
            },
        )
        pdf = build_report([result], _spec(), _meta())
        assert pdf.startswith(b"%PDF")
        text = _extract_text(pdf)
        assert "2,650.00" in text  # value present even if £ is stripped/replaced

    def test_multiple_sections_all_filenames_present(self):
        results = [
            _ok_result("alpha.pdf", {"field": "a"}),
            _ok_result("beta.pdf", {"field": "b"}),
            _ok_result("gamma.pdf", {"field": "c"}),
        ]
        pdf = build_report(results, _spec(), _meta(ok=3))
        text = _extract_text(pdf)
        assert "alpha" in text
        assert "beta" in text
        assert "gamma" in text


# ---------------------------------------------------------------------------
# Route tests: POST /projects/{id}/run/pdf
# ---------------------------------------------------------------------------


class TestRunPdfRoute:
    def test_returns_pdf_content_type(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                _ok_result("inv.pdf", {"vendor": "Acme", "total": "£500"}),
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/pdf",
                files=[("files", ("inv.pdf", b"PDF content", "application/pdf"))],
            )

        assert resp.status_code == 200
        assert "application/pdf" in resp.headers["content-type"]
        assert "attachment" in resp.headers.get("content-disposition", "")

    def test_response_body_is_valid_pdf(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                _ok_result("doc.pdf", {"field": "value"}),
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/pdf",
                files=[("files", ("doc.pdf", b"content", "application/pdf"))],
            )

        assert resp.content.startswith(b"%PDF")

    def test_persists_run_history(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                _ok_result("x.pdf", {"k": "v"}),
            ])
            test_client.post(
                f"/api/v1/projects/{project_id}/run/pdf",
                files=[("files", ("x.pdf", b"content", "application/pdf"))],
            )

        run = (
            test_db_session.query(RunHistory)
            .filter(RunHistory.project_id == project_id)
            .first()
        )
        assert run is not None
        assert run.file_count == 1
        assert run.ok_count == 1

    def test_404_for_unknown_project(self, test_client):
        resp = test_client.post(
            "/api/v1/projects/no-such-project/run/pdf",
            files=[("files", ("f.pdf", b"x", "application/pdf"))],
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Route tests: GET /projects/{id}/runs/{run_id}/pdf
# ---------------------------------------------------------------------------


class TestGetRunPdfRoute:
    def _seed_run(self, db, project_id: str, results: list[dict]) -> RunHistory:
        run = RunHistory(
            project_id=project_id,
            file_count=len(results),
            ok_count=sum(1 for r in results if r.get("status") == "ok"),
            review_count=sum(
                1 for r in results if (r.get("status") or "").startswith("review")
            ),
            error_count=sum(1 for r in results if r.get("status") == "error"),
            results=results,
            duration_seconds=1.5,
        )
        db.add(run)
        db.commit()
        return run

    def test_returns_pdf_content_type(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        project_id = proj["id"]
        spec_row = Spec(
            project_id=project_id,
            spec_data=_spec().model_dump(),
            version=1,
        )
        test_db_session.add(spec_row)
        test_db_session.commit()

        result_data = _ok_result("inv.pdf", {"vendor": "Acme"}).model_dump()
        run = self._seed_run(test_db_session, project_id, [result_data])

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/pdf")
        assert resp.status_code == 200
        assert "application/pdf" in resp.headers["content-type"]
        assert resp.content.startswith(b"%PDF")

    def test_404_for_unknown_run(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.get(
            f"/api/v1/projects/{proj['id']}/runs/no-such-run/pdf"
        )
        assert resp.status_code == 404

    def test_pdf_contains_filename_from_history(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        project_id = proj["id"]
        spec_row = Spec(
            project_id=project_id,
            spec_data=_spec(["vendor", "total"]).model_dump(),
            version=1,
        )
        test_db_session.add(spec_row)
        test_db_session.commit()

        result_data = _ok_result("unique_invoice_file.pdf", {
            "vendor": "ACME", "total": "999"
        }).model_dump()
        run = self._seed_run(test_db_session, project_id, [result_data])

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/pdf")
        text = _extract_text(resp.content)
        assert "unique_invoice_file" in text


# ---------------------------------------------------------------------------
# Route tests: Task 4 — GET /runs/{id}/csv honours expected_output_fields order
# ---------------------------------------------------------------------------


class TestGetRunCsvOrdering:
    def test_csv_columns_respect_expected_output_fields(self, test_client, test_db_session):
        """Re-downloaded CSV must put expected_output_fields columns first."""
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        project_id = proj["id"]

        # Spec declares a preferred order
        preferred = ["invoice_number", "supplier_name", "total_amount_due"]
        spec_row = Spec(
            project_id=project_id,
            spec_data=_spec(preferred).model_dump(),
            version=1,
        )
        test_db_session.add(spec_row)
        test_db_session.commit()

        # Stored results have fields in scrambled order
        scrambled = {
            "total_amount_due": "£500",
            "invoice_number": "INV-001",
            "supplier_name": "Acme Ltd",
        }
        result_data = _ok_result("inv.pdf", scrambled).model_dump()
        run = RunHistory(
            project_id=project_id,
            file_count=1,
            ok_count=1,
            review_count=0,
            error_count=0,
            results=[result_data],
            duration_seconds=0.5,
        )
        test_db_session.add(run)
        test_db_session.commit()

        resp = test_client.get(f"/api/v1/projects/{project_id}/runs/{run.id}/csv")
        assert resp.status_code == 200
        header_line = resp.text.splitlines()[0]
        headers = [h.strip() for h in header_line.split(",")]

        # preferred fields should appear before any others (after Filename)
        idx = {h: i for i, h in enumerate(headers)}
        assert idx.get("Invoice Number", 999) < idx.get("Supplier Name", 999) + 1
        assert idx.get("Supplier Name", 999) < idx.get("Total Amount Due", 999) + 1
        # All three preferred columns must precede Review Flag
        for col in ("Invoice Number", "Supplier Name", "Total Amount Due"):
            assert idx.get(col, 999) < idx.get("Review Flag", 9999)
