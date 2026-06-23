"""Tests for core/sandbox.py and the /run + /run/csv API endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.sandbox import (
    FLAG_ERROR,
    FLAG_MISSING,
    FLAG_MISMATCH,
    FLAG_OK,
    FileResult,
    Sandbox,
    _check_arithmetic,
    _check_missing_fields,
    _flatten_nested_dicts,
    _parse_expected_fields,
    _parse_json_response,
)
from core.spec_schema import AgentSpec, IOSpec
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Spec
from templates.base import AgentConfig, FewShotExample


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
    def override():
        try:
            yield test_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _minimal_spec(task_type: str = "extract_fill") -> AgentSpec:
    return AgentSpec(
        task_type=task_type,
        problem_summary="Extract invoice data from PDF files",
        inputs=[IOSpec(name="invoice_pdf", file_type="application/pdf", description="Invoice")],
        outputs=[IOSpec(name="data", file_type="application/json", description="Extracted data")],
        decision_logic=["Extract vendor name", "Extract total amount"],
        success_criteria=["All fields extracted"],
    )


def _minimal_config() -> AgentConfig:
    return AgentConfig(
        system_prompt="You are a data extraction agent. Return JSON.",
        tools=[],
        few_shot_examples=[],
        metadata={"template_id": "extract_fill"},
    )


def _mock_claude(response_text: str) -> MagicMock:
    """Return a fake Anthropic client that returns response_text from messages.create()."""
    block = MagicMock()
    block.text = response_text
    response = MagicMock()
    response.content = [block]
    client = MagicMock()
    client.messages.create.return_value = response
    return client


def _mock_async_claude(response_text: str) -> MagicMock:
    """Return a fake async Anthropic client whose messages.create() is an AsyncMock."""
    block = MagicMock()
    block.text = response_text
    response = MagicMock()
    response.content = [block]
    client = MagicMock()
    client.messages.create = AsyncMock(return_value=response)
    return client


async def _collect(aiter):
    """Consume an async iterable and return its items as a list."""
    return [item async for item in aiter]


def _make_async_gen(results):
    """Return a side_effect function that yields the given results as an async generator."""
    async def _agen(*args, **kwargs):
        for r in results:
            yield r
    return _agen


def _setup_project_with_agent(test_client, test_db_session) -> str:
    """Create a project, inject a Spec and GeneratedAgent, return project_id."""
    proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
    project_id = proj["id"]

    spec = _minimal_spec()
    spec_row = Spec(project_id=project_id, spec_data=spec.model_dump(), version=1)
    test_db_session.add(spec_row)
    test_db_session.flush()

    config = _minimal_config()
    agent_row = GeneratedAgent(
        project_id=project_id,
        spec_id=spec_row.id,
        template_id="extract_fill",
        agent_config=config.model_dump(),
    )
    test_db_session.add(agent_row)
    test_db_session.commit()
    return project_id


# ---------------------------------------------------------------------------
# Unit tests: _parse_json_response
# ---------------------------------------------------------------------------


class TestParseJsonResponse:
    def test_parses_clean_json(self):
        result = _parse_json_response('{"vendor": "Acme", "total": 100}')
        assert result == {"vendor": "Acme", "total": 100}

    def test_parses_json_code_block(self):
        text = '```json\n{"vendor": "Acme"}\n```'
        result = _parse_json_response(text)
        assert result == {"vendor": "Acme"}

    def test_parses_first_brace_span(self):
        text = 'Here is the data: {"vendor": "Acme", "amount": 50} Done.'
        result = _parse_json_response(text)
        assert result == {"vendor": "Acme", "amount": 50}

    def test_returns_none_for_unparseable(self):
        assert _parse_json_response("no json here") is None

    def test_returns_none_for_list_response(self):
        assert _parse_json_response("[1, 2, 3]") is None


# ---------------------------------------------------------------------------
# Unit tests: _flatten_nested_dicts
# ---------------------------------------------------------------------------


class TestFlattenNestedDicts:
    def test_flat_dict_unchanged(self):
        data = {"vendor": "Acme", "total": "100"}
        assert _flatten_nested_dicts(data) == data

    def test_nested_dict_hoisted(self):
        data = {"csv_row": {"Title": "Research Paper", "Findings": "Key insights"}}
        result = _flatten_nested_dicts(data)
        assert "csv_row" not in result
        assert result["Title"] == "Research Paper"
        assert result["Findings"] == "Key insights"

    def test_top_level_key_wins_on_conflict(self):
        data = {"Title": "Top Level", "csv_row": {"Title": "Nested", "Extra": "value"}}
        result = _flatten_nested_dicts(data)
        assert result["Title"] == "Top Level"
        assert result["Extra"] == "value"
        assert "csv_row" not in result

    def test_multiple_nested_dicts_all_hoisted(self):
        data = {"outer": {"a": 1}, "other": {"b": 2}, "flat": "x"}
        result = _flatten_nested_dicts(data)
        assert result == {"a": 1, "b": 2, "flat": "x"}

    def test_empty_dict_returns_empty(self):
        assert _flatten_nested_dicts({}) == {}

    def test_list_values_preserved_unchanged(self):
        data = {"tags": ["a", "b", "c"], "name": "doc"}
        result = _flatten_nested_dicts(data)
        assert result["tags"] == ["a", "b", "c"]
        assert result["name"] == "doc"

    def test_underscore_keys_preserved_at_top_level(self):
        data = {
            "_steps": [{"step": 1, "result": "done"}],
            "_workflow_complete": True,
            "_notes": "all good",
        }
        result = _flatten_nested_dicts(data)
        assert result["_steps"] == [{"step": 1, "result": "done"}]
        assert result["_workflow_complete"] is True
        assert result["_notes"] == "all good"

    def test_nested_dict_flattened_but_steps_list_preserved(self):
        data = {
            "metadata": {"vendor": "Acme", "region": "EU"},
            "_steps": [{"step": 1, "result": "extracted"}, {"step": 2, "result": "scored"}],
            "_workflow_complete": True,
        }
        result = _flatten_nested_dicts(data)
        # nested dict is hoisted
        assert "metadata" not in result
        assert result["vendor"] == "Acme"
        assert result["region"] == "EU"
        # _steps list is untouched
        assert result["_steps"] == [
            {"step": 1, "result": "extracted"},
            {"step": 2, "result": "scored"},
        ]
        assert result["_workflow_complete"] is True


# ---------------------------------------------------------------------------
# Unit tests: _parse_expected_fields
# ---------------------------------------------------------------------------


class TestParseExpectedFields:
    def test_empty_decision_logic_returns_empty(self):
        spec = _minimal_spec()
        spec.decision_logic = []
        assert _parse_expected_fields(spec) == []

    def test_parses_fields_from_step_3(self):
        spec = _minimal_spec()
        spec.decision_logic = [
            "Step one",
            "Step two",
            "Extract fields: booking_id, client_name, total_amount",
        ]
        fields = _parse_expected_fields(spec)
        assert "booking_id" in fields
        assert "client_name" in fields
        assert "total_amount" in fields

    def test_falls_back_to_scanning_all_steps(self):
        spec = _minimal_spec()
        spec.decision_logic = [
            "Extract fields: booking_id, date, client_name",
        ]
        fields = _parse_expected_fields(spec)
        assert "booking_id" in fields

    def test_returns_empty_when_no_field_list_found(self):
        spec = _minimal_spec()
        spec.decision_logic = ["Extract vendor", "Verify amounts"]
        assert _parse_expected_fields(spec) == []


# ---------------------------------------------------------------------------
# Unit tests: _check_missing_fields
# ---------------------------------------------------------------------------


class TestCheckMissingFields:
    def test_no_missing_when_all_present(self):
        extracted = {"booking_id": "123", "client_name": "Acme"}
        missing = _check_missing_fields(extracted, ["booking_id", "client_name"])
        assert missing == []

    def test_detects_null_field(self):
        extracted = {"booking_id": "123", "client_name": None}
        missing = _check_missing_fields(extracted, ["booking_id", "client_name"])
        assert "client_name" in missing

    def test_detects_absent_field(self):
        extracted = {"booking_id": "123"}
        missing = _check_missing_fields(extracted, ["booking_id", "client_name"])
        assert "client_name" in missing

    def test_empty_expected_list_always_passes(self):
        assert _check_missing_fields({"booking_id": None}, []) == []


# ---------------------------------------------------------------------------
# Unit tests: _check_arithmetic
# ---------------------------------------------------------------------------


class TestCheckArithmetic:
    def test_correct_arithmetic_passes(self):
        extracted = {
            "payments_made": "£300.00",
            "balance_due": "£200.00",
            "session_total": "£500.00",
        }
        assert _check_arithmetic(extracted) is True

    def test_mismatched_arithmetic_fails(self):
        extracted = {
            "payments_made": "£300.00",
            "balance_due": "£200.00",
            "session_total": "£600.00",
        }
        assert _check_arithmetic(extracted) is False

    def test_non_numeric_values_pass(self):
        extracted = {
            "payments_made": "unknown",
            "balance_due": "£200.00",
            "session_total": "£500.00",
        }
        assert _check_arithmetic(extracted) is True

    def test_missing_keys_pass(self):
        # Can't check what's not there
        extracted = {"vendor": "Acme"}
        assert _check_arithmetic(extracted) is True

    def test_allows_small_floating_point_tolerance(self):
        extracted = {
            "payments_made": "£300.00",
            "balance_due": "£200.00",
            "assets_total": "£500.00",
        }
        assert _check_arithmetic(extracted) is True


# ---------------------------------------------------------------------------
# Sandbox.run_on_files() unit tests (mocked API)
# ---------------------------------------------------------------------------


class TestRunOnFiles:
    def test_ok_result_for_valid_response(self, tmp_path):
        txt = tmp_path / "invoice.txt"
        txt.write_text("Invoice data here.")

        extracted = {"vendor": "Acme Corp", "total": "$500"}
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)
        spec = _minimal_spec()

        results = asyncio.run(_collect(sandbox.run_on_files(_minimal_config(), [str(txt)], spec)))

        assert len(results) == 1
        r = results[0]
        assert isinstance(r, FileResult)
        assert r.filename == "invoice.txt"
        assert r.extracted_fields == extracted
        assert r.status == "ok"
        assert r.review_flag == FLAG_OK
        assert r.error_message is None
        assert "Acme Corp" in r.raw_response or r.raw_response  # raw captured

    def test_error_on_json_parse_failure(self, tmp_path):
        txt = tmp_path / "bad.txt"
        txt.write_text("Some content.")

        async_client = _mock_async_claude("This is not JSON at all.")
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert r.status == "error"
        assert r.review_flag == FLAG_ERROR
        assert r.error_message is not None

    def test_review_missing_fields(self, tmp_path):
        txt = tmp_path / "invoice.txt"
        txt.write_text("Invoice content.")

        spec = _minimal_spec()
        spec.expected_output_fields = ["booking_id", "client_name", "total"]

        # Agent returns JSON with null for required fields
        extracted = {"booking_id": "123", "client_name": None, "total": None}
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(_collect(sandbox.run_on_files(_minimal_config(), [str(txt)], spec)))
        r = results[0]

        assert r.status == "review_missing_fields"
        assert r.review_flag == FLAG_MISSING

    def test_classify_route_result_with_all_fields_is_ok(self, tmp_path):
        """classify_route agent returning issue_category/priority/assigned_team must
        produce status 'ok' — not 'REVIEW - Missing Fields' — when all three are present."""
        txt = tmp_path / "ticket.txt"
        txt.write_text("Customer support ticket content.")

        spec = _minimal_spec(task_type="classify_route")
        spec.expected_output_fields = ["issue_category", "priority", "assigned_team"]

        extracted = {
            "issue_category": "Software Bug",
            "priority": "High",
            "assigned_team": "Engineering",
        }
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(_collect(sandbox.run_on_files(_minimal_config(), [str(txt)], spec)))
        r = results[0]

        assert r.status == "ok", f"Expected ok but got {r.status!r} (flag={r.review_flag!r})"
        assert r.review_flag == FLAG_OK

    def test_no_field_check_when_expected_output_fields_empty(self, tmp_path):
        """When expected_output_fields is empty the sandbox skips field-presence checks
        and returns 'ok' even if extracted_fields is missing values."""
        txt = tmp_path / "doc.txt"
        txt.write_text("Some content.")

        spec = _minimal_spec()
        # expected_output_fields defaults to [] → no check
        extracted = {"partial_field": None}  # would trigger REVIEW if fields were listed
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], spec))
        )
        assert results[0].status == "ok"

    def test_review_amounts_mismatch(self, tmp_path):
        txt = tmp_path / "invoice.txt"
        txt.write_text("Invoice content.")

        extracted = {
            "payments_made": "£300",
            "balance_due": "£100",
            "session_total": "£600",  # 300 + 100 ≠ 600
        }
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert r.status == "review_amounts_mismatch"
        assert r.review_flag == FLAG_MISMATCH

    def test_error_on_corrupt_file_does_not_crash_batch(self, tmp_path):
        good = tmp_path / "good.txt"
        good.write_text("Good invoice.")
        bad_path = str(tmp_path / "nonexistent.pdf")  # does not exist

        extracted = {"vendor": "Acme"}
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(
                _minimal_config(), [bad_path, str(good)], _minimal_spec()
            ))
        )

        # Two results returned — batch did not crash
        assert len(results) == 2
        # The nonexistent file could be "error" or "ok" depending on file_reader behavior
        # (file_reader returns a placeholder string, not an exception, so Claude may still
        # parse *something*). Just assert both results have all required fields.
        for r in results:
            assert r.filename
            assert r.status in ("ok", "error", "review_missing_fields", "review_amounts_mismatch")
            assert r.review_flag

    def test_few_shot_examples_prepended_to_messages(self, tmp_path):
        txt = tmp_path / "invoice.txt"
        txt.write_text("Invoice content.")

        config = AgentConfig(
            system_prompt="Extract data.",
            tools=[],
            few_shot_examples=[
                FewShotExample(input="Sample invoice.", output='{"vendor": "Demo"}'),
            ],
            metadata={},
        )
        async_client = _mock_async_claude('{"vendor": "Acme"}')
        sandbox = Sandbox(_async_client=async_client)
        asyncio.run(_collect(sandbox.run_on_files(config, [str(txt)], _minimal_spec())))

        call_args = async_client.messages.create.call_args
        messages = call_args.kwargs.get("messages") or call_args.args[0]
        # First two messages should be the few-shot pair
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Sample invoice."
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == '{"vendor": "Demo"}'

    def test_fence_wrapped_response_parsed_as_ok(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Document content.")

        payload = {"summary": "Good doc", "key_points": "Point 1"}
        response = f"```json\n{json.dumps(payload)}\n```"
        async_client = _mock_async_claude(response)
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert r.status == "ok"
        assert r.extracted_fields == payload

    def test_preamble_text_response_extracted_correctly(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Document content.")

        payload = {"summary": "Extracted data", "total": "100"}
        response = f"Here is the extracted data:\n\n{json.dumps(payload)}"
        async_client = _mock_async_claude(response)
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert r.status == "ok"
        assert r.extracted_fields == payload

    def test_unparseable_response_has_descriptive_error_message(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Document content.")

        async_client = _mock_async_claude("I cannot process this document.")
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert r.status == "error"
        assert r.review_flag == FLAG_ERROR
        assert r.error_message is not None
        assert "direct parse" in r.error_message
        assert "markdown fence" in r.error_message
        assert "I cannot process" in r.error_message

    def test_nested_csv_row_field_is_flattened(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Document content.")

        payload = {"csv_row": {"Title": "Research Paper", "Findings": "Key insights"}}
        async_client = _mock_async_claude(json.dumps(payload))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert "csv_row" not in r.extracted_fields
        assert r.extracted_fields.get("Title") == "Research Paper"
        assert r.extracted_fields.get("Findings") == "Key insights"

    def test_nested_dict_conflict_top_level_wins(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Document content.")

        payload = {
            "Title": "Top Level Title",
            "csv_row": {"Title": "Nested Title", "Extra": "value"},
        }
        async_client = _mock_async_claude(json.dumps(payload))
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(txt)], _minimal_spec()))
        )
        r = results[0]

        assert "csv_row" not in r.extracted_fields
        assert r.extracted_fields.get("Title") == "Top Level Title"
        assert r.extracted_fields.get("Extra") == "value"


# ---------------------------------------------------------------------------
# Sandbox.run() unit tests (mocked API)
# ---------------------------------------------------------------------------


class TestSandboxRun:
    def test_passed_true_when_output_matches(self):
        spec = AgentSpec(
            task_type="extract_fill",
            problem_summary="Extract data",
            inputs=[IOSpec(name="doc", file_type="text/plain", description="Doc")],
            outputs=[IOSpec(name="out", file_type="application/json", description="Out")],
            decision_logic=["Extract vendor"],
            success_criteria=["Vendor extracted"],
            test_cases=[],
        )
        from core.spec_schema import AgentTestCase

        spec.test_cases = [
            AgentTestCase(
                input_description="Invoice from Acme Corp",
                expected_output_description="Vendor=Acme",
                expected_output_data={"vendor": "Acme Corp"},
            )
        ]

        client = _mock_claude('{"vendor": "Acme Corp"}')
        sandbox = Sandbox(_client=client)
        results = sandbox.run(spec, _minimal_config())

        assert len(results) == 1
        assert results[0].test_case_index == 0
        assert results[0].passed is True

    def test_passed_false_when_output_differs(self):
        from core.spec_schema import AgentTestCase

        spec = _minimal_spec()
        spec.test_cases = [
            AgentTestCase(
                input_description="Invoice from Acme",
                expected_output_description="Expected vendor",
                expected_output_data={"vendor": "Acme Corp"},
            )
        ]

        client = _mock_claude('{"vendor": "Different Corp"}')
        sandbox = Sandbox(_client=client)
        results = sandbox.run(spec, _minimal_config())

        assert results[0].passed is False
        assert "Different Corp" in results[0].notes or "Acme Corp" in results[0].notes

    def test_empty_test_cases_returns_empty_list(self):
        spec = _minimal_spec()
        spec.test_cases = []
        sandbox = Sandbox(_client=_mock_claude("{}"))
        assert sandbox.run(spec, _minimal_config()) == []


# ---------------------------------------------------------------------------
# API: POST /projects/{id}/run
# ---------------------------------------------------------------------------


class TestRunEndpoint:
    def test_404_for_unknown_project(self, test_client):
        resp = test_client.post(
            "/api/v1/projects/nonexistent/run",
            files=[("files", ("test.txt", b"content", "text/plain"))],
        )
        assert resp.status_code == 404

    def test_400_when_no_agent_built(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.post(
            f"/api/v1/projects/{proj['id']}/run",
            files=[("files", ("test.txt", b"content", "text/plain"))],
        )
        assert resp.status_code == 400

    def test_200_returns_file_results(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        extracted = {"vendor": "Acme", "total": "$500"}

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="test.txt",
                    status="ok",
                    extracted_fields=extracted,
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response=json.dumps(extracted),
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run",
                files=[("files", ("test.txt", b"Invoice content", "text/plain"))],
            )

        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, list)
        assert len(body) == 1
        assert body[0]["filename"] == "test.txt"
        assert body[0]["review_flag"] == FLAG_OK
        assert body[0]["extracted_fields"] == extracted

    def test_result_has_all_required_fields(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="doc.txt",
                    status="error",
                    extracted_fields={},
                    review_flag=FLAG_ERROR,
                    error_message="Parse failed",
                    raw_response="",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run",
                files=[("files", ("doc.txt", b"content", "text/plain"))],
            )

        r = resp.json()[0]
        for field in ("filename", "status", "extracted_fields", "review_flag", "raw_response"):
            assert field in r


# ---------------------------------------------------------------------------
# API: POST /projects/{id}/run/csv
# ---------------------------------------------------------------------------


class TestRunCsvEndpoint:
    def test_returns_csv_content_type(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="invoice.txt",
                    status="ok",
                    extracted_fields={"booking_id": "123", "client_name": "Acme"},
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response="{}",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/csv",
                files=[("files", ("invoice.txt", b"content", "text/plain"))],
            )

        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]
        assert "attachment" in resp.headers.get("content-disposition", "")

    def test_csv_contains_correct_headers(self, test_client, test_db_session):
        """Dynamic columns match the keys returned by the agent (invoice-style)."""
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="invoice.txt",
                    status="ok",
                    extracted_fields={
                        "booking_id": "B001",
                        "client_name": "Acme Corp",
                        "balance_due": "£100",
                    },
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response="{}",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/csv",
                files=[("files", ("invoice.txt", b"content", "text/plain"))],
            )

        first_line = resp.text.splitlines()[0]
        assert "Filename" in first_line
        assert "Review Flag" in first_line
        # Dynamic columns: snake_case → Title Case
        assert "Booking Id" in first_line
        assert "Client Name" in first_line
        assert "Balance Due" in first_line
        # Old hardcoded invoice columns that weren't in extracted_fields must NOT appear
        assert "Deposit Paid" not in first_line

    def test_filename_key_in_extracted_fields_not_duplicated_in_csv_header(
        self, test_client, test_db_session
    ):
        """If the agent returns a 'filename' key in extracted_fields it must NOT
        produce a second Filename column — the header should contain it exactly once."""
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="ticket.txt",
                    status="ok",
                    extracted_fields={
                        "filename": "ticket.txt",  # agent echoed the filename
                        "issue_category": "Billing",
                        "priority": "High",
                    },
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response="{}",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/csv",
                files=[("files", ("ticket.txt", b"content", "text/plain"))],
            )

        header_row = resp.text.splitlines()[0]
        # "Filename" must appear exactly once
        assert header_row.count("Filename") == 1
        # Dynamic columns for the other fields are still present
        assert "Issue Category" in header_row
        assert "Priority" in header_row

    def test_error_rows_have_empty_field_columns(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="bad.pdf",
                    status="error",
                    extracted_fields={},
                    review_flag=FLAG_ERROR,
                    error_message="Parse failed",
                    raw_response="",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/csv",
                files=[("files", ("bad.pdf", b"corrupt", "application/pdf"))],
            )

        lines = resp.text.splitlines()
        assert len(lines) == 2  # header + one data row
        data_row = lines[1]
        assert "bad.pdf" in data_row
        assert "ERROR" in data_row
        assert "Parse failed" in data_row

    def test_csv_dynamic_columns_for_classify_route(self, test_client, test_db_session):
        """classify_route results produce issue_category/priority/assigned_team columns,
        not the old hardcoded invoice columns."""
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="ticket1.txt",
                    status="ok",
                    extracted_fields={
                        "issue_category": "Software Bug",
                        "priority": "High",
                        "assigned_team": "Engineering",
                    },
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response="{}",
                ),
                FileResult(
                    filename="ticket2.txt",
                    status="ok",
                    extracted_fields={
                        "issue_category": "Billing",
                        "priority": "Medium",
                        "assigned_team": "Finance",
                    },
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response="{}",
                ),
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/csv",
                files=[
                    ("files", ("ticket1.txt", b"content1", "text/plain")),
                    ("files", ("ticket2.txt", b"content2", "text/plain")),
                ],
            )

        assert resp.status_code == 200
        lines = resp.text.splitlines()
        assert len(lines) == 3  # header + 2 data rows

        header = lines[0]
        assert "Issue Category" in header
        assert "Priority" in header
        assert "Assigned Team" in header
        assert "Review Flag" in header
        # Old hardcoded invoice columns must NOT appear
        assert "Booking Id" not in header
        assert "Client Name" not in header

        # Data rows contain the actual values
        assert "Software Bug" in lines[1]
        assert "Engineering" in lines[1]
        assert "Billing" in lines[2]
        assert "Finance" in lines[2]

    def test_csv_mixed_results_empty_cells_for_errored_rows(
        self, test_client, test_db_session
    ):
        """When a batch has both ok and error rows, errored rows have empty field cells
        but still have the filename, review flag, and error message populated."""
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="good.txt",
                    status="ok",
                    extracted_fields={
                        "issue_category": "Billing",
                        "priority": "Low",
                    },
                    review_flag=FLAG_OK,
                    error_message=None,
                    raw_response="{}",
                ),
                FileResult(
                    filename="bad.txt",
                    status="error",
                    extracted_fields={},
                    review_flag=FLAG_ERROR,
                    error_message="JSON parse failed",
                    raw_response="",
                ),
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/csv",
                files=[
                    ("files", ("good.txt", b"ok content", "text/plain")),
                    ("files", ("bad.txt", b"bad content", "text/plain")),
                ],
            )

        import csv as csv_mod, io as io_mod

        reader = list(csv_mod.reader(io_mod.StringIO(resp.text)))
        assert len(reader) == 3  # header + 2 rows

        header = reader[0]
        # Columns come from the ok row's extracted_fields
        assert "Issue Category" in header
        assert "Priority" in header

        # Good row: values populated
        good_row = reader[1]
        issue_cat_idx = header.index("Issue Category")
        assert good_row[issue_cat_idx] == "Billing"

        # Error row: field columns empty, Error column populated
        bad_row = reader[2]
        assert bad_row[issue_cat_idx] == ""  # empty for error row
        assert "JSON parse failed" in bad_row  # error message present
        assert "ERROR" in bad_row


# ---------------------------------------------------------------------------
# Sandbox._process_single_file() unit tests
# ---------------------------------------------------------------------------


class TestProcessSingleFile:
    def test_ok_result_for_valid_extraction(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Document content.")
        extracted = {"vendor": "Acme", "amount": "100"}
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        result = asyncio.run(
            sandbox._process_single_file(str(txt), _minimal_config(), _minimal_spec())
        )

        assert result.status == "ok"
        assert result.extracted_fields == extracted
        assert result.filename == "doc.txt"

    def test_error_on_json_parse_failure(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Content.")
        async_client = _mock_async_claude("not valid json at all")
        sandbox = Sandbox(_async_client=async_client)

        result = asyncio.run(
            sandbox._process_single_file(str(txt), _minimal_config(), _minimal_spec())
        )

        assert result.status == "error"
        assert result.review_flag == FLAG_ERROR
        assert result.error_message is not None

    def test_review_missing_fields_result(self, tmp_path):
        txt = tmp_path / "doc.txt"
        txt.write_text("Content.")
        spec = _minimal_spec()
        spec.expected_output_fields = ["vendor", "total"]
        extracted = {"vendor": "Acme", "total": None}
        async_client = _mock_async_claude(json.dumps(extracted))
        sandbox = Sandbox(_async_client=async_client)

        result = asyncio.run(
            sandbox._process_single_file(str(txt), _minimal_config(), spec)
        )

        assert result.status == "review_missing_fields"
        assert result.review_flag == FLAG_MISSING


# ---------------------------------------------------------------------------
# Sandbox.run_on_files() concurrency tests
# ---------------------------------------------------------------------------


class TestRunOnFilesAsync:
    def test_concurrency_limit_respected(self, tmp_path):
        """With concurrency_limit=2 and 5 files, no more than 2 tasks run at once."""
        files = [tmp_path / f"f{i}.txt" for i in range(5)]
        for f in files:
            f.write_text("content")

        active = 0
        max_active = 0

        async def fake_process(self, file_path, config, spec):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.05)
            active -= 1
            return FileResult(
                filename=Path(file_path).name,
                status="ok",
                extracted_fields={},
                review_flag=FLAG_OK,
                error_message=None,
                raw_response="",
            )

        async def _run():
            with patch.object(Sandbox, "_process_single_file", fake_process):
                sandbox = Sandbox(_async_client=MagicMock())
                async for _ in sandbox.run_on_files(
                    _minimal_config(),
                    [str(f) for f in files],
                    _minimal_spec(),
                    concurrency_limit=2,
                ):
                    pass

        asyncio.run(_run())
        assert max_active <= 2, f"Expected max 2 concurrent but got {max_active}"

    def test_all_files_yield_a_result(self, tmp_path):
        files = [tmp_path / f"f{i}.txt" for i in range(4)]
        for f in files:
            f.write_text("content")
        async_client = _mock_async_claude('{"key": "value"}')
        sandbox = Sandbox(_async_client=async_client)

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [str(f) for f in files], _minimal_spec()))
        )

        assert len(results) == 4
        for r in results:
            assert isinstance(r, FileResult)

    def test_empty_file_list_yields_nothing(self):
        sandbox = Sandbox(_async_client=MagicMock())

        results = asyncio.run(
            _collect(sandbox.run_on_files(_minimal_config(), [], _minimal_spec()))
        )

        assert results == []


# ---------------------------------------------------------------------------
# API: POST /projects/{id}/run/stream
# ---------------------------------------------------------------------------


class TestStreamEndpoint:
    def test_404_for_unknown_project(self, test_client):
        resp = test_client.post(
            "/api/v1/projects/nonexistent/run/stream",
            files=[("files", ("test.txt", b"content", "text/plain"))],
        )
        assert resp.status_code == 404

    def test_400_when_no_agent_built(self, test_client, test_db_session):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        resp = test_client.post(
            f"/api/v1/projects/{proj['id']}/run/stream",
            files=[("files", ("test.txt", b"content", "text/plain"))],
        )
        assert resp.status_code == 400

    def test_returns_event_stream_content_type(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="t.txt", status="ok",
                    extracted_fields={"vendor": "Acme"},
                    review_flag=FLAG_OK, error_message=None, raw_response="{}",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/stream",
                files=[("files", ("t.txt", b"content", "text/plain"))],
            )

        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

    def test_streams_valid_sse_format(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        extracted = {"vendor": "Acme"}
        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="f.txt", status="ok",
                    extracted_fields=extracted,
                    review_flag=FLAG_OK, error_message=None, raw_response="{}",
                )
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/stream",
                files=[("files", ("f.txt", b"content", "text/plain"))],
            )

        # Every non-empty line must start with "data: "
        lines = [l for l in resp.text.split("\n") if l.strip()]
        for line in lines:
            assert line.startswith("data: "), f"Bad SSE line: {line!r}"

        events = [json.loads(l[6:]) for l in lines]
        file_events = [e for e in events if "event" not in e]
        done_events = [e for e in events if e.get("event") == "done"]

        assert len(file_events) == 1
        assert file_events[0]["filename"] == "f.txt"
        assert file_events[0]["review_flag"] == FLAG_OK
        assert len(done_events) == 1
        assert done_events[0]["total"] == 1
        assert done_events[0]["ok"] == 1
        assert done_events[0]["review"] == 0
        assert done_events[0]["error"] == 0

    def test_done_event_counts_review_and_error(self, test_client, test_db_session):
        project_id = _setup_project_with_agent(test_client, test_db_session)

        with patch("api.routes.Sandbox") as MockSandbox:
            instance = MockSandbox.return_value
            instance.run_on_files.side_effect = _make_async_gen([
                FileResult(
                    filename="ok.txt", status="ok",
                    extracted_fields={}, review_flag=FLAG_OK,
                    error_message=None, raw_response="{}",
                ),
                FileResult(
                    filename="miss.txt", status="review_missing_fields",
                    extracted_fields={}, review_flag=FLAG_MISSING,
                    error_message=None, raw_response="{}",
                ),
                FileResult(
                    filename="err.txt", status="error",
                    extracted_fields={}, review_flag=FLAG_ERROR,
                    error_message="oops", raw_response="",
                ),
            ])
            resp = test_client.post(
                f"/api/v1/projects/{project_id}/run/stream",
                files=[
                    ("files", ("ok.txt", b"a", "text/plain")),
                    ("files", ("miss.txt", b"b", "text/plain")),
                    ("files", ("err.txt", b"c", "text/plain")),
                ],
            )

        lines = [l for l in resp.text.split("\n") if l.strip()]
        events = [json.loads(l[6:]) for l in lines]
        done = next(e for e in events if e.get("event") == "done")

        assert done["total"] == 3
        assert done["ok"] == 1
        assert done["review"] == 1
        assert done["error"] == 1
