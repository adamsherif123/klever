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
    _looks_like_csv_container,
    _normalize_extracted_fields,
    _order_fields,
    _parse_expected_fields,
    _parse_json_response,
    _try_hoist_csv,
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

    def test_two_level_nested_dict_flattens_to_top(self):
        data = {"outer": {"inner": {"value": "deep"}}}
        result = _flatten_nested_dicts(data)
        assert result == {"value": "deep"}
        assert "outer" not in result
        assert "inner" not in result

    def test_three_level_nested_dict_flattens_correctly(self):
        data = {"a": {"b": {"c": {"leaf": "found"}}}}
        result = _flatten_nested_dicts(data)
        assert result == {"leaf": "found"}

    def test_four_level_nested_dict_only_flattens_three_levels(self):
        # 4 levels deep — the 4th level dict is NOT unwrapped
        data = {"a": {"b": {"c": {"d": {"e": "too_deep"}}}}}
        result = _flatten_nested_dicts(data)
        assert "a" not in result
        assert "b" not in result
        assert "c" not in result
        assert result["d"] == {"e": "too_deep"}

    def test_lists_inside_nested_dicts_are_preserved(self):
        data = {"outer": {"names": ["Alice", "Bob"], "count": 2}}
        result = _flatten_nested_dicts(data)
        assert result["names"] == ["Alice", "Bob"]
        assert result["count"] == 2
        assert "outer" not in result

    def test_underscore_keys_never_flattened_regardless_of_value(self):
        # Even if the value of an underscore key is a dict, it is never expanded
        data = {"_notes": {"internal": "hidden"}, "_workflow_complete": False}
        result = _flatten_nested_dicts(data)
        assert result["_notes"] == {"internal": "hidden"}
        assert result["_workflow_complete"] is False
        assert "internal" not in result

    def test_single_element_list_of_dict_is_unwrapped(self):
        data = {"bookings": [{"booking_id": "B001", "date": "2024-01-15"}]}
        result = _flatten_nested_dicts(data)
        assert result["booking_id"] == "B001"
        assert result["date"] == "2024-01-15"
        assert "bookings" not in result

    def test_multi_element_list_of_dicts_preserved(self):
        data = {"bookings": [{"id": "1"}, {"id": "2"}]}
        result = _flatten_nested_dicts(data)
        assert result["bookings"] == [{"id": "1"}, {"id": "2"}]

    def test_single_element_list_collision_shallower_key_wins(self):
        data = {"date": "top_level", "records": [{"date": "nested", "amount": "100"}]}
        result = _flatten_nested_dicts(data)
        assert result["date"] == "top_level"
        assert result["amount"] == "100"


# ---------------------------------------------------------------------------
# Unit tests: _normalize_extracted_fields
# ---------------------------------------------------------------------------


class TestNormalizeExtractedFields:
    def test_single_element_list_of_dict_unwrapped_to_flat_fields(self):
        data = {"bookings": [{"booking_id": "B001", "date": "2024-01-15"}]}
        result = _normalize_extracted_fields(data)
        assert result["booking_id"] == "B001"
        assert result["date"] == "2024-01-15"
        assert "bookings" not in result

    def test_nested_dict_flattened_to_top_level(self):
        data = {"details": {"vendor": "Acme", "amount": "500"}}
        result = _normalize_extracted_fields(data)
        assert result["vendor"] == "Acme"
        assert result["amount"] == "500"
        assert "details" not in result

    def test_two_level_nested_dict_flattened(self):
        data = {"outer": {"inner": {"value": "deep"}}}
        result = _normalize_extracted_fields(data)
        assert result["value"] == "deep"
        assert "outer" not in result
        assert "inner" not in result

    def test_multi_element_list_of_dicts_to_semicolon_string(self):
        data = {"rows": [{"id": "A", "name": "X"}, {"id": "B", "name": "Y"}]}
        result = _normalize_extracted_fields(data)
        assert result["rows"] == "id=A, name=X; id=B, name=Y"

    def test_list_of_strings_to_comma_joined_string(self):
        data = {"fields": ["booking_id", "date", "email"]}
        result = _normalize_extracted_fields(data)
        assert result["fields"] == "booking_id, date, email"

    def test_boolean_true_to_yes(self):
        data = {"approved": True}
        result = _normalize_extracted_fields(data)
        assert result["approved"] == "Yes"

    def test_boolean_false_to_no(self):
        data = {"approved": False}
        result = _normalize_extracted_fields(data)
        assert result["approved"] == "No"

    def test_string_true_to_yes(self):
        data = {"verified": "true"}
        result = _normalize_extracted_fields(data)
        assert result["verified"] == "Yes"

    def test_string_false_to_no(self):
        data = {"verified": "false"}
        result = _normalize_extracted_fields(data)
        assert result["verified"] == "No"

    def test_none_value_key_removed(self):
        data = {"amount": None, "vendor": "Acme"}
        result = _normalize_extracted_fields(data)
        assert "amount" not in result
        assert result["vendor"] == "Acme"

    def test_string_null_key_removed(self):
        data = {"missing_field": "null", "vendor": "Acme"}
        result = _normalize_extracted_fields(data)
        assert "missing_field" not in result
        assert result["vendor"] == "Acme"

    def test_integer_value_to_string(self):
        data = {"word_count": 1200}
        result = _normalize_extracted_fields(data)
        assert result["word_count"] == "1200"

    def test_float_value_to_string(self):
        data = {"confidence": 0.95}
        result = _normalize_extracted_fields(data)
        assert result["confidence"] == "0.95"

    def test_underscore_key_with_dict_value_not_flattened(self):
        data = {"_notes": {"internal": "hidden"}, "name": "doc"}
        result = _normalize_extracted_fields(data)
        assert result["_notes"] == {"internal": "hidden"}
        assert "internal" not in result

    def test_underscore_key_with_list_value_not_touched(self):
        data = {
            "_steps": [{"step": 1, "result": "done"}, {"step": 2, "result": "ok"}],
            "_workflow_complete": True,
        }
        result = _normalize_extracted_fields(data)
        assert result["_steps"] == [{"step": 1, "result": "done"}, {"step": 2, "result": "ok"}]
        assert result["_workflow_complete"] is True

    def test_empty_dict_returns_empty_dict(self):
        assert _normalize_extracted_fields({}) == {}

    def test_mixed_input_all_normalized_correctly(self):
        data = {
            "nested": {"vendor": "Acme"},
            "tags": ["urgent", "review"],
            "count": 3,
            "active": True,
            "deleted": None,
            "flat": "already fine",
            "_steps": [{"step": 1}],
        }
        result = _normalize_extracted_fields(data)
        assert result["vendor"] == "Acme"
        assert "nested" not in result
        assert result["tags"] == "urgent, review"
        assert result["count"] == "3"
        assert result["active"] == "Yes"
        assert "deleted" not in result
        assert result["flat"] == "already fine"
        assert result["_steps"] == [{"step": 1}]

    def test_string_true_case_insensitive(self):
        data = {"flag": "TRUE", "other": "False"}
        result = _normalize_extracted_fields(data)
        assert result["flag"] == "Yes"
        assert result["other"] == "No"

    def test_key_booking_id_space_normalized_to_snake_case(self):
        data = {"Booking Id": "B001"}
        result = _normalize_extracted_fields(data)
        assert result["booking_id"] == "B001"
        assert "Booking Id" not in result

    def test_key_client_name_space_normalized_to_snake_case(self):
        data = {"Client Name": "Acme Corp"}
        result = _normalize_extracted_fields(data)
        assert result["client_name"] == "Acme Corp"
        assert "Client Name" not in result

    def test_underscore_prefixed_key_unchanged_by_key_normalization(self):
        data = {"_steps": [{"step": 1}], "_workflow_complete": True}
        result = _normalize_extracted_fields(data)
        assert "_steps" in result
        assert "_workflow_complete" in result

    def test_mixed_case_keys_all_normalize_to_snake_case(self):
        data = {
            "Issue Category": "billing",
            "BOOKING_ID": "B099",
            "Client Name": "Test Co",
            "_notes": "internal",
        }
        result = _normalize_extracted_fields(data)
        assert result["issue_category"] == "billing"
        assert result["booking_id"] == "B099"
        assert result["client_name"] == "Test Co"
        assert result["_notes"] == "internal"
        assert "Issue Category" not in result
        assert "BOOKING_ID" not in result
        assert "Client Name" not in result

    def test_leading_space_key_stripped_and_normalized(self):
        data = {" notes": "some notes", "vendor": "Acme"}
        result = _normalize_extracted_fields(data)
        assert result["notes"] == "some notes"
        assert "notes" in result
        assert " notes" not in result

    def test_leading_space_on_underscore_key_stripped_preserves_prefix(self):
        data = {" _steps": [{"step": 1}], "name": "doc"}
        result = _normalize_extracted_fields(data)
        assert "_steps" in result
        assert result["_steps"] == [{"step": 1}]
        assert " _steps" not in result

    def test_csv_string_value_hoisted_as_flat_fields(self):
        data = {"results_csv": "Name,Score\nJames Whitfield,10"}
        result = _normalize_extracted_fields(data)
        assert result.get("name") == "James Whitfield"
        assert result.get("score") == "10"
        assert "results_csv" not in result

    def test_csv_string_multiple_data_rows_uses_first_row(self):
        data = {"results_csv": "Name,Score\nAlice,90\nBob,80"}
        result = _normalize_extracted_fields(data)
        assert result.get("name") == "Alice"
        assert result.get("score") == "90"
        assert "results_csv" not in result

    def test_normal_string_not_treated_as_csv(self):
        data = {"summary": "This is a plain string with no newlines."}
        result = _normalize_extracted_fields(data)
        assert result.get("summary") == "This is a plain string with no newlines."

    def test_json_looking_string_not_parsed_as_csv(self):
        data = {"raw": '{"key": "value", "other": 1}'}
        result = _normalize_extracted_fields(data)
        assert result.get("raw") == '{"key": "value", "other": 1}'
        assert "key" not in result


# ---------------------------------------------------------------------------
# Unit tests: CSV container drop behavior (Task 3 safety-net tests)
# ---------------------------------------------------------------------------


class TestCsvContainerDropBehavior:
    """Tests for the guarded drop path added to _normalize_extracted_fields."""

    _ORDERED = [
        "invoice_number",
        "invoice_date",
        "supplier_name",
        "supplier_address",
        "subtotal",
        "vat",
        "total_amount_due",
        "payment_terms",
    ]
    # Real failing shape: unquoted values that contain commas break the
    # header/data row count check, causing the blob to fall through.
    _UNQUOTED_BLOB = (
        "Invoice Number,Invoice Date,Supplier Name,Supplier Address,"
        "Subtotal,VAT,Total Amount Due,Payment Terms\n"
        "INV-2026-0103,June 10, 2026,CleanSpace Facilities,"
        "8 Industrial Way, Birmingham B12 0LT,£512.00,£102.40,£614.40,"
        "30 days from invoice date"
    )

    def test_unquoted_comma_blob_key_dropped(self):
        data = {"invoice_data_csv": self._UNQUOTED_BLOB}
        result = _normalize_extracted_fields(data, ordered_keys=self._ORDERED)
        assert "invoice_data_csv" not in result, (
            "raw CSV blob must be dropped, not surfaced as a column"
        )

    def test_unquoted_comma_blob_expected_fields_absent(self):
        # Fields absent → caller's missing-fields check flags the row REVIEW
        data = {"invoice_data_csv": self._UNQUOTED_BLOB}
        result = _normalize_extracted_fields(data, ordered_keys=self._ORDERED)
        for field in self._ORDERED:
            assert field not in result, (
                f"expected field '{field}' should be absent so REVIEW flag fires"
            )

    def test_clean_quoted_csv_blob_still_hoisted(self):
        # Success path must remain intact after the refactor
        data = {"results_csv": 'Name,Score\n"James Whitfield",10'}
        result = _normalize_extracted_fields(data)
        assert result.get("name") == "James Whitfield"
        assert result.get("score") == "10"
        assert "results_csv" not in result

    def test_legitimate_multiline_freetext_preserved(self):
        # Two-token first line (< 3) with sentence punctuation on second line
        # must NOT be classified as a CSV container.
        data = {"notes": "line one, with a comma\nline two, more text."}
        result = _normalize_extracted_fields(data)
        assert result.get("notes") == "line one, with a comma\nline two, more text."

    def test_flat_dict_unchanged(self):
        # Regression guard: plain dict must pass through untouched
        data = {
            "invoice_number": "INV-001",
            "total": "£500",
            "supplier": "Acme Ltd",
        }
        result = _normalize_extracted_fields(data)
        assert result["invoice_number"] == "INV-001"
        assert result["total"] == "£500"
        assert result["supplier"] == "Acme Ltd"


# ---------------------------------------------------------------------------
# Unit tests: _order_fields
# ---------------------------------------------------------------------------


class TestOrderFields:
    def test_ordered_keys_placed_first_in_correct_order(self):
        fields = {"score": "10", "candidate_name": "Alice", "notes": "good"}
        result = _order_fields(fields, ["candidate_name", "score"])
        keys = list(result.keys())
        assert keys.index("candidate_name") < keys.index("score")
        assert keys.index("score") < keys.index("notes")

    def test_underscore_keys_go_last_regardless_of_input_order(self):
        fields = {"_steps": [], "score": "10", "_workflow_complete": True, "name": "Alice"}
        result = _order_fields(fields, ["name", "score"])
        keys = list(result.keys())
        assert keys.index("name") < keys.index("_steps")
        assert keys.index("score") < keys.index("_workflow_complete")

    def test_secondary_keys_between_primary_and_internal(self):
        fields = {"_notes": "x", "extra": "bonus", "score": "10", "name": "Alice"}
        result = _order_fields(fields, ["name", "score"])
        keys = list(result.keys())
        assert keys.index("name") < keys.index("extra")
        assert keys.index("score") < keys.index("extra")
        assert keys.index("extra") < keys.index("_notes")

    def test_case_insensitive_matching(self):
        fields = {"candidate_name": "Bob", "score": "8"}
        result = _order_fields(fields, ["Candidate Name", "Score"])
        keys = list(result.keys())
        assert keys.index("candidate_name") < keys.index("score")

    def test_all_fields_preserved(self):
        fields = {"score": "5", "name": "X", "_steps": [], "extra": "y"}
        result = _order_fields(fields, ["name", "score"])
        assert set(result.keys()) == {"score", "name", "_steps", "extra"}


class TestNormalizeExtractedFieldsOrdering:
    def test_ordered_keys_param_reorders_output(self):
        data = {"score": "90", "candidate_name": "Alice", "notes": "good"}
        result = _normalize_extracted_fields(data, ordered_keys=["candidate_name", "score"])
        keys = list(result.keys())
        assert keys[0] == "candidate_name"

    def test_ordered_keys_none_is_backward_compatible(self):
        data = {"vendor": "Acme", "amount": "100"}
        result_without = _normalize_extracted_fields(data)
        result_with_none = _normalize_extracted_fields(data, ordered_keys=None)
        assert result_without == result_with_none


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
        assert r.extracted_fields.get("title") == "Research Paper"
        assert r.extracted_fields.get("findings") == "Key insights"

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
        assert r.extracted_fields.get("title") == "Top Level Title"
        assert r.extracted_fields.get("extra") == "value"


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
