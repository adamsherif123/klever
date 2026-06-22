"""Tests for AgentSpec and its component models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.spec_schema import (
    CURRENT_SCHEMA_VERSION,
    AgentSpec,
    AgentTestCase,
    IOSpec,
    ToolRequirement,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_valid_spec() -> dict:
    return {
        "task_type": "extract_fill",
        "problem_summary": "Extract invoice line items from PDF documents.",
        "inputs": [
            {
                "name": "invoice_pdf",
                "file_type": "application/pdf",
                "description": "Scanned or digital invoice",
                "example_reference": "samples/invoice_001.pdf",
            }
        ],
        "outputs": [
            {
                "name": "extracted_data",
                "file_type": "application/json",
                "description": "Structured invoice data",
            }
        ],
        "decision_logic": ["Locate the vendor name in the document header."],
        "tools_required": [],
        "edge_cases": [],
        "success_criteria": ["All line items extracted with correct amounts."],
        "test_cases": [],
    }


@pytest.fixture
def full_valid_spec(minimal_valid_spec) -> dict:
    return {
        **minimal_valid_spec,
        "tools_required": [
            {"name": "pdf_reader", "description": "Reads PDF bytes.", "type": "file_reader"}
        ],
        "edge_cases": ["Invoice may be in Spanish.", "Amount field may be missing."],
        "test_cases": [
            {
                "input_description": "A two-page invoice from Acme Corp.",
                "input_file_ref": "samples/acme_invoice.pdf",
                "expected_output_description": "JSON with vendor='Acme Corp', total=1500.00",
                "expected_output_data": {"vendor": "Acme Corp", "total": 1500.00},
            }
        ],
    }


# ---------------------------------------------------------------------------
# Valid construction
# ---------------------------------------------------------------------------


def test_minimal_spec_constructs(minimal_valid_spec):
    spec = AgentSpec(**minimal_valid_spec)
    assert spec.task_type == "extract_fill"
    assert spec.schema_version == CURRENT_SCHEMA_VERSION
    assert len(spec.inputs) == 1
    assert len(spec.outputs) == 1


def test_full_spec_constructs(full_valid_spec):
    spec = AgentSpec(**full_valid_spec)
    assert len(spec.tools_required) == 1
    assert spec.tools_required[0].name == "pdf_reader"
    assert len(spec.test_cases) == 1
    assert spec.test_cases[0].expected_output_data == {"vendor": "Acme Corp", "total": 1500.00}


def test_schema_version_default():
    spec = AgentSpec(
        task_type="extract_fill",
        problem_summary="Test.",
        inputs=[IOSpec(name="doc", file_type="text/plain", description="A doc.")],
        outputs=[IOSpec(name="out", file_type="application/json", description="Output.")],
        decision_logic=["Step one."],
    )
    assert spec.schema_version == CURRENT_SCHEMA_VERSION


def test_schema_version_can_be_overridden():
    spec = AgentSpec(
        schema_version="0.9",
        task_type="extract_fill",
        problem_summary="Test.",
        inputs=[IOSpec(name="doc", file_type="text/plain", description="A doc.")],
        outputs=[IOSpec(name="out", file_type="application/json", description="Output.")],
        decision_logic=["Step one."],
    )
    assert spec.schema_version == "0.9"


def test_optional_fields_default_to_empty(minimal_valid_spec):
    minimal_valid_spec.pop("edge_cases")
    minimal_valid_spec.pop("success_criteria")
    spec = AgentSpec(**minimal_valid_spec)
    assert spec.edge_cases == []
    assert spec.success_criteria == []


def test_example_reference_is_optional():
    # IOSpec.example_reference is Optional[str]
    io = IOSpec(name="doc", file_type="text/plain", description="A doc.")
    assert io.example_reference is None


def test_test_case_without_file_ref_or_structured_output():
    tc = AgentTestCase(
        input_description="A plain document.",
        expected_output_description="The extracted summary.",
    )
    assert tc.input_file_ref is None
    assert tc.expected_output_data is None


# ---------------------------------------------------------------------------
# Task type is a free string (not an enum)
# ---------------------------------------------------------------------------


def test_arbitrary_task_type_accepted(minimal_valid_spec):
    minimal_valid_spec["task_type"] = "my_custom_novel_task_type_v2"
    spec = AgentSpec(**minimal_valid_spec)
    assert spec.task_type == "my_custom_novel_task_type_v2"


# ---------------------------------------------------------------------------
# Validation rejects bad data
# ---------------------------------------------------------------------------


def test_missing_required_task_type_raises():
    with pytest.raises(ValidationError) as exc_info:
        AgentSpec(
            problem_summary="Test.",
            inputs=[],
            outputs=[],
            decision_logic=[],
        )
    errors = exc_info.value.errors()
    field_names = {e["loc"][0] for e in errors}
    assert "task_type" in field_names


def test_missing_required_problem_summary_raises(minimal_valid_spec):
    del minimal_valid_spec["problem_summary"]
    with pytest.raises(ValidationError) as exc_info:
        AgentSpec(**minimal_valid_spec)
    errors = exc_info.value.errors()
    field_names = {e["loc"][0] for e in errors}
    assert "problem_summary" in field_names


def test_io_spec_missing_name_raises():
    with pytest.raises(ValidationError):
        IOSpec(file_type="text/plain", description="Missing name.")


def test_io_spec_missing_file_type_raises():
    with pytest.raises(ValidationError):
        IOSpec(name="doc", description="Missing file_type.")


def test_tool_requirement_missing_type_raises():
    with pytest.raises(ValidationError):
        ToolRequirement(name="pdf_reader", description="Reads PDFs.")


def test_test_case_missing_expected_output_raises():
    with pytest.raises(ValidationError):
        AgentTestCase(input_description="Some doc.")


# ---------------------------------------------------------------------------
# Serialisation round-trip
# ---------------------------------------------------------------------------


def test_spec_round_trips_via_json(full_valid_spec):
    spec = AgentSpec(**full_valid_spec)
    json_str = spec.model_dump_json()
    restored = AgentSpec.model_validate_json(json_str)
    assert restored == spec


def test_spec_model_dump_preserves_nested(full_valid_spec):
    spec = AgentSpec(**full_valid_spec)
    data = spec.model_dump()
    assert data["inputs"][0]["name"] == "invoice_pdf"
    assert data["test_cases"][0]["expected_output_data"] == {"vendor": "Acme Corp", "total": 1500.0}
