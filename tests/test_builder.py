"""Tests for the ExtractFill template's validate() and build()."""

from __future__ import annotations

import pytest

from core.spec_schema import AgentSpec, AgentTestCase, IOSpec, ToolRequirement
from templates.base import AgentConfig
from templates.extract_fill import ExtractFillTemplate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def template() -> ExtractFillTemplate:
    return ExtractFillTemplate()


@pytest.fixture
def valid_spec() -> AgentSpec:
    return AgentSpec(
        task_type="extract_fill",
        problem_summary="Extract invoice line items from scanned PDF invoices.",
        inputs=[
            IOSpec(
                name="invoice_pdf",
                file_type="application/pdf",
                description="Scanned invoice document.",
                example_reference="samples/invoice_001.pdf",
            )
        ],
        outputs=[
            IOSpec(
                name="extracted_data",
                file_type="application/json",
                description="Structured extraction result with line items and totals.",
            )
        ],
        decision_logic=[
            "Locate the vendor name in the document header.",
            "Extract all line items: description, quantity, unit price, total.",
            "Sum line items to verify against the invoice total.",
            "Return null for any field that cannot be found.",
        ],
        tools_required=[
            ToolRequirement(
                name="pdf_reader",
                description="Reads and OCRs PDF bytes into plain text.",
                type="file_reader",
            )
        ],
        edge_cases=[
            "Invoice may be in Spanish.",
            "Amount field may use comma as decimal separator.",
        ],
        success_criteria=[
            "All line items extracted with correct amounts.",
            "Vendor name matches exactly as printed.",
        ],
        test_cases=[
            AgentTestCase(
                input_description="A two-page invoice from Acme Corp with three line items.",
                input_file_ref="samples/acme_invoice.pdf",
                expected_output_description="JSON with vendor='Acme Corp', 3 line items, total=1500.00",
                expected_output_data={
                    "vendor": "Acme Corp",
                    "line_items": [
                        {"description": "Widget A", "qty": 10, "unit_price": 50.0, "total": 500.0},
                        {"description": "Widget B", "qty": 5, "unit_price": 100.0, "total": 500.0},
                        {"description": "Shipping", "qty": 1, "unit_price": 500.0, "total": 500.0},
                    ],
                    "total": 1500.0,
                },
            ),
            AgentTestCase(
                input_description="A single-page invoice from Beta LLC, no line items, lump sum only.",
                expected_output_description="JSON with vendor='Beta LLC', line_items=[], total=200.00",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Template metadata
# ---------------------------------------------------------------------------


def test_template_id(template):
    assert template.template_id == "extract_fill"


def test_applicable_task_types_includes_canonical(template):
    assert "extract_fill" in template.applicable_task_types


# ---------------------------------------------------------------------------
# validate()
# ---------------------------------------------------------------------------


def test_validate_returns_true_for_valid_spec(template, valid_spec):
    ok, errors = template.validate(valid_spec)
    assert ok is True
    assert errors == []


def test_validate_rejects_wrong_task_type(template, valid_spec):
    valid_spec.task_type = "summarize"
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("task_type" in e for e in errors)


def test_validate_rejects_empty_problem_summary(template, valid_spec):
    valid_spec.problem_summary = "   "
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("problem_summary" in e for e in errors)


def test_validate_rejects_missing_inputs(template, valid_spec):
    valid_spec.inputs = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("inputs" in e for e in errors)


def test_validate_rejects_missing_outputs(template, valid_spec):
    valid_spec.outputs = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("outputs" in e for e in errors)


def test_validate_rejects_empty_decision_logic(template, valid_spec):
    valid_spec.decision_logic = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("decision_logic" in e for e in errors)


def test_validate_collects_multiple_errors(template, valid_spec):
    valid_spec.inputs = []
    valid_spec.outputs = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert len(errors) >= 2


# ---------------------------------------------------------------------------
# build()
# ---------------------------------------------------------------------------


def test_build_returns_agent_config(template, valid_spec):
    config = template.build(valid_spec)
    assert isinstance(config, AgentConfig)


def test_build_system_prompt_contains_problem_summary(template, valid_spec):
    config = template.build(valid_spec)
    assert valid_spec.problem_summary in config.system_prompt


def test_build_system_prompt_contains_decision_logic(template, valid_spec):
    config = template.build(valid_spec)
    for step in valid_spec.decision_logic:
        assert step in config.system_prompt


def test_build_system_prompt_contains_edge_cases(template, valid_spec):
    config = template.build(valid_spec)
    for case in valid_spec.edge_cases:
        assert case in config.system_prompt


def test_build_system_prompt_contains_input_names(template, valid_spec):
    config = template.build(valid_spec)
    for inp in valid_spec.inputs:
        assert inp.name in config.system_prompt


def test_build_system_prompt_contains_output_names(template, valid_spec):
    config = template.build(valid_spec)
    for out in valid_spec.outputs:
        assert out.name in config.system_prompt


def test_build_tools_from_spec(template, valid_spec):
    config = template.build(valid_spec)
    assert len(config.tools) == 1
    assert config.tools[0].name == "pdf_reader"


def test_build_tools_empty_when_no_tools_required(template, valid_spec):
    valid_spec.tools_required = []
    config = template.build(valid_spec)
    assert config.tools == []


def test_build_few_shot_examples_count_matches_test_cases(template, valid_spec):
    config = template.build(valid_spec)
    assert len(config.few_shot_examples) == len(valid_spec.test_cases)


def test_build_few_shot_example_uses_structured_output_when_available(template, valid_spec):
    config = template.build(valid_spec)
    # First test case has expected_output_data — output should be JSON
    first_example = config.few_shot_examples[0]
    import json
    parsed = json.loads(first_example.output)
    assert parsed["vendor"] == "Acme Corp"


def test_build_few_shot_example_falls_back_to_description(template, valid_spec):
    config = template.build(valid_spec)
    # Second test case has no expected_output_data — output should be the description
    second_example = config.few_shot_examples[1]
    assert valid_spec.test_cases[1].expected_output_description in second_example.output


def test_build_metadata_contains_template_id(template, valid_spec):
    config = template.build(valid_spec)
    assert config.metadata["template_id"] == "extract_fill"


def test_build_metadata_contains_schema_version(template, valid_spec):
    config = template.build(valid_spec)
    assert config.metadata["schema_version"] == valid_spec.schema_version


def test_build_raises_on_invalid_spec(template, valid_spec):
    valid_spec.inputs = []
    with pytest.raises(ValueError, match="cannot build"):
        template.build(valid_spec)


def test_build_spec_without_test_cases_produces_empty_examples(template, valid_spec):
    valid_spec.test_cases = []
    config = template.build(valid_spec)
    assert config.few_shot_examples == []


def test_build_all_applicable_task_types(template, valid_spec):
    """Every task type in applicable_task_types should pass validate()."""
    for task_type in template.applicable_task_types:
        valid_spec.task_type = task_type
        ok, errors = template.validate(valid_spec)
        assert ok is True, f"validate() failed for task_type={task_type!r}: {errors}"


def test_build_system_prompt_contains_strict_output_shape_instruction(template, valid_spec):
    config = template.build(valid_spec)
    prompt = config.system_prompt
    assert "Output Format — Strict" in prompt
    assert "Do NOT return CSV" in prompt
    assert "single JSON object" in prompt


def test_build_system_prompt_lists_expected_output_fields_when_set(template, valid_spec):
    valid_spec.expected_output_fields = [
        "invoice_number", "invoice_date", "supplier_name", "total_amount_due"
    ]
    config = template.build(valid_spec)
    prompt = config.system_prompt
    assert "invoice_number" in prompt
    assert "invoice_date" in prompt
    assert "supplier_name" in prompt
    assert "total_amount_due" in prompt
    assert "EXACTLY these keys" in prompt
    # Skeleton should be present as a JSON object with empty string values
    assert '"invoice_number": ""' in prompt
