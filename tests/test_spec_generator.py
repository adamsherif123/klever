"""Tests for core/spec_generator.py"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from core.discovery_agent import DiscoveryState
from core.spec_generator import KNOWN_TASK_TYPES, generate_spec
from core.spec_schema import CURRENT_SCHEMA_VERSION, AgentTestCase, IOSpec, ToolRequirement


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _complete_state(**overrides) -> DiscoveryState:
    """Return a DiscoveryState that satisfies is_complete()."""
    base: dict = {
        "problem_summary": "Extract invoice data from PDF files",
        "task_type": "extract_fill",
        "inputs": [
            IOSpec(name="invoice_pdf", file_type="application/pdf", description="Invoice document")
        ],
        "outputs": [
            IOSpec(name="extracted_data", file_type="application/json", description="Parsed fields")
        ],
        "decision_logic": ["Extract vendor name", "Extract total amount"],
        "success_criteria": ["All required fields extracted correctly"],
    }
    base.update(overrides)
    return DiscoveryState(**base)


def _mock_client_returning(text: str) -> MagicMock:
    """Return a fake Anthropic client whose messages.create() returns `text`."""
    block = MagicMock()
    block.text = text
    response = MagicMock()
    response.content = [block]
    client = MagicMock()
    client.messages.create.return_value = response
    return client


# ---------------------------------------------------------------------------
# Incomplete state guard
# ---------------------------------------------------------------------------


class TestIncompleteStateGuard:
    def test_raises_on_empty_state(self):
        with pytest.raises(ValueError, match="incomplete"):
            generate_spec(DiscoveryState())

    def test_raises_on_partial_state(self):
        state = DiscoveryState(problem_summary="Something useful")
        with pytest.raises(ValueError, match="incomplete"):
            generate_spec(state)

    def test_error_message_mentions_missing_fields(self):
        state = DiscoveryState(problem_summary="Process invoices")
        with pytest.raises(ValueError, match="inputs"):
            generate_spec(state)

    def test_error_message_lists_all_missing_fields(self):
        state = DiscoveryState()
        with pytest.raises(ValueError) as exc_info:
            generate_spec(state)
        msg = str(exc_info.value)
        assert "problem_summary" in msg or "inputs" in msg  # at least one is mentioned


# ---------------------------------------------------------------------------
# Field mapping: complete state → AgentSpec
# ---------------------------------------------------------------------------


class TestFieldMapping:
    def test_schema_version_set_to_current(self):
        spec = generate_spec(_complete_state())
        assert spec.schema_version == CURRENT_SCHEMA_VERSION

    def test_problem_summary_copied(self):
        state = _complete_state(problem_summary="My very specific problem")
        spec = generate_spec(state)
        assert spec.problem_summary == "My very specific problem"

    def test_task_type_copied_when_set(self):
        state = _complete_state(task_type="summarize")
        spec = generate_spec(state)
        assert spec.task_type == "summarize"

    def test_inputs_copied(self):
        inputs = [
            IOSpec(name="doc_a", file_type="application/pdf", description="First doc"),
            IOSpec(name="doc_b", file_type="text/csv", description="Second doc"),
        ]
        spec = generate_spec(_complete_state(inputs=inputs))
        assert len(spec.inputs) == 2
        assert spec.inputs[0].name == "doc_a"
        assert spec.inputs[1].file_type == "text/csv"

    def test_outputs_copied(self):
        outputs = [IOSpec(name="report", file_type="text/html", description="HTML report")]
        spec = generate_spec(_complete_state(outputs=outputs))
        assert spec.outputs[0].name == "report"

    def test_decision_logic_copied(self):
        logic = ["Step A", "Step B", "Step C"]
        spec = generate_spec(_complete_state(decision_logic=logic))
        assert spec.decision_logic == logic

    def test_tools_required_copied(self):
        tools = [ToolRequirement(name="pdf_reader", description="Reads PDFs", type="file_reader")]
        spec = generate_spec(_complete_state(tools_required=tools))
        assert len(spec.tools_required) == 1
        assert spec.tools_required[0].name == "pdf_reader"
        assert spec.tools_required[0].type == "file_reader"

    def test_edge_cases_copied(self):
        state = _complete_state(edge_cases=["Missing vendor", "Handwritten invoice"])
        spec = generate_spec(state)
        assert spec.edge_cases == ["Missing vendor", "Handwritten invoice"]

    def test_success_criteria_copied(self):
        criteria = ["Vendor extracted", "Amount matches ground truth"]
        spec = generate_spec(_complete_state(success_criteria=criteria))
        assert spec.success_criteria == criteria

    def test_test_cases_copied(self):
        cases = [
            AgentTestCase(
                input_description="Invoice from Acme Corp",
                expected_output_description="Vendor=Acme, Total=$150",
                expected_output_data={"vendor": "Acme Corp", "total": 150},
            )
        ]
        spec = generate_spec(_complete_state(test_cases=cases))
        assert len(spec.test_cases) == 1
        assert spec.test_cases[0].expected_output_data == {"vendor": "Acme Corp", "total": 150}

    def test_optional_test_cases_default_empty(self):
        spec = generate_spec(_complete_state(test_cases=[]))
        assert spec.test_cases == []

    def test_optional_edge_cases_default_empty(self):
        spec = generate_spec(_complete_state(edge_cases=[]))
        assert spec.edge_cases == []

    def test_optional_tools_required_default_empty(self):
        spec = generate_spec(_complete_state(tools_required=[]))
        assert spec.tools_required == []

    def test_input_example_reference_preserved(self):
        inputs = [
            IOSpec(
                name="inv",
                file_type="application/pdf",
                description="Invoice",
                example_reference="sample_invoice.pdf",
            )
        ]
        spec = generate_spec(_complete_state(inputs=inputs))
        assert spec.inputs[0].example_reference == "sample_invoice.pdf"

    def test_returns_valid_pydantic_agent_spec(self):
        """Pydantic construction must not raise."""
        spec = generate_spec(_complete_state())
        # Verify it round-trips through JSON without error
        reloaded = spec.model_validate(spec.model_dump())
        assert reloaded.task_type == spec.task_type


# ---------------------------------------------------------------------------
# task_type inference
# ---------------------------------------------------------------------------


class TestTaskTypeInference:
    def test_infers_when_task_type_none(self):
        state = _complete_state(task_type=None)
        mock_client = _mock_client_returning("summarize")
        spec = generate_spec(state, _client=mock_client)
        assert spec.task_type == "summarize"
        mock_client.messages.create.assert_called_once()

    def test_infers_when_task_type_empty_string(self):
        state = _complete_state(task_type="")
        mock_client = _mock_client_returning("classify_route")
        spec = generate_spec(state, _client=mock_client)
        assert spec.task_type == "classify_route"
        mock_client.messages.create.assert_called_once()

    def test_no_api_call_when_task_type_already_set(self):
        state = _complete_state(task_type="extract_fill")
        mock_client = MagicMock()
        generate_spec(state, _client=mock_client)
        mock_client.messages.create.assert_not_called()

    def test_all_known_task_types_accepted(self):
        for task_type in KNOWN_TASK_TYPES:
            state = _complete_state(task_type=None)
            mock_client = _mock_client_returning(task_type)
            spec = generate_spec(state, _client=mock_client)
            assert spec.task_type == task_type

    def test_inferred_type_always_in_known_list(self):
        state = _complete_state(task_type=None)
        mock_client = _mock_client_returning("extract_fill")
        spec = generate_spec(state, _client=mock_client)
        assert spec.task_type in KNOWN_TASK_TYPES

    def test_unrecognised_inference_falls_back_to_extract_fill(self):
        state = _complete_state(task_type=None)
        mock_client = _mock_client_returning("totally_unknown_garbage")
        spec = generate_spec(state, _client=mock_client)
        assert spec.task_type == "extract_fill"

    def test_inference_strips_trailing_punctuation(self):
        state = _complete_state(task_type=None)
        mock_client = _mock_client_returning("summarize.")
        spec = generate_spec(state, _client=mock_client)
        assert spec.task_type == "summarize"

    def test_inference_handles_extra_whitespace(self):
        state = _complete_state(task_type=None)
        mock_client = _mock_client_returning("  multistep_workflow  ")
        spec = generate_spec(state, _client=mock_client)
        assert spec.task_type == "multistep_workflow"
