"""Tests for the SummarizeTemplate and its integration with the Builder."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.builder import Builder
from core.spec_schema import AgentSpec, AgentTestCase, IOSpec
from storage.db import get_db
from storage.models import Base, GeneratedAgent, Spec
from templates.summarize import SummarizeTemplate


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def template() -> SummarizeTemplate:
    return SummarizeTemplate()


@pytest.fixture
def valid_spec() -> AgentSpec:
    return AgentSpec(
        task_type="summarize",
        problem_summary="Produce a structured summary of contract PDFs for legal review.",
        inputs=[
            IOSpec(
                name="contract_pdf",
                file_type="application/pdf",
                description="The contract document to summarise.",
            )
        ],
        outputs=[
            IOSpec(
                name="summary",
                file_type="application/json",
                description="Structured summary with key points and action items.",
            )
        ],
        decision_logic=[
            "Identify the parties involved and the contract type.",
            "Extract the key obligations of each party.",
            "Note any payment terms, deadlines, or financial commitments.",
            "Identify termination conditions and notice periods.",
            "Flag any unusual, one-sided, or potentially problematic clauses.",
        ],
        success_criteria=[
            "All six sections are correctly identified.",
            "Unusual clauses are flagged with a brief explanation.",
        ],
    )


def _make_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return Session()


@pytest.fixture
def test_db_session():
    session = _make_db()
    yield session
    session.close()


@pytest.fixture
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


# ---------------------------------------------------------------------------
# validate() tests
# ---------------------------------------------------------------------------


class TestSummarizeValidate:
    def test_passes_on_complete_spec(self, template, valid_spec):
        ok, errors = template.validate(valid_spec)
        assert ok is True
        assert errors == []

    def test_fails_with_wrong_task_type(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "extract_fill"})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("task_type" in e for e in errors)

    def test_fails_with_empty_problem_summary(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"problem_summary": "   "})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("problem_summary" in e for e in errors)

    def test_fails_with_no_inputs(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"inputs": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("inputs" in e for e in errors)

    def test_fails_with_no_outputs(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"outputs": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("outputs" in e for e in errors)

    def test_fails_with_no_decision_logic(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"decision_logic": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("decision_logic" in e for e in errors)

    def test_fails_with_no_success_criteria(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"success_criteria": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("success_criteria" in e for e in errors)

    def test_accepts_all_applicable_task_types(self, template, valid_spec):
        for task_type in template.applicable_task_types:
            spec = valid_spec.model_copy(update={"task_type": task_type})
            ok, errors = template.validate(spec)
            assert ok is True, f"validate() failed for task_type={task_type!r}: {errors}"

    def test_returns_multiple_errors_at_once(self, template):
        spec = AgentSpec(
            task_type="summarize",
            problem_summary="",
            inputs=[],
            outputs=[],
            decision_logic=[],
            success_criteria=[],
        )
        ok, errors = template.validate(spec)
        assert ok is False
        assert len(errors) >= 4  # problem_summary, inputs, outputs, decision_logic, success_criteria


# ---------------------------------------------------------------------------
# build() tests
# ---------------------------------------------------------------------------


class TestSummarizeBuild:
    def test_returns_agent_config(self, template, valid_spec):
        from templates.base import AgentConfig
        config = template.build(valid_spec)
        assert isinstance(config, AgentConfig)

    def test_system_prompt_contains_summarisation_rules(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Summarisation Rules" in config.system_prompt

    def test_system_prompt_contains_key_points(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "key_points" in config.system_prompt

    def test_system_prompt_contains_action_items(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "action_items" in config.system_prompt

    def test_system_prompt_contains_sentiment(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "sentiment" in config.system_prompt

    def test_system_prompt_contains_output_format_block(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Output Format Instructions" in config.system_prompt

    def test_system_prompt_contains_general_instructions(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "General Instructions" in config.system_prompt

    def test_system_prompt_contains_role(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "summarisation agent" in config.system_prompt

    def test_system_prompt_contains_problem_summary(self, template, valid_spec):
        config = template.build(valid_spec)
        assert valid_spec.problem_summary in config.system_prompt

    def test_system_prompt_includes_decision_logic_steps(self, template, valid_spec):
        config = template.build(valid_spec)
        for step in valid_spec.decision_logic:
            assert step in config.system_prompt

    def test_metadata_sets_template_id(self, template, valid_spec):
        config = template.build(valid_spec)
        assert config.metadata["template_id"] == "summarize"

    def test_metadata_sets_task_type(self, template, valid_spec):
        config = template.build(valid_spec)
        assert config.metadata["task_type"] == "summarize"

    def test_build_raises_on_invalid_spec(self, template, valid_spec):
        bad_spec = valid_spec.model_copy(update={"decision_logic": []})
        with pytest.raises(ValueError, match="SummarizeTemplate cannot build"):
            template.build(bad_spec)

    def test_system_prompt_does_not_contain_extraction_rules(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Extraction Rules" not in config.system_prompt

    def test_edge_cases_included_when_present(self, template, valid_spec):
        spec = valid_spec.model_copy(update={
            "edge_cases": ["Document may be in Spanish", "Tables may be missing"]
        })
        config = template.build(spec)
        assert "Edge Cases to Handle" in config.system_prompt
        assert "Document may be in Spanish" in config.system_prompt

    def test_edge_cases_section_absent_when_empty(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"edge_cases": []})
        config = template.build(spec)
        assert "Edge Cases to Handle" not in config.system_prompt

    def test_success_criteria_included(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Success Criteria" in config.system_prompt
        assert valid_spec.success_criteria[0] in config.system_prompt

    def test_tools_built_from_tools_required(self, template, valid_spec):
        from core.spec_schema import ToolRequirement
        spec = valid_spec.model_copy(update={
            "tools_required": [
                ToolRequirement(name="doc_reader", description="Reads documents.", type="file_reader")
            ]
        })
        config = template.build(spec)
        assert len(config.tools) == 1
        assert config.tools[0].name == "doc_reader"

    def test_few_shot_examples_built_from_test_cases(self, template, valid_spec):
        spec = valid_spec.model_copy(update={
            "test_cases": [
                AgentTestCase(
                    input_description="A contract between Acme and Beta.",
                    expected_output_data={
                        "summary": "Short contract summary.",
                        "key_points": ["Point 1"],
                        "action_items": [],
                        "sentiment": "neutral",
                        "word_count_original": 500,
                        "word_count_summary": 50,
                    },
                    expected_output_description="",
                )
            ]
        })
        config = template.build(spec)
        assert len(config.few_shot_examples) == 1
        assert "Acme" in config.few_shot_examples[0].input
        assert "Short contract summary." in config.few_shot_examples[0].output

    def test_few_shot_example_with_no_expected_data_uses_placeholder(
        self, template, valid_spec
    ):
        spec = valid_spec.model_copy(update={
            "test_cases": [
                AgentTestCase(
                    input_description="A contract between parties X and Y.",
                    expected_output_data=None,
                    expected_output_description="Summary of the X-Y contract.",
                )
            ]
        })
        config = template.build(spec)
        assert len(config.few_shot_examples) == 1
        # Placeholder JSON must still be valid JSON
        import json
        output = json.loads(config.few_shot_examples[0].output)
        assert "summary" in output
        assert "key_points" in output


# ---------------------------------------------------------------------------
# Builder routing tests
# ---------------------------------------------------------------------------


class TestBuilderRouting:
    def test_builder_routes_summarize_to_summarize_template(self, valid_spec):
        builder = Builder()
        config = builder.build(valid_spec)
        assert config.metadata["template_id"] == "summarize"

    def test_builder_routes_digest_to_summarize_template(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "digest"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "summarize"

    def test_builder_routes_meeting_notes_to_summarize_template(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "meeting_notes"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "summarize"

    def test_builder_routes_contract_review_to_summarize_template(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "contract_review"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "summarize"

    def test_builder_routes_summarise_british_spelling(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "summarise"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "summarize"


# ---------------------------------------------------------------------------
# spec_generator inference prompt tests
# ---------------------------------------------------------------------------


class TestSpecGeneratorInferencePrompt:
    def test_inference_prompt_contains_summarize_category(self):
        from unittest.mock import MagicMock
        from core.spec_generator import _infer_task_type
        from core.discovery_agent import DiscoveryState

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="summarize")]
        mock_client.messages.create.return_value = mock_response

        state = DiscoveryState(
            problem_summary="Summarise meeting notes into a structured digest.",
            decision_logic=["Read the notes", "Extract decisions"],
        )
        _infer_task_type(state, _client=mock_client)

        call_kwargs = mock_client.messages.create.call_args
        prompt = call_kwargs[1]["messages"][0]["content"]
        assert "summarize" in prompt

    def test_inference_prompt_describes_summarize_as_digest_or_overview(self):
        from unittest.mock import MagicMock
        from core.spec_generator import _infer_task_type
        from core.discovery_agent import DiscoveryState

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="summarize")]
        mock_client.messages.create.return_value = mock_response

        state = DiscoveryState(
            problem_summary="Summarise contracts.",
            decision_logic=["Read", "Summarise"],
        )
        _infer_task_type(state, _client=mock_client)

        prompt = mock_client.messages.create.call_args[1]["messages"][0]["content"]
        # The description should include at least one of these words
        assert any(word in prompt for word in ("digest", "summary", "overview", "structured"))


# ---------------------------------------------------------------------------
# API endpoint integration tests
# ---------------------------------------------------------------------------

_SUMMARIZE_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "summarize",
    "problem_summary": "Summarise contract PDFs into a structured digest.",
    "inputs": [
        {"name": "contract", "file_type": "application/pdf", "description": "Contract PDF."}
    ],
    "outputs": [
        {"name": "digest", "file_type": "application/json", "description": "Structured summary."}
    ],
    "decision_logic": [
        "Identify the parties and contract type.",
        "Extract key obligations and payment terms.",
        "Flag unusual clauses.",
    ],
    "tools_required": [],
    "edge_cases": [],
    "success_criteria": ["All sections identified.", "Unusual clauses flagged."],
    "test_cases": [],
    "expected_output_fields": [],
}

_MEETING_NOTES_SPEC_DATA = {
    **_SUMMARIZE_SPEC_DATA,
    "task_type": "meeting_notes",
    "problem_summary": "Summarise board meeting notes into a structured digest with action items.",
    "success_criteria": ["All agenda items captured.", "Action items identified."],
}


class TestSummarizeBuildEndpoint:
    def _setup_project_with_spec(self, test_client, test_db_session, spec_data: dict) -> str:
        proj = test_client.post("/api/v1/projects", json={"name": "Contract Summariser"}).json()
        project_id = proj["id"]

        spec_row = Spec(project_id=project_id, spec_data=spec_data, version=1)
        test_db_session.add(spec_row)
        test_db_session.commit()
        return project_id

    def test_build_succeeds_with_summarize_spec(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _SUMMARIZE_SPEC_DATA
        )

        resp = test_client.post(f"/api/v1/projects/{project_id}/build")

        assert resp.status_code in (200, 201)
        data = resp.json()
        assert data["template_id"] == "summarize"
        assert "Summarisation Rules" in data["system_prompt"]
        assert "key_points" in data["system_prompt"]

    def test_build_succeeds_with_meeting_notes_task_type(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _MEETING_NOTES_SPEC_DATA
        )

        resp = test_client.post(f"/api/v1/projects/{project_id}/build")

        assert resp.status_code in (200, 201)
        data = resp.json()
        assert data["template_id"] == "summarize"
        assert "summarisation agent" in data["system_prompt"].lower()

    def test_built_agent_is_retrievable_via_agent_endpoint(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _SUMMARIZE_SPEC_DATA
        )
        test_client.post(f"/api/v1/projects/{project_id}/build")

        resp = test_client.get(f"/api/v1/projects/{project_id}/agent")

        assert resp.status_code == 200
        agent = resp.json()
        assert agent["metadata"]["template_id"] == "summarize"

    def test_agent_summary_reflects_summarize_template(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _SUMMARIZE_SPEC_DATA
        )
        test_client.post(f"/api/v1/projects/{project_id}/build")

        resp = test_client.get(f"/api/v1/projects/{project_id}/agent/summary")

        assert resp.status_code == 200
        summary = resp.json()
        assert summary["template_id"] == "summarize"
        assert summary["task_type"] == "summarize"
