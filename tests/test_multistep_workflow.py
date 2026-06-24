"""Tests for MultistepWorkflowTemplate and its integration with the Builder."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.builder import Builder
from core.spec_schema import AgentSpec, AgentTestCase, IOSpec
from storage.db import get_db
from storage.models import Base, Spec
from templates.base import AgentConfig
from templates.multistep_workflow import MultistepWorkflowTemplate


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def template() -> MultistepWorkflowTemplate:
    return MultistepWorkflowTemplate()


@pytest.fixture
def valid_spec() -> AgentSpec:
    """A complete 4-step multistep_workflow spec."""
    return AgentSpec(
        task_type="multistep_workflow",
        problem_summary=(
            "Read each job application, score the candidate against our criteria, "
            "determine the appropriate response type, and draft a personalised email."
        ),
        inputs=[
            IOSpec(
                name="application",
                file_type="text/plain",
                description="Job application letter and CV summary.",
            )
        ],
        outputs=[
            IOSpec(
                name="result",
                file_type="application/json",
                description=(
                    "Structured output with candidate name, score, match level, "
                    "and draft response email."
                ),
            )
        ],
        decision_logic=[
            "Extract the candidate's name, years of experience, team leadership history, "
            "B2B SaaS background, and stated salary expectation.",
            "Score the candidate out of 10 against the criteria: minimum 5 years experience "
            "(2 pts), B2B SaaS background (3 pts), led a team (3 pts), salary under £80k (2 pts).",
            "Classify the match level as Strong (8-10), Partial (5-7), or Poor (0-4) "
            "based on the score.",
            "Draft a personalised response email appropriate to the match level: "
            "interview invite for Strong, holding email for Partial, polite rejection for Poor.",
        ],
        success_criteria=[
            "Score reflects the four criteria correctly.",
            "Match level is consistent with the score.",
            "Draft email is addressed to the candidate by name and is appropriate to their outcome.",
        ],
    )


def _make_db_session():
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
    session = _make_db_session()
    yield session
    session.close()


@pytest.fixture
def test_client(test_db_session):
    def override():
        yield test_db_session

    app.dependency_overrides[get_db] = override
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# validate() tests
# ---------------------------------------------------------------------------


class TestMultistepValidate:
    def test_passes_on_complete_spec_with_three_or_more_steps(self, template, valid_spec):
        ok, errors = template.validate(valid_spec)
        assert ok is True
        assert errors == []

    def test_fails_with_two_decision_logic_steps(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"decision_logic": ["Step one.", "Step two."]})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("3" in e or "three" in e.lower() or "fewer" in e.lower() for e in errors)

    def test_fails_with_one_decision_logic_step(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"decision_logic": ["Only one step."]})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("decision_logic" in e for e in errors)

    def test_fails_with_empty_decision_logic(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"decision_logic": []})
        ok, errors = template.validate(spec)
        assert ok is False

    def test_fails_with_missing_inputs(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"inputs": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("inputs" in e for e in errors)

    def test_fails_with_missing_outputs(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"outputs": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("outputs" in e for e in errors)

    def test_fails_with_empty_problem_summary(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"problem_summary": "   "})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("problem_summary" in e for e in errors)

    def test_fails_with_no_success_criteria(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"success_criteria": []})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("success_criteria" in e for e in errors)

    def test_fails_with_wrong_task_type(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "extract_fill"})
        ok, errors = template.validate(spec)
        assert ok is False
        assert any("task_type" in e for e in errors)

    def test_accepts_all_applicable_task_types(self, template, valid_spec):
        for task_type in template.applicable_task_types:
            spec = valid_spec.model_copy(update={"task_type": task_type})
            ok, errors = template.validate(spec)
            assert ok is True, f"validate() failed for task_type={task_type!r}: {errors}"

    def test_collects_multiple_errors_at_once(self, template):
        spec = AgentSpec(
            task_type="multistep_workflow",
            problem_summary="",
            inputs=[],
            outputs=[],
            decision_logic=[],
            success_criteria=[],
        )
        ok, errors = template.validate(spec)
        assert ok is False
        assert len(errors) >= 4


# ---------------------------------------------------------------------------
# build() tests
# ---------------------------------------------------------------------------


class TestMultistepBuild:
    def test_returns_agent_config(self, template, valid_spec):
        config = template.build(valid_spec)
        assert isinstance(config, AgentConfig)

    def test_system_prompt_contains_workflow_steps_heading(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Workflow Steps" in config.system_prompt

    def test_system_prompt_contains_execute_in_order_instruction(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "execute in order" in config.system_prompt

    def test_system_prompt_contains_steps_key_instruction(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "_steps" in config.system_prompt

    def test_system_prompt_contains_workflow_complete_instruction(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "_workflow_complete" in config.system_prompt

    def test_system_prompt_formats_steps_with_step_n_prefix(self, template, valid_spec):
        config = template.build(valid_spec)
        for i in range(len(valid_spec.decision_logic)):
            assert f"Step {i + 1}:" in config.system_prompt

    def test_system_prompt_formats_steps_with_output_arrow_suffix(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "→ Output:" in config.system_prompt

    def test_system_prompt_contains_final_step(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Final Step:" in config.system_prompt

    def test_system_prompt_contains_problem_summary(self, template, valid_spec):
        config = template.build(valid_spec)
        assert valid_spec.problem_summary in config.system_prompt

    def test_system_prompt_contains_each_decision_logic_step(self, template, valid_spec):
        config = template.build(valid_spec)
        for step in valid_spec.decision_logic:
            assert step in config.system_prompt

    def test_system_prompt_contains_role(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "multi-step workflow agent" in config.system_prompt

    def test_system_prompt_contains_output_format_section(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Output Format Instructions" in config.system_prompt

    def test_system_prompt_contains_flat_json_instruction(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "flat JSON key-value pairs" in config.system_prompt
        assert "NEVER generate a CSV string" in config.system_prompt

    def test_system_prompt_contains_general_instructions(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "General Instructions" in config.system_prompt

    def test_system_prompt_includes_edge_cases_when_present(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"edge_cases": ["Application may be in French"]})
        config = template.build(spec)
        assert "Edge Cases to Handle" in config.system_prompt
        assert "Application may be in French" in config.system_prompt

    def test_system_prompt_omits_edge_cases_when_empty(self, template, valid_spec):
        spec = valid_spec.model_copy(update={"edge_cases": []})
        config = template.build(spec)
        assert "Edge Cases to Handle" not in config.system_prompt

    def test_system_prompt_includes_success_criteria(self, template, valid_spec):
        config = template.build(valid_spec)
        assert "Success Criteria" in config.system_prompt
        assert valid_spec.success_criteria[0] in config.system_prompt

    def test_metadata_sets_template_id(self, template, valid_spec):
        config = template.build(valid_spec)
        assert config.metadata["template_id"] == "multistep_workflow"

    def test_metadata_sets_task_type(self, template, valid_spec):
        config = template.build(valid_spec)
        assert config.metadata["task_type"] == "multistep_workflow"

    def test_build_raises_on_invalid_spec(self, template, valid_spec):
        bad_spec = valid_spec.model_copy(update={"decision_logic": ["only one step"]})
        with pytest.raises(ValueError, match="MultistepWorkflowTemplate cannot build"):
            template.build(bad_spec)

    def test_few_shot_example_uses_structured_output_when_available(self, template, valid_spec):
        spec = valid_spec.model_copy(update={
            "test_cases": [
                AgentTestCase(
                    input_description="Application from Jane Smith.",
                    expected_output_data={
                        "candidate_name": "Jane Smith",
                        "score": 9,
                        "match_level": "Strong",
                        "draft_email": "Dear Jane, we'd love to invite you to interview...",
                        "_steps": [
                            {"step": 1, "description": "Extract details", "result": "Jane Smith, 8 yrs"},
                        ],
                        "_workflow_complete": True,
                    },
                    expected_output_description="",
                )
            ]
        })
        config = template.build(spec)
        assert len(config.few_shot_examples) == 1
        parsed = json.loads(config.few_shot_examples[0].output)
        assert parsed["candidate_name"] == "Jane Smith"
        assert "_steps" in parsed

    def test_few_shot_example_with_no_expected_data_includes_steps_array(
        self, template, valid_spec
    ):
        spec = valid_spec.model_copy(update={
            "test_cases": [
                AgentTestCase(
                    input_description="Application from John Doe.",
                    expected_output_data=None,
                    expected_output_description="Strong match, invite to interview.",
                )
            ]
        })
        config = template.build(spec)
        assert len(config.few_shot_examples) == 1
        parsed = json.loads(config.few_shot_examples[0].output)
        assert "_steps" in parsed
        assert isinstance(parsed["_steps"], list)
        assert len(parsed["_steps"]) == len(spec.decision_logic)

    def test_few_shot_example_placeholder_steps_match_decision_logic_count(
        self, template, valid_spec
    ):
        spec = valid_spec.model_copy(update={
            "test_cases": [
                AgentTestCase(
                    input_description="Some input.",
                    expected_output_data=None,
                    expected_output_description="Some output.",
                )
            ]
        })
        config = template.build(spec)
        parsed = json.loads(config.few_shot_examples[0].output)
        assert len(parsed["_steps"]) == len(spec.decision_logic)

    def test_tools_built_from_tools_required(self, template, valid_spec):
        from core.spec_schema import ToolRequirement
        spec = valid_spec.model_copy(update={
            "tools_required": [
                ToolRequirement(name="crm_lookup", description="Looks up CRM data.", type="api")
            ]
        })
        config = template.build(spec)
        assert len(config.tools) == 1
        assert config.tools[0].name == "crm_lookup"

    def test_no_tools_when_tools_required_empty(self, template, valid_spec):
        config = template.build(valid_spec)
        assert config.tools == []


# ---------------------------------------------------------------------------
# Builder routing tests
# ---------------------------------------------------------------------------


class TestBuilderRouting:
    def test_routes_multistep_workflow_task_type(self, valid_spec):
        builder = Builder()
        config = builder.build(valid_spec)
        assert config.metadata["template_id"] == "multistep_workflow"

    def test_routes_draft_response_task_type(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "draft_response"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "multistep_workflow"

    def test_routes_pipeline_task_type(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "pipeline"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "multistep_workflow"

    def test_routes_extract_and_draft_task_type(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "extract_and_draft"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "multistep_workflow"

    def test_routes_analyse_and_act_task_type(self, valid_spec):
        spec = valid_spec.model_copy(update={"task_type": "analyse_and_act"})
        builder = Builder()
        config = builder.build(spec)
        assert config.metadata["template_id"] == "multistep_workflow"


# ---------------------------------------------------------------------------
# spec_generator inference prompt tests
# ---------------------------------------------------------------------------


class TestSpecGeneratorInferencePrompt:
    def test_inference_prompt_contains_multistep_workflow(self):
        from unittest.mock import MagicMock
        from core.spec_generator import _infer_task_type
        from core.discovery_agent import DiscoveryState

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="multistep_workflow")]
        mock_client.messages.create.return_value = mock_response

        state = DiscoveryState(
            problem_summary="Read applications, score them, draft response emails.",
            decision_logic=["Read", "Score", "Draft"],
        )
        _infer_task_type(state, _client=mock_client)

        prompt = mock_client.messages.create.call_args[1]["messages"][0]["content"]
        assert "multistep_workflow" in prompt

    def test_inference_prompt_describes_sequential_steps(self):
        from unittest.mock import MagicMock
        from core.spec_generator import _infer_task_type
        from core.discovery_agent import DiscoveryState

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="multistep_workflow")]
        mock_client.messages.create.return_value = mock_response

        state = DiscoveryState(
            problem_summary="Multi-step processing task.",
            decision_logic=["Step 1", "Step 2", "Step 3"],
        )
        _infer_task_type(state, _client=mock_client)

        prompt = mock_client.messages.create.call_args[1]["messages"][0]["content"]
        assert any(
            word in prompt
            for word in ("sequential", "step", "feeds", "draft", "analyse")
        )


# ---------------------------------------------------------------------------
# API endpoint integration tests
# ---------------------------------------------------------------------------

_MULTISTEP_SPEC_DATA = {
    "schema_version": "1.0",
    "task_type": "multistep_workflow",
    "problem_summary": (
        "Read each job application, score the candidate, determine match level, "
        "and draft a personalised response email."
    ),
    "inputs": [
        {
            "name": "application",
            "file_type": "text/plain",
            "description": "Job application letter and CV summary.",
        }
    ],
    "outputs": [
        {
            "name": "result",
            "file_type": "application/json",
            "description": "Score, match level, and draft email.",
        }
    ],
    "decision_logic": [
        "Extract candidate name, experience, team leadership, SaaS background, and salary expectation.",
        "Score the candidate out of 10 against the four criteria.",
        "Classify match level as Strong, Partial, or Poor based on the score.",
        "Draft a personalised response email appropriate to the match level.",
    ],
    "tools_required": [],
    "edge_cases": [],
    "success_criteria": [
        "Score reflects all four criteria.",
        "Draft email is addressed to the candidate by name.",
    ],
    "test_cases": [],
    "expected_output_fields": [],
}

_TWO_STEP_SPEC_DATA = {
    **_MULTISTEP_SPEC_DATA,
    "decision_logic": [
        "Extract candidate name.",
        "Draft a response.",
    ],
}


class TestMultistepBuildEndpoint:
    def _setup_project_with_spec(self, client, session, spec_data: dict) -> str:
        proj = client.post("/api/v1/projects", json={"name": "Application Screener"}).json()
        project_id = proj["id"]
        spec_row = Spec(project_id=project_id, spec_data=spec_data, version=1)
        session.add(spec_row)
        session.commit()
        return project_id

    def test_build_succeeds_with_multistep_workflow_spec(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _MULTISTEP_SPEC_DATA
        )
        resp = test_client.post(f"/api/v1/projects/{project_id}/build")

        assert resp.status_code in (200, 201)
        data = resp.json()
        assert data["template_id"] == "multistep_workflow"
        assert "Workflow Steps" in data["system_prompt"]
        assert "_workflow_complete" in data["system_prompt"]

    def test_build_fails_with_400_for_two_step_spec(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _TWO_STEP_SPEC_DATA
        )
        resp = test_client.post(f"/api/v1/projects/{project_id}/build")
        assert resp.status_code == 400

    def test_built_agent_is_retrievable(self, test_client, test_db_session):
        project_id = self._setup_project_with_spec(
            test_client, test_db_session, _MULTISTEP_SPEC_DATA
        )
        test_client.post(f"/api/v1/projects/{project_id}/build")

        resp = test_client.get(f"/api/v1/projects/{project_id}/agent")
        assert resp.status_code == 200
        assert resp.json()["metadata"]["template_id"] == "multistep_workflow"
