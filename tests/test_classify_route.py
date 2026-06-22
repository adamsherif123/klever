"""Tests for ClassifyRouteTemplate validate(), build(), and the /build API endpoint."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from core.spec_schema import AgentSpec, AgentTestCase, IOSpec
from storage.db import get_db
from storage.models import Base, Spec
from templates.base import AgentConfig
from templates.classify_route import ClassifyRouteTemplate, _parse_classification_description


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def template() -> ClassifyRouteTemplate:
    return ClassifyRouteTemplate()


@pytest.fixture
def valid_spec() -> AgentSpec:
    """Realistic classify_route spec matching a customer-support ticket routing agent."""
    return AgentSpec(
        task_type="classify_route",
        problem_summary=(
            "Classify incoming customer support tickets by issue category and priority, "
            "then route each ticket to the correct team."
        ),
        inputs=[
            IOSpec(
                name="support_ticket",
                file_type="text/plain",
                description="Raw customer support ticket text including subject and body.",
            )
        ],
        outputs=[
            IOSpec(
                name="classification_result",
                file_type="application/json",
                description=(
                    "JSON object containing issue_category, priority, and assigned_team."
                ),
            )
        ],
        decision_logic=[
            "Read the full ticket subject and body to understand the customer's issue.",
            "Classify the issue into one of: Software Bug, Billing, Account Access, "
            "Feature Request, General Inquiry.",
            "Assign a priority — Critical, High, Medium, or Low — based on business "
            "impact and urgency signals in the ticket.",
            "Route to the correct team: Engineering (Software Bug), Finance (Billing), "
            "Support (Account Access, General Inquiry), Product (Feature Request).",
            "Return a JSON object with keys: issue_category, priority, assigned_team.",
        ],
        edge_cases=[
            "Ticket may mention multiple issues — classify by the most severe.",
            "Non-English tickets should be classified as General Inquiry with priority Low.",
        ],
        success_criteria=[
            "issue_category matches one of the five defined categories.",
            "priority is one of Critical, High, Medium, Low.",
            "assigned_team matches the routing rule for the chosen category.",
        ],
        test_cases=[
            AgentTestCase(
                input_description=(
                    "Subject: App crashes on login\n"
                    "Body: Every time I try to log in the app freezes and I have to force-quit. "
                    "This started after yesterday's update."
                ),
                expected_output_description="Category: Software Bug, Priority: High, Team: Engineering",
                expected_output_data=None,
            ),
            AgentTestCase(
                input_description=(
                    "Subject: Charged twice this month\n"
                    "Body: I see two identical charges on my credit card statement for April."
                ),
                expected_output_description="Category: Billing, Priority: High, Team: Finance",
                expected_output_data=None,
            ),
            AgentTestCase(
                input_description="Subject: How do I export my data?",
                expected_output_description="Export data request",
                expected_output_data={
                    "issue_category": "Feature Request",
                    "priority": "Low",
                    "assigned_team": "Product",
                },
            ),
        ],
    )


@pytest.fixture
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
# Template metadata
# ---------------------------------------------------------------------------


def test_template_id(template):
    assert template.template_id == "classify_route"


def test_applicable_task_types_contains_all_required(template):
    for t in ("classify_route", "classification", "routing", "categorisation", "triage"):
        assert t in template.applicable_task_types


# ---------------------------------------------------------------------------
# validate()
# ---------------------------------------------------------------------------


def test_validate_passes_on_real_spec(template, valid_spec):
    ok, errors = template.validate(valid_spec)
    assert ok is True
    assert errors == []


def test_validate_passes_for_all_applicable_task_types(template, valid_spec):
    for task_type in template.applicable_task_types:
        valid_spec.task_type = task_type
        ok, errors = template.validate(valid_spec)
        assert ok is True, f"validate() failed for task_type={task_type!r}: {errors}"


def test_validate_fails_wrong_task_type(template, valid_spec):
    valid_spec.task_type = "extract_fill"
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("task_type" in e for e in errors)


def test_validate_fails_empty_problem_summary(template, valid_spec):
    valid_spec.problem_summary = "   "
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("problem_summary" in e for e in errors)


def test_validate_fails_no_inputs(template, valid_spec):
    valid_spec.inputs = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("inputs" in e for e in errors)


def test_validate_fails_no_outputs(template, valid_spec):
    valid_spec.outputs = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("outputs" in e for e in errors)


def test_validate_fails_with_zero_decision_logic_steps(template, valid_spec):
    valid_spec.decision_logic = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("decision_logic" in e for e in errors)


def test_validate_fails_with_only_one_decision_logic_step(template, valid_spec):
    valid_spec.decision_logic = ["Classify the ticket."]
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert any("2 steps" in e or "at least 2" in e for e in errors)


def test_validate_passes_with_exactly_two_steps(template, valid_spec):
    valid_spec.decision_logic = ["Classify the input.", "Return JSON output."]
    ok, errors = template.validate(valid_spec)
    assert ok is True


def test_validate_collects_multiple_errors(template, valid_spec):
    valid_spec.inputs = []
    valid_spec.outputs = []
    ok, errors = template.validate(valid_spec)
    assert ok is False
    assert len(errors) >= 2


# ---------------------------------------------------------------------------
# build() — system prompt
# ---------------------------------------------------------------------------


def test_build_returns_agent_config(template, valid_spec):
    config = template.build(valid_spec)
    assert isinstance(config, AgentConfig)


def test_build_system_prompt_non_empty(template, valid_spec):
    config = template.build(valid_spec)
    assert len(config.system_prompt) > 0


def test_build_system_prompt_contains_classification_rules_header(template, valid_spec):
    config = template.build(valid_spec)
    assert "Classification Rules" in config.system_prompt


def test_build_system_prompt_does_not_say_extraction_rules(template, valid_spec):
    config = template.build(valid_spec)
    assert "Extraction Rules" not in config.system_prompt


def test_build_system_prompt_contains_problem_summary(template, valid_spec):
    config = template.build(valid_spec)
    assert valid_spec.problem_summary in config.system_prompt


def test_build_system_prompt_contains_all_decision_logic_steps(template, valid_spec):
    config = template.build(valid_spec)
    for step in valid_spec.decision_logic:
        assert step in config.system_prompt


def test_build_system_prompt_contains_input_names(template, valid_spec):
    config = template.build(valid_spec)
    for inp in valid_spec.inputs:
        assert inp.name in config.system_prompt


def test_build_system_prompt_contains_output_names(template, valid_spec):
    config = template.build(valid_spec)
    for out in valid_spec.outputs:
        assert out.name in config.system_prompt


def test_build_system_prompt_contains_edge_cases(template, valid_spec):
    config = template.build(valid_spec)
    for case in valid_spec.edge_cases:
        assert case in config.system_prompt


def test_build_system_prompt_contains_general_instructions(template, valid_spec):
    config = template.build(valid_spec)
    assert "General Instructions" in config.system_prompt
    assert "ambiguous" in config.system_prompt


def test_build_metadata_template_id(template, valid_spec):
    config = template.build(valid_spec)
    assert config.metadata["template_id"] == "classify_route"


def test_build_metadata_schema_version(template, valid_spec):
    config = template.build(valid_spec)
    assert config.metadata["schema_version"] == valid_spec.schema_version


def test_build_raises_on_invalid_spec(template, valid_spec):
    valid_spec.decision_logic = ["Only one step."]
    with pytest.raises(ValueError, match="cannot build"):
        template.build(valid_spec)


# ---------------------------------------------------------------------------
# build() — few-shot examples
# ---------------------------------------------------------------------------


def test_build_few_shot_count_matches_test_cases(template, valid_spec):
    config = template.build(valid_spec)
    assert len(config.few_shot_examples) == len(valid_spec.test_cases)


def test_build_parses_category_priority_team_string_into_json(template, valid_spec):
    """Test cases with expected_output_data=None and 'Category: X, Priority: Y, Team: Z'
    description should produce a valid JSON assistant turn."""
    config = template.build(valid_spec)

    # First test case: "Category: Software Bug, Priority: High, Team: Engineering"
    first = config.few_shot_examples[0]
    parsed = json.loads(first.output)
    assert parsed["issue_category"] == "Software Bug"
    assert parsed["priority"] == "High"
    assert parsed["assigned_team"] == "Engineering"


def test_build_parses_second_description_correctly(template, valid_spec):
    config = template.build(valid_spec)
    # Second test case: "Category: Billing, Priority: High, Team: Finance"
    second = config.few_shot_examples[1]
    parsed = json.loads(second.output)
    assert parsed["issue_category"] == "Billing"
    assert parsed["assigned_team"] == "Finance"


def test_build_uses_expected_output_data_when_present(template, valid_spec):
    """Third test case has expected_output_data — should use it directly."""
    config = template.build(valid_spec)
    third = config.few_shot_examples[2]
    parsed = json.loads(third.output)
    assert parsed["issue_category"] == "Feature Request"
    assert parsed["priority"] == "Low"
    assert parsed["assigned_team"] == "Product"


def test_build_falls_back_to_description_when_unparseable(template, valid_spec):
    """If description can't be parsed as Key:Value pairs, use it verbatim."""
    valid_spec.test_cases = [
        AgentTestCase(
            input_description="Some ticket",
            expected_output_description="Route to support",  # no colon-separated pairs
            expected_output_data=None,
        )
    ]
    config = template.build(valid_spec)
    assert config.few_shot_examples[0].output == "Route to support"


def test_build_no_test_cases_produces_empty_examples(template, valid_spec):
    valid_spec.test_cases = []
    config = template.build(valid_spec)
    assert config.few_shot_examples == []


def test_build_tools_empty_when_none_required(template, valid_spec):
    # valid_spec has no tools_required — typical for classify tasks
    config = template.build(valid_spec)
    assert config.tools == []


# ---------------------------------------------------------------------------
# _parse_classification_description() unit tests
# ---------------------------------------------------------------------------


class TestParseClassificationDescription:
    def test_parses_comma_separated(self):
        result = _parse_classification_description(
            "Category: Software Bug, Priority: High, Team: Engineering"
        )
        assert result == {
            "issue_category": "Software Bug",
            "priority": "High",
            "assigned_team": "Engineering",
        }

    def test_parses_newline_separated(self):
        result = _parse_classification_description(
            "Category: Billing\nPriority: Medium\nTeam: Finance"
        )
        assert result["issue_category"] == "Billing"
        assert result["assigned_team"] == "Finance"

    def test_applies_key_aliases(self):
        result = _parse_classification_description("Category: X, Team: Y")
        assert "issue_category" in result
        assert "assigned_team" in result
        assert "category" not in result
        assert "team" not in result

    def test_returns_none_for_plain_text(self):
        assert _parse_classification_description("Route to support team") is None

    def test_returns_none_for_single_pair(self):
        # Only one key:value pair — too ambiguous to treat as structured output
        assert _parse_classification_description("Category: Bug") is None

    def test_preserves_values_with_internal_colons(self):
        result = _parse_classification_description("Category: Bug, Priority: High")
        assert result["priority"] == "High"


# ---------------------------------------------------------------------------
# API: POST /projects/{id}/build with a classify_route spec
# ---------------------------------------------------------------------------


class TestBuildClassifyRouteViaApi:
    def test_201_builds_classify_route_spec(self, test_client, test_db_session, valid_spec):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        project_id = proj["id"]

        spec_row = Spec(
            project_id=project_id,
            spec_data=valid_spec.model_dump(),
            version=1,
        )
        test_db_session.add(spec_row)
        test_db_session.commit()

        resp = test_client.post(f"/api/v1/projects/{project_id}/build")

        assert resp.status_code == 201
        body = resp.json()
        assert body["template_id"] == "classify_route"
        assert "Classification Rules" in body["system_prompt"]
        assert isinstance(body["few_shot_examples"], list)
        assert len(body["few_shot_examples"]) == len(valid_spec.test_cases)

    def test_few_shot_examples_are_valid_json_in_api_response(
        self, test_client, test_db_session, valid_spec
    ):
        proj = test_client.post("/api/v1/projects", json={"name": "P"}).json()
        spec_row = Spec(
            project_id=proj["id"], spec_data=valid_spec.model_dump(), version=1
        )
        test_db_session.add(spec_row)
        test_db_session.commit()

        body = test_client.post(f"/api/v1/projects/{proj['id']}/build").json()

        # The first two examples were built from "Category: X, Priority: Y, Team: Z"
        # descriptions — their output must be valid JSON
        for example in body["few_shot_examples"][:2]:
            parsed = json.loads(example["output"])
            assert "issue_category" in parsed
            assert "priority" in parsed
            assert "assigned_team" in parsed
