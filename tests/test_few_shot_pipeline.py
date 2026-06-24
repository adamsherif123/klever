"""
End-to-end deterministic tests for the test_cases → few_shot_examples → _build_messages
pipeline across all four templates. No Anthropic API calls.
"""

from __future__ import annotations

import json

import pytest

from core.sandbox import _build_messages
from core.spec_schema import AgentSpec, AgentTestCase, IOSpec
from templates.base import AgentConfig
from templates.classify_route import ClassifyRouteTemplate
from templates.extract_fill import ExtractFillTemplate
from templates.multistep_workflow import MultistepWorkflowTemplate
from templates.summarize import SummarizeTemplate


# ---------------------------------------------------------------------------
# Minimal spec factories — one per template (pass validate())
# ---------------------------------------------------------------------------

_TC_WITH_DATA = AgentTestCase(
    input_description="Sample invoice from Acme Corp, total $500.",
    expected_output_description="vendor=Acme Corp, total=500",
    expected_output_data={"vendor": "Acme Corp", "total": "500"},
)

_TC_DESC_ONLY = AgentTestCase(
    input_description="A short email from a customer.",
    expected_output_description="category=billing, team=Finance",
)


def _extract_fill_spec() -> AgentSpec:
    return AgentSpec(
        task_type="extract_fill",
        problem_summary="Extract vendor and total from invoices.",
        inputs=[IOSpec(name="invoice", file_type="application/pdf", description="Invoice PDF.")],
        outputs=[IOSpec(name="result", file_type="application/json", description="Extracted data.")],
        decision_logic=["Extract vendor name.", "Extract total amount."],
        success_criteria=["All fields present."],
        test_cases=[_TC_WITH_DATA],
    )


def _classify_route_spec() -> AgentSpec:
    return AgentSpec(
        task_type="classify_route",
        problem_summary="Classify support emails and route them.",
        inputs=[IOSpec(name="email", file_type="text/plain", description="Customer email.")],
        outputs=[IOSpec(name="result", file_type="application/json", description="Routing decision.")],
        decision_logic=["Classify the email topic.", "Route to the correct team."],
        success_criteria=["Email routed correctly."],
        test_cases=[_TC_DESC_ONLY],
    )


def _summarize_spec() -> AgentSpec:
    return AgentSpec(
        task_type="summarize",
        problem_summary="Summarise research reports.",
        inputs=[IOSpec(name="report", file_type="application/pdf", description="Research report.")],
        outputs=[IOSpec(name="summary", file_type="application/json", description="Structured summary.")],
        decision_logic=["Identify the main findings."],
        success_criteria=["Summary captures key points."],
        test_cases=[_TC_WITH_DATA],
    )


def _multistep_spec() -> AgentSpec:
    return AgentSpec(
        task_type="multistep_workflow",
        problem_summary="Score candidates and draft a response email.",
        inputs=[IOSpec(name="cv", file_type="application/pdf", description="Candidate CV.")],
        outputs=[IOSpec(name="result", file_type="application/json", description="Score and email.")],
        decision_logic=[
            "Extract candidate details from CV.",
            "Score against rubric: experience, skills, education.",
            "Draft a personalised response email based on the score.",
        ],
        success_criteria=["All candidates scored and emailed."],
        test_cases=[_TC_WITH_DATA],
    )


# ---------------------------------------------------------------------------
# Parametrised fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=[
    ("extract_fill", ExtractFillTemplate, _extract_fill_spec),
    ("classify_route", ClassifyRouteTemplate, _classify_route_spec),
    ("summarize", SummarizeTemplate, _summarize_spec),
    ("multistep_workflow", MultistepWorkflowTemplate, _multistep_spec),
])
def template_and_spec(request):
    name, cls, factory = request.param
    return name, cls(), factory()


# ---------------------------------------------------------------------------
# 3a-i: few_shot_examples produced from test_cases
# ---------------------------------------------------------------------------


class TestFewShotExamplesFromTestCases:
    def test_few_shot_examples_nonempty_when_test_cases_present(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        assert len(config.few_shot_examples) > 0

    def test_few_shot_example_count_matches_test_cases(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        assert len(config.few_shot_examples) == len(spec.test_cases)

    def test_few_shot_example_input_contains_test_case_description(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        example = config.few_shot_examples[0]
        assert spec.test_cases[0].input_description in example.input

    def test_no_test_cases_produces_empty_few_shot_examples(self, template_and_spec):
        _, template, spec = template_and_spec
        spec.test_cases = []
        config = template.build(spec)
        assert config.few_shot_examples == []

    def test_extract_fill_uses_structured_output_when_available(self):
        template = ExtractFillTemplate()
        spec = _extract_fill_spec()
        config = template.build(spec)
        parsed = json.loads(config.few_shot_examples[0].output)
        assert parsed["vendor"] == "Acme Corp"


# ---------------------------------------------------------------------------
# 3a-ii: _build_messages wiring
# ---------------------------------------------------------------------------


class TestBuildMessages:
    def test_length_is_two_times_examples_plus_one(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        messages = _build_messages(config, "process this document")
        n = len(config.few_shot_examples)
        assert len(messages) == 2 * n + 1

    def test_final_message_is_the_user_message(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        messages = _build_messages(config, "process this document")
        assert messages[-1] == {"role": "user", "content": "process this document"}

    def test_messages_alternate_user_assistant(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        messages = _build_messages(config, "x")
        expected_roles = []
        for _ in config.few_shot_examples:
            expected_roles.extend(["user", "assistant"])
        expected_roles.append("user")
        assert [m["role"] for m in messages] == expected_roles

    def test_few_shot_user_turn_content_in_messages(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        messages = _build_messages(config, "x")
        # First few-shot user turn is messages[0]
        assert config.few_shot_examples[0].input in messages[0]["content"]

    def test_few_shot_assistant_turn_content_in_messages(self, template_and_spec):
        _, template, spec = template_and_spec
        config = template.build(spec)
        messages = _build_messages(config, "x")
        # First few-shot assistant turn is messages[1]
        assert messages[1]["content"] == config.few_shot_examples[0].output

    def test_no_examples_produces_single_message(self, template_and_spec):
        _, template, spec = template_and_spec
        spec.test_cases = []
        config = template.build(spec)
        messages = _build_messages(config, "go")
        assert messages == [{"role": "user", "content": "go"}]
