"""
ClassifyRoute template: classifies an input message or document and routes it to
a downstream action or output bucket.
"""

from __future__ import annotations

import json
import re
import textwrap
from typing import Optional

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, FewShotExample, Template, ToolDefinition

# Maps the common human-readable label to the canonical JSON key name
_KEY_ALIASES: dict[str, str] = {
    "category": "issue_category",
    "team": "assigned_team",
}


class ClassifyRouteTemplate(Template):
    """
    Handles classification and routing tasks: read an input, assign it to a
    category, and surface the routing decision as structured JSON output.

    Minimum viable spec:
    - At least one input (the document or message to classify).
    - At least one output (the classification result).
    - At least two decision_logic steps (a classify step and a route/output step).
    """

    template_id = "classify_route"
    applicable_task_types = [
        "classify_route",
        "classification",
        "routing",
        "categorisation",
        "triage",
    ]

    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        errors: list[str] = []

        if spec.task_type not in self.applicable_task_types:
            errors.append(
                f"task_type '{spec.task_type}' is not handled by ClassifyRouteTemplate. "
                f"Expected one of: {self.applicable_task_types}"
            )

        if not spec.problem_summary.strip():
            errors.append(
                "problem_summary is empty — cannot construct a meaningful system prompt."
            )

        if not spec.inputs:
            errors.append("inputs is empty — classification requires at least one input.")

        if not spec.outputs:
            errors.append("outputs is empty — classification requires at least one output.")

        if len(spec.decision_logic) < 2:
            errors.append(
                "decision_logic must have at least 2 steps — "
                "a classification step and a routing/output step."
            )

        return (len(errors) == 0, errors)

    def build(self, spec: AgentSpec) -> AgentConfig:
        ok, errors = self.validate(spec)
        if not ok:
            raise ValueError(
                "ClassifyRouteTemplate cannot build from this spec:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

        return AgentConfig(
            system_prompt=self._build_system_prompt(spec),
            tools=self._build_tools(spec),
            few_shot_examples=self._build_few_shot_examples(spec),
            metadata={
                "template_id": self.template_id,
                "task_type": spec.task_type,
                "schema_version": spec.schema_version,
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_system_prompt(self, spec: AgentSpec) -> str:
        sections: list[str] = []

        sections.append(
            f"You are a precise classification and routing agent.\n\n"
            f"Your task: {spec.problem_summary}"
        )

        if spec.inputs:
            input_lines = "\n".join(
                f"  - **{inp.name}** ({inp.file_type}): {inp.description}"
                for inp in spec.inputs
            )
            sections.append(f"## Inputs You Will Receive\n{input_lines}")

        if spec.outputs:
            output_lines = "\n".join(
                f"  - **{out.name}** ({out.file_type}): {out.description}"
                for out in spec.outputs
            )
            sections.append(f"## Output You Must Produce\n{output_lines}")

        if spec.decision_logic:
            numbered = "\n".join(
                f"  {i + 1}. {step}" for i, step in enumerate(spec.decision_logic)
            )
            sections.append(f"## Classification Rules (follow in order)\n{numbered}")

        if spec.edge_cases:
            edge_lines = "\n".join(f"  - {case}" for case in spec.edge_cases)
            sections.append(f"## Edge Cases to Handle\n{edge_lines}")

        if spec.success_criteria:
            criteria_lines = "\n".join(f"  - {c}" for c in spec.success_criteria)
            sections.append(f"## Success Criteria\n{criteria_lines}")

        sections.append(
            textwrap.dedent("""\
                ## General Instructions
                - Return ONLY the fields specified in the output section above. Do not add summaries, counts, totals, metadata, status fields, or any key not explicitly requested. Every key in your JSON response must correspond directly to a field the user asked for. If you are tempted to add a helpful extra field, do not — omit it entirely.
                - Classify based only on what is explicitly stated in the message.
                - Respond with a single JSON object and nothing else. Do NOT return CSV, include a header row, or put multiple fields inside one string.
                - Output a single valid JSON object with keys matching the output fields.
                - Do not add fields that were not specified.
                - If the message is ambiguous, choose the closest matching category and note the ambiguity in an '_notes' key.""")
        )

        return "\n\n".join(sections)

    def _build_tools(self, spec: AgentSpec) -> list[ToolDefinition]:
        tools: list[ToolDefinition] = []
        for req in spec.tools_required:
            tools.append(
                ToolDefinition(
                    name=req.name,
                    description=req.description,
                    input_schema={
                        "type": "object",
                        "properties": {
                            "input": {
                                "type": "string",
                                "description": f"Input for the {req.name} tool.",
                            }
                        },
                        "required": ["input"],
                    },
                )
            )
        return tools

    def _build_few_shot_examples(self, spec: AgentSpec) -> list[FewShotExample]:
        examples: list[FewShotExample] = []

        for tc in spec.test_cases:
            human_parts = [
                f"Please classify the following and return valid JSON:\n\n{tc.input_description}"
            ]
            if tc.input_file_ref:
                human_parts.append(f"(Source: {tc.input_file_ref})")
            human_turn = "\n".join(human_parts)

            if tc.expected_output_data is not None:
                assistant_turn = json.dumps(tc.expected_output_data, indent=2)
            else:
                parsed = _parse_classification_description(tc.expected_output_description)
                assistant_turn = (
                    json.dumps(parsed, indent=2)
                    if parsed is not None
                    else tc.expected_output_description
                )

            examples.append(FewShotExample(input=human_turn, output=assistant_turn))

        return examples


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _parse_classification_description(text: str) -> Optional[dict]:
    """
    Parse "Key: Value, Key: Value" strings into a dict with normalised keys.

    Handles comma-separated and newline-separated formats. Applies _KEY_ALIASES
    so that e.g. "Category" maps to "issue_category" and "Team" to "assigned_team".
    Returns None when fewer than two key:value pairs are found.
    """
    for separator in (",", "\n"):
        parts = [p.strip() for p in text.split(separator) if p.strip()]
        result: dict[str, str] = {}
        for part in parts:
            if ":" not in part:
                continue
            label, _, value = part.partition(":")
            label = label.strip()
            value = value.strip()
            if not label or not value:
                continue
            key = re.sub(r"\s+", "_", label.lower())
            key = _KEY_ALIASES.get(key, key)
            result[key] = value
        if len(result) >= 2:
            return result

    return None
