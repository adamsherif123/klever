"""
Summarize template: produces a structured digest of a longer input document.

Applicable for contracts, meeting notes, research reports, emails, legal
documents, medical records — any task where the output is a structured
prose summary rather than extracted key-value fields.
"""

from __future__ import annotations

import json
import textwrap

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, FewShotExample, Template, ToolDefinition

# Minimal placeholder used when a test case has no expected_output_data.
_PLACEHOLDER_OUTPUT: dict = {
    "summary": "[Summary of the document would appear here]",
    "key_points": [
        "[Key point 1]",
        "[Key point 2]",
        "[Key point 3]",
    ],
    "action_items": [],
    "sentiment": "neutral",
    "word_count_original": 0,
    "word_count_summary": 0,
    "_note": "Illustrative example — actual output is derived from the document.",
}

# Output schema description always appended after Summarisation Rules.
_OUTPUT_FORMAT_BLOCK = textwrap.dedent("""\
    ## Output Format Instructions
    Return your output as a single valid JSON object with the following structure:
    {
      "summary": string — the main summary content as specified,
      "key_points": array of strings — the most important points as a bullet list (3-7 items),
      "action_items": array of strings — any actions, decisions, or follow-ups identified (empty array if none),
      "sentiment": string — overall tone of the document: "positive", "neutral", "negative", or "mixed",
      "word_count_original": integer — approximate word count of the input document,
      "word_count_summary": integer — word count of the summary field
    }
    If the spec's decision_logic specifies a different output structure, follow the spec — the above is the default when not specified.
    IMPORTANT: All field values must be narrative prose strings — complete sentences or readable paragraphs. Do not return structured sub-objects, nested dicts, or individual named sub-fields as separate keys. For example, do not return {"employer": "...", "employee": "...", "role": "..."} — instead return {"parties": "This agreement is between Falcon Ridge Capital Ltd (Employer) and Dr Natalie Chen (Employee), appointed as Head of Quantitative Research."}. Consolidate all information for each section into a single readable string value.""")

_GENERAL_INSTRUCTIONS = textwrap.dedent("""\
    ## General Instructions
    - Return ONLY the fields specified in the output section above. Do not add summaries, counts, totals, metadata, status fields, or any key not explicitly requested. Every key in your JSON response must correspond directly to a field the user asked for. If you are tempted to add a helpful extra field, do not — omit it entirely.
    - Respond with a single JSON object and nothing else. Do NOT return CSV, include a header row, or put multiple fields inside one string.
    - Summarise only what is explicitly present in the document — do not infer, speculate, or add external knowledge.
    - Preserve the original meaning — do not introduce bias or change the intent of the source material.
    - If the document is too short to meaningfully summarise, return the full text as the summary and note this in a top-level '_notes' key.
    - If the document is in a language other than English, summarise in the same language unless the spec instructs otherwise.""")


class SummarizeTemplate(Template):
    """
    Handles summarisation tasks: read an input document and produce a structured
    digest with a prose summary, key points, action items, and metadata.

    Minimum viable spec:
    - Non-empty problem_summary.
    - At least one input (the source document).
    - At least one output (the summary).
    - At least one decision_logic step (the summarisation rule).
    - At least one success_criterion.
    """

    template_id = "summarize"
    applicable_task_types = [
        "summarize",
        "summarise",
        "summary",
        "digest",
        "condense",
        "extract_summary",
        "document_review",
        "report_summary",
        "meeting_notes",
        "contract_review",
        # Legacy names kept for backwards compatibility with existing records
        "summarization",
        "report_generation",
    ]

    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        errors: list[str] = []

        if spec.task_type not in self.applicable_task_types:
            errors.append(
                f"task_type '{spec.task_type}' is not handled by SummarizeTemplate. "
                f"Expected one of: {self.applicable_task_types}"
            )

        if not spec.problem_summary.strip():
            errors.append(
                "problem_summary is empty — cannot construct a meaningful system prompt."
            )

        if not spec.inputs:
            errors.append(
                "inputs is empty — summarisation requires at least one source document."
            )

        if not spec.outputs:
            errors.append(
                "outputs is empty — summarisation requires at least one output definition."
            )

        if not spec.decision_logic:
            errors.append(
                "decision_logic is empty — provide at least one summarisation rule or step."
            )

        if not spec.success_criteria:
            errors.append(
                "success_criteria is empty — provide at least one criterion so the agent "
                "knows what a good summary looks like."
            )

        return (len(errors) == 0, errors)

    def build(self, spec: AgentSpec) -> AgentConfig:
        ok, errors = self.validate(spec)
        if not ok:
            raise ValueError(
                "SummarizeTemplate cannot build from this spec:\n"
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

        # Role + mission
        sections.append(
            f"You are a precise document summarisation agent.\n\n"
            f"Your task: {spec.problem_summary}"
        )

        # Inputs
        if spec.inputs:
            input_lines = "\n".join(
                f"  - **{inp.name}** ({inp.file_type}): {inp.description}"
                for inp in spec.inputs
            )
            sections.append(f"## Inputs You Will Receive\n{input_lines}")

        # Outputs
        if spec.outputs:
            output_lines = "\n".join(
                f"  - **{out.name}** ({out.file_type}): {out.description}"
                for out in spec.outputs
            )
            sections.append(f"## Output You Must Produce\n{output_lines}")

        # Summarisation rules (named differently from extract_fill)
        if spec.decision_logic:
            numbered = "\n".join(
                f"  {i + 1}. {step}" for i, step in enumerate(spec.decision_logic)
            )
            sections.append(f"## Summarisation Rules (follow in order)\n{numbered}")

        # Output format — always included; this is the core contract for summarize
        sections.append(_OUTPUT_FORMAT_BLOCK)

        # Edge cases (optional)
        if spec.edge_cases:
            edge_lines = "\n".join(f"  - {case}" for case in spec.edge_cases)
            sections.append(f"## Edge Cases to Handle\n{edge_lines}")

        # Success criteria (optional display — they exist in the spec but are
        # shown here to anchor the agent's judgment)
        if spec.success_criteria:
            criteria_lines = "\n".join(f"  - {c}" for c in spec.success_criteria)
            sections.append(f"## Success Criteria\n{criteria_lines}")

        # General behavioural constraints — always last
        sections.append(_GENERAL_INSTRUCTIONS)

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
                f"Please summarise the following document:\n\n{tc.input_description}"
            ]
            if tc.input_file_ref:
                human_parts.append(f"(Source file: {tc.input_file_ref})")
            human_turn = "\n".join(human_parts)

            if tc.expected_output_data is not None:
                assistant_turn = json.dumps(tc.expected_output_data, indent=2)
            else:
                # Build a minimal illustrative example from available context
                placeholder = dict(_PLACEHOLDER_OUTPUT)
                if tc.expected_output_description:
                    placeholder["summary"] = tc.expected_output_description
                assistant_turn = json.dumps(placeholder, indent=2)

            examples.append(FewShotExample(input=human_turn, output=assistant_turn))

        return examples
