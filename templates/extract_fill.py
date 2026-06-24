"""
ExtractFill template: extracts structured data from documents and produces typed output.

Applicable when a firm wants to read documents (PDFs, emails, scanned forms, etc.)
and pull out specific fields into a structured format (JSON, CSV, filled form, etc.).
"""

from __future__ import annotations

import json
import textwrap

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, FewShotExample, Template, ToolDefinition


class ExtractFillTemplate(Template):
    """
    Handles extraction tasks: read a document, pull out named fields, emit structured output.

    Minimum viable spec:
    - At least one input (the source document).
    - At least one output (the extracted structure).
    - At least one decision_logic step describing what to extract.
    """

    template_id = "extract_fill"
    applicable_task_types = [
        "extract_fill",
        "data_extraction",
        "document_extraction",
        "form_filling",
        "structured_extraction",
    ]

    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        errors: list[str] = []

        if spec.task_type not in self.applicable_task_types:
            errors.append(
                f"task_type '{spec.task_type}' is not handled by ExtractFillTemplate. "
                f"Expected one of: {self.applicable_task_types}"
            )

        if not spec.problem_summary.strip():
            errors.append("problem_summary is empty — cannot construct a meaningful system prompt.")

        if not spec.inputs:
            errors.append("inputs is empty — extraction requires at least one source document.")

        if not spec.outputs:
            errors.append("outputs is empty — extraction requires at least one output definition.")

        if not spec.decision_logic:
            errors.append(
                "decision_logic is empty — provide at least one extraction rule or step."
            )

        return (len(errors) == 0, errors)

    def build(self, spec: AgentSpec) -> AgentConfig:
        ok, errors = self.validate(spec)
        if not ok:
            raise ValueError(
                f"ExtractFillTemplate cannot build from this spec:\n" + "\n".join(f"  - {e}" for e in errors)
            )

        system_prompt = self._build_system_prompt(spec)
        tools = self._build_tools(spec)
        few_shot_examples = self._build_few_shot_examples(spec)

        return AgentConfig(
            system_prompt=system_prompt,
            tools=tools,
            few_shot_examples=few_shot_examples,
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
            f"You are a precise data extraction agent.\n\n"
            f"Your task: {spec.problem_summary}"
        )

        # Input descriptions
        if spec.inputs:
            input_lines = "\n".join(
                f"  - **{inp.name}** ({inp.file_type}): {inp.description}"
                for inp in spec.inputs
            )
            sections.append(f"## Inputs You Will Receive\n{input_lines}")

        # Output descriptions
        if spec.outputs:
            output_lines = "\n".join(
                f"  - **{out.name}** ({out.file_type}): {out.description}"
                for out in spec.outputs
            )
            sections.append(f"## Output You Must Produce\n{output_lines}")

        # Extraction rules (ordered)
        if spec.decision_logic:
            numbered = "\n".join(
                f"  {i + 1}. {step}" for i, step in enumerate(spec.decision_logic)
            )
            sections.append(f"## Extraction Rules (follow in order)\n{numbered}")

        # Edge cases
        if spec.edge_cases:
            edge_lines = "\n".join(f"  - {case}" for case in spec.edge_cases)
            sections.append(f"## Edge Cases to Handle\n{edge_lines}")

        # Success criteria
        if spec.success_criteria:
            criteria_lines = "\n".join(f"  - {c}" for c in spec.success_criteria)
            sections.append(f"## Success Criteria\n{criteria_lines}")

        # Strict output shape — always injected to prevent CSV-format drift
        strict_lines = [
            "## Output Format — Strict",
            "Respond with a single JSON object and nothing else. "
            "Use exactly one key per field. "
            "Do NOT return CSV. "
            "Do NOT include a header row. "
            "Do NOT put multiple fields inside one string. "
            "Do NOT wrap the object in an array. "
            "Do NOT add explanatory text before or after the JSON.",
        ]
        if spec.expected_output_fields:
            field_list = ", ".join(spec.expected_output_fields)
            skeleton = json.dumps(
                {f: "" for f in spec.expected_output_fields}, indent=2
            )
            strict_lines.append(
                f"Return a JSON object with EXACTLY these keys: {field_list}\n\n"
                f"Use this structure (fill in each value from the document):\n{skeleton}"
            )
        sections.append("\n\n".join(strict_lines))

        # Behavioural constraints always appended
        sections.append(
            textwrap.dedent("""\
                ## General Instructions
                - Return ONLY the fields specified in the output section above. Do not add summaries, counts, totals, metadata, status fields, or any key not explicitly requested. Every key in your JSON response must correspond directly to a field the user asked for. If you are tempted to add a helpful extra field, do not — omit it entirely.
                - Extract only what is explicitly present in the source; do not infer or hallucinate values.
                - If a field cannot be found, output `null` for that field and add a note in a top-level `_extraction_notes` key.
                - Preserve original values (amounts, dates, names) exactly as they appear in the source.
                - Return your output as a single, valid JSON object.""")
        )

        return "\n\n".join(sections)

    def _build_tools(self, spec: AgentSpec) -> list[ToolDefinition]:
        """Convert spec.tools_required into ToolDefinition objects."""
        tools: list[ToolDefinition] = []
        for req in spec.tools_required:
            # Build a minimal JSON Schema for the tool. In a later session,
            # the builder will look up registered tool schemas from a registry.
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
        """Derive few-shot demonstrations from spec.test_cases."""
        examples: list[FewShotExample] = []

        for tc in spec.test_cases:
            # Build the human turn
            human_parts = [f"Please extract the required data from the following input:\n\n{tc.input_description}"]
            if tc.input_file_ref:
                human_parts.append(f"(Source file: {tc.input_file_ref})")
            human_turn = "\n".join(human_parts)

            # Build the assistant turn — prefer structured data if available
            if tc.expected_output_data is not None:
                assistant_turn = json.dumps(tc.expected_output_data, indent=2)
            else:
                assistant_turn = tc.expected_output_description

            examples.append(FewShotExample(input=human_turn, output=assistant_turn))

        return examples
