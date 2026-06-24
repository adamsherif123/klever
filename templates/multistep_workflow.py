"""
MultistepWorkflow template: orchestrates a sequence of dependent steps where
each step's output feeds into the next.

Applicable when a task cannot be completed in a single pass over the document —
the agent must first produce an intermediate result, then use that result to
perform a further action, and so on through the full pipeline. Typical examples:
read-then-score-then-draft, extract-then-validate-then-flag,
classify-then-lookup-then-respond.

Why THREE steps minimum: a two-step workflow (read → output) is structurally
identical to extract_fill or classify_route and should use those templates
instead. Three or more steps is the point at which the sequential dependency
and the _steps audit trail add meaningful value beyond a single-pass prompt.
"""

from __future__ import annotations

import json
import textwrap

from core.spec_schema import AgentSpec
from templates.base import AgentConfig, FewShotExample, Template, ToolDefinition

# Minimal _steps structure shown in few-shot examples when no expected_output_data
# is provided. This teaches the model the expected response structure.
_PLACEHOLDER_STEPS = [
    {
        "step": 1,
        "description": "First workflow step",
        "result": "[Result of step 1 would appear here]",
    },
    {
        "step": 2,
        "description": "Second workflow step, using step 1 output",
        "result": "[Result of step 2 would appear here]",
    },
    {
        "step": 3,
        "description": "Third workflow step, using steps 1-2 output",
        "result": "[Result of step 3 would appear here]",
    },
]

_INTERMEDIATE_STATE_INSTRUCTIONS = textwrap.dedent("""\
    ## Intermediate State Instructions
    - After completing each step, include its result in your response under a key called \
'_steps' — an array where each element is: {"step": N, "description": "...", "result": "..."}
    - This allows verification that each step was executed correctly.
    - Do not skip steps even if you think a later step makes an earlier one redundant.
    - If a step cannot be completed due to missing information, record \
'INCOMPLETE: [reason]' as the result and continue to the next step.""")

_OUTPUT_FORMAT_INSTRUCTIONS = textwrap.dedent("""\
    ## Output Format Instructions
    Respond with a single JSON object and nothing else. Do NOT return CSV, include a header row, or put multiple fields inside one string. Underscore-prefixed keys (_steps, _workflow_complete, _notes) are allowed.

    Return a single valid JSON object with:
    - All fields specified in the Final Output section above (the final deliverable fields)
    - A '_steps' array documenting each intermediate step result
    - A '_workflow_complete' boolean: true if all steps completed successfully, \
false if any step was INCOMPLETE
    - A '_notes' string for any overall observations (optional, omit if nothing to add)

    IMPORTANT: Return all output fields as flat JSON key-value pairs. \
NEVER generate a CSV string — the system converts JSON to CSV. \
NEVER use wrapper keys like 'results_csv', 'result', 'output', or 'data'. \
Use only the exact key names from the Required JSON Keys list above.""")

_GENERAL_INSTRUCTIONS = textwrap.dedent("""\
    ## General Instructions
    - Return ONLY the fields specified in the output section above. Do not add summaries, counts, totals, metadata, status fields, or any key not explicitly requested. Every key in your JSON response must correspond directly to a field the user asked for. If you are tempted to add a helpful extra field, do not — omit it entirely.
    - Execute every step in sequence — do not jump ahead.
    - Base each step only on the input document and the results of previous steps \
— do not invent information.
    - If the input document does not contain enough information to complete a step, \
mark it INCOMPLETE rather than guessing.""")


class MultistepWorkflowTemplate(Template):
    """
    Handles tasks that require multiple sequential steps where each step's output
    feeds into the next.

    Minimum viable spec:
    - Non-empty problem_summary.
    - At least one input (the source document or data).
    - At least one output (the final structured result).
    - At least THREE decision_logic steps (fewer than three is structurally identical
      to extract_fill or classify_route — use those templates for simpler flows).
    - At least one success_criterion.
    """

    template_id = "multistep_workflow"
    applicable_task_types = [
        "multistep_workflow",
        "multi_step",
        "workflow",
        "pipeline",
        "sequential",
        "chain",
        "draft_response",
        "review_and_respond",
        "extract_and_draft",
        "analyse_and_act",
        "read_and_reply",
        "process_and_generate",
    ]

    def validate(self, spec: AgentSpec) -> tuple[bool, list[str]]:
        errors: list[str] = []

        if spec.task_type not in self.applicable_task_types:
            errors.append(
                f"task_type '{spec.task_type}' is not handled by MultistepWorkflowTemplate. "
                f"Expected one of: {self.applicable_task_types}"
            )

        if not spec.problem_summary.strip():
            errors.append(
                "problem_summary is empty — cannot construct a meaningful system prompt."
            )

        if not spec.inputs:
            errors.append(
                "inputs is empty — a multistep workflow requires at least one input document."
            )

        if not spec.outputs:
            errors.append(
                "outputs is empty — a multistep workflow requires at least one output definition."
            )

        if len(spec.decision_logic) < 3:
            errors.append(
                f"decision_logic has {len(spec.decision_logic)} step(s) but at least 3 are required. "
                "A workflow with fewer than 3 steps is structurally identical to extract_fill "
                "or classify_route — use one of those templates instead."
            )

        if not spec.success_criteria:
            errors.append(
                "success_criteria is empty — provide at least one criterion so the agent "
                "knows what a successful run looks like."
            )

        return (len(errors) == 0, errors)

    def build(self, spec: AgentSpec) -> AgentConfig:
        ok, errors = self.validate(spec)
        if not ok:
            raise ValueError(
                "MultistepWorkflowTemplate cannot build from this spec:\n"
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

        # Role + task
        sections.append(
            "You are a precise multi-step workflow agent. You execute tasks sequentially, "
            "using the output of each step as input to the next.\n\n"
            f"Your task: {spec.problem_summary}"
        )

        # Inputs
        if spec.inputs:
            input_lines = "\n".join(
                f"  - **{inp.name}** ({inp.file_type}): {inp.description}"
                for inp in spec.inputs
            )
            sections.append(f"## Inputs You Will Receive\n{input_lines}")

        # Final output
        if spec.outputs:
            output_lines = "\n".join(
                f"  - **{out.name}**: {out.description}"
                for out in spec.outputs
            )
            if spec.expected_output_fields:
                field_list = ", ".join(f'"{f}"' for f in spec.expected_output_fields)
            else:
                field_list = ", ".join(
                    f'"{out.name.lower().replace(" ", "_")}"'
                    for out in spec.outputs
                )
            sections.append(
                f"## Final Output You Must Produce\n{output_lines}\n\n"
                f"REQUIRED JSON KEYS: Your response must contain exactly "
                f"these keys at the top level (in addition to _steps and "
                f"_workflow_complete): {field_list}\n"
                f"Do NOT use a key called 'results_csv', 'result', 'output', "
                f"or 'data'. Use the exact key names listed above."
            )

        # Workflow steps — the defining section of this template
        if spec.decision_logic:
            step_lines: list[str] = []
            n = len(spec.decision_logic)
            for i, step in enumerate(spec.decision_logic):
                next_label = f"Step {i + 2}" if i < n - 1 else "the Final Step"
                step_lines.append(f"  Step {i + 1}: {step}")
                step_lines.append(
                    f"  → Output: Capture the result of this step internally "
                    f"before proceeding to {next_label}."
                )
            step_lines.append(
                "  Final Step: Compile all step outputs into the required final output "
                "format described above."
            )
            sections.append(
                "## Workflow Steps (execute in order, do not skip steps)\n"
                + "\n".join(step_lines)
            )

        # Intermediate state — always present; this is the key structural constraint
        sections.append(_INTERMEDIATE_STATE_INSTRUCTIONS)

        # Edge cases (optional)
        if spec.edge_cases:
            edge_lines = "\n".join(f"  - {case}" for case in spec.edge_cases)
            sections.append(f"## Edge Cases to Handle\n{edge_lines}")

        # Success criteria (optional display)
        if spec.success_criteria:
            criteria_lines = "\n".join(f"  - {c}" for c in spec.success_criteria)
            sections.append(f"## Success Criteria\n{criteria_lines}")

        # Output format — always present
        sections.append(_OUTPUT_FORMAT_INSTRUCTIONS)

        # General instructions — always last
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
                "Please process the following document through all workflow steps "
                "and return valid JSON:\n\n"
                f"{tc.input_description}"
            ]
            if tc.input_file_ref:
                human_parts.append(f"(Source file: {tc.input_file_ref})")
            human_turn = "\n".join(human_parts)

            if tc.expected_output_data is not None:
                assistant_turn = json.dumps(tc.expected_output_data, indent=2)
            else:
                # Construct an illustrative example that explicitly demonstrates
                # the _steps array structure — the most important few-shot signal
                # for this template.
                steps = [
                    {
                        "step": i + 1,
                        "description": step,
                        "result": f"[Result of step {i + 1} derived from the input document]",
                    }
                    for i, step in enumerate(spec.decision_logic)
                ]
                placeholder: dict = {
                    "_steps": steps,
                    "_workflow_complete": True,
                    "_notes": (
                        "Illustrative example — actual results are derived from the document. "
                        + (tc.expected_output_description if tc.expected_output_description else "")
                    ).strip(),
                }
                # Add one placeholder field per declared output so the model sees
                # the expected top-level structure alongside _steps.
                for out in spec.outputs:
                    key = out.name.lower().replace(" ", "_").replace("-", "_")
                    placeholder[key] = f"[{out.name} output would appear here]"
                assistant_turn = json.dumps(placeholder, indent=2)

            examples.append(FewShotExample(input=human_turn, output=assistant_turn))

        return examples
