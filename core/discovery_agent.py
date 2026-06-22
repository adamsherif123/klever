"""
DiscoveryAgent: conversational intake logic.

The public surface is the `process_message` function — a pure function over
conversation history and state. The `DiscoveryState` model tracks what Klever
knows so far; `is_complete()` decides when enough has been gathered to hand off
to the spec generator.

Claude is prompted to call the `update_discovery_state` tool on every turn, which
gives us structured field updates alongside the natural-language reply in a single
API call — no response-text parsing needed.

Bug prevention note — premature completion
------------------------------------------
Claude can fill in all required fields AND ask a follow-up question in the same
turn. Without a guard this would cause ready_for_spec=True while the user still
has an unanswered question. The `asked_followup_question` field in the tool schema
is how Claude declares intent: if it set that flag to True, we hold
ready_for_spec=False regardless of whether is_complete() would otherwise be True.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import anthropic
from pydantic import BaseModel, Field

from core.file_reader import extract_file_content
from core.spec_schema import AgentTestCase, IOSpec, ToolRequirement

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Discovery state
# ---------------------------------------------------------------------------


class DiscoveryState(BaseModel):
    """
    Incrementally-built picture of what the discovery conversation has uncovered.

    Fields mirror AgentSpec but everything is Optional/empty-list because the
    state is assembled turn-by-turn. When `is_complete()` returns True, the state
    contains enough to pass to spec generation.
    """

    problem_summary: Optional[str] = Field(
        default=None,
        description="Plain-language description of the business task.",
    )
    task_type: Optional[str] = Field(
        default=None,
        description=(
            "Inferred template type (extract_fill, classify_route, summarize, "
            "multistep_workflow). Claude infers this from the problem description."
        ),
    )
    inputs: list[IOSpec] = Field(
        default_factory=list,
        description="Source documents or data the agent will receive.",
    )
    outputs: list[IOSpec] = Field(
        default_factory=list,
        description="Artifacts the agent must produce.",
    )
    decision_logic: list[str] = Field(
        default_factory=list,
        description="Ordered processing steps the agent should follow.",
    )
    tools_required: list[ToolRequirement] = Field(
        default_factory=list,
        description="External tools or integrations the agent will need.",
    )
    edge_cases: list[str] = Field(
        default_factory=list,
        description="Known failure modes or unusual inputs.",
    )
    success_criteria: list[str] = Field(
        default_factory=list,
        description="Observable conditions that define a successful run.",
    )
    test_cases: list[AgentTestCase] = Field(
        default_factory=list,
        description="Representative input/output examples for evaluation.",
    )

    def is_complete(self) -> bool:
        """
        Return True when enough is known to generate a valid AgentSpec.

        Minimum bar (each rationale below):
          - problem_summary: without this, the spec's system prompt has no opening.
          - inputs (>=1): the agent must know what it's reading.
          - outputs (>=1): the agent must know what it's producing.
          - decision_logic (>=1): at least one processing rule is needed; the builder
            can't construct extraction/routing logic from zero steps.
          - success_criteria (>=1): the sandbox needs at least one observable condition
            to evaluate a run against.

        Intentionally NOT required at minimum:
          - task_type: can be inferred at spec-generation time from the other fields.
          - tools_required: many agents don't need external tools.
          - edge_cases: valuable but can be discovered post-build in the sandbox.
          - test_cases: nice-to-have for few-shot examples but not blockers.

        This bar is calibrated for a 4–5 turn conversation, not an exhaustive intake.
        Adjust the criteria here if conversations feel too rushed or too drawn-out.
        """
        return (
            bool(self.problem_summary and self.problem_summary.strip())
            and len(self.inputs) >= 1
            and len(self.outputs) >= 1
            and len(self.decision_logic) >= 1
            and len(self.success_criteria) >= 1
        )

    def missing_fields(self) -> list[str]:
        """Return human-readable names of the fields that is_complete() still needs."""
        missing = []
        if not (self.problem_summary and self.problem_summary.strip()):
            missing.append("problem_summary")
        if not self.inputs:
            missing.append("inputs (at least one)")
        if not self.outputs:
            missing.append("outputs (at least one)")
        if not self.decision_logic:
            missing.append("decision_logic (at least one step)")
        if not self.success_criteria:
            missing.append("success_criteria (at least one)")
        return missing


# ---------------------------------------------------------------------------
# Anthropic client
# ---------------------------------------------------------------------------


def _get_client() -> anthropic.Anthropic:
    """Return an Anthropic client. Extracted for easy patching in tests."""
    return anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


# ---------------------------------------------------------------------------
# Tool definition
# ---------------------------------------------------------------------------

_UPDATE_STATE_TOOL: dict[str, Any] = {
    "name": "update_discovery_state",
    "description": (
        "Record everything you now know about the task and provide your reply to the user. "
        "You MUST call this tool on every turn. Only include fields you have new or updated "
        "information for — omit a field entirely if you have nothing new to add."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "reply": {
                "type": "string",
                "description": (
                    "Your response to the user: either a single focused clarifying question "
                    "or a completion summary asking the user to confirm your understanding. "
                    "Never ask more than one question in a single reply."
                ),
            },
            "asked_followup_question": {
                "type": "boolean",
                "description": (
                    "Set to TRUE if your reply contains a question the user must answer "
                    "before the conversation can conclude. "
                    "Set to FALSE only when your reply is a completion summary/confirmation "
                    "with no pending question — this signals that the conversation may end. "
                    "RULE: you cannot set this to false on the same turn you ask a question."
                ),
            },
            "problem_summary": {
                "type": "string",
                "description": (
                    "Plain-language description of the business task, in the firm's own words."
                ),
            },
            "task_type": {
                "type": "string",
                "description": (
                    "Template type inferred from the problem. "
                    "Must be one of: extract_fill, classify_route, summarize, multistep_workflow."
                ),
            },
            "inputs": {
                "type": "array",
                "description": "Complete updated list of input artifacts (replaces previous list if provided).",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Short snake_case identifier, e.g. 'invoice_pdf'.",
                        },
                        "file_type": {
                            "type": "string",
                            "description": "MIME type or format, e.g. 'application/pdf', 'text/csv'.",
                        },
                        "description": {
                            "type": "string",
                            "description": "What this input contains and its role.",
                        },
                        "example_reference": {
                            "type": "string",
                            "description": "Optional filename or example pointer.",
                        },
                    },
                    "required": ["name", "file_type", "description"],
                },
            },
            "outputs": {
                "type": "array",
                "description": "Complete updated list of output artifacts (replaces previous list if provided).",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "file_type": {"type": "string"},
                        "description": {"type": "string"},
                        "example_reference": {"type": "string"},
                    },
                    "required": ["name", "file_type", "description"],
                },
            },
            "decision_logic": {
                "type": "array",
                "description": (
                    "Ordered processing steps or rules (replaces previous list if provided). "
                    "Each item is a single, actionable instruction."
                ),
                "items": {"type": "string"},
            },
            "tools_required": {
                "type": "array",
                "description": "External tools or integrations. Omit or provide empty array if none needed.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "type": {
                            "type": "string",
                            "description": "e.g. file_reader, api, database, webhook, search",
                        },
                    },
                    "required": ["name", "description", "type"],
                },
            },
            "edge_cases": {
                "type": "array",
                "description": "Known failure modes or unusual inputs to handle gracefully.",
                "items": {"type": "string"},
            },
            "success_criteria": {
                "type": "array",
                "description": "Observable conditions that define a successful run.",
                "items": {"type": "string"},
            },
            "test_cases": {
                "type": "array",
                "description": (
                    "Representative input/output examples for evaluation. "
                    "When sample file content is provided, populate at least one entry "
                    "using actual values from the file."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "input_description": {"type": "string"},
                        "input_file_ref": {"type": "string"},
                        "expected_output_description": {"type": "string"},
                        "expected_output_data": {"type": "object"},
                    },
                    "required": ["input_description", "expected_output_description"],
                },
            },
        },
        "required": ["reply", "asked_followup_question"],
    },
}


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------


def _build_system_prompt(
    current_state: DiscoveryState,
    file_contents: Optional[dict[str, str]] = None,
) -> str:
    """
    Build the system prompt for a discovery turn.

    Args:
        current_state: The DiscoveryState accumulated so far.
        file_contents: Dict of {filename/path: extracted_text}. When provided,
            actual content is embedded in the prompt so Claude can reference it.
    """
    state_summary = current_state.model_dump_json(indent=2)
    missing = current_state.missing_fields()
    missing_note = (
        f"Still needed before the conversation is complete: {', '.join(missing)}."
        if missing
        else "All minimum required fields are now filled — confirm and complete."
    )

    file_section = ""
    if file_contents:
        parts = []
        for name, content in file_contents.items():
            parts.append(f"### File: {name}\n{content}")
        file_section = (
            "\n\nUPLOADED FILE CONTENTS:\n"
            + "\n\n".join(parts)
            + "\n\nSAMPLE CONTENT INSTRUCTION: "
            "Because real file content is provided above, you MUST populate at least one "
            "entry in the test_cases field using actual values from the file — describe "
            "what is in the file as the input_description, and describe specifically what "
            "the agent should extract or produce as the expected_output_description. "
            "Use concrete values (names, amounts, dates) you can see in the content, "
            "not generic placeholders."
        )

    return f"""\
You are Klever's intake analyst. Your job is to conduct a focused intake conversation \
to understand what automated AI agent a business needs built.

CURRENT DISCOVERY STATE (what you know so far):
{state_summary}

{missing_note}{file_section}

YOUR TASK FOR THIS TURN:
1. Update the discovery state with any new information from the user's latest message.
2. Then either:
   a. Ask exactly ONE focused clarifying question to fill the most important gap, OR
   b. If all minimum fields are now filled, summarise your understanding and ask the \
user to confirm it is correct before you finalise.

COMPLETION AND QUESTION RULES (critical — read carefully):
- If your reply contains a question the user needs to answer: set asked_followup_question=true.
- If your reply is a summary/confirmation with no pending question: set asked_followup_question=false.
- You MUST NOT set asked_followup_question=false on the same turn you ask a clarifying question.
- The conversation only ends when asked_followup_question=false AND all minimum fields are filled.
- If you fill all minimum fields this turn but still have a question: set asked_followup_question=true \
and the conversation will continue so the user can answer.

GENERAL RULES:
- Ask only ONE question per turn. Never combine questions with "and" or "also".
- Be direct and professional — the user is a business operator, not a developer.
- Use specific, concrete language. Avoid vague questions like "Tell me more."
- When the user mentions documents or files, clarify their format and structure.
- When the task type is ambiguous, make your best inference.
- Never invent or assume information the user has not provided.
- Only record what the user has explicitly told you.

AVAILABLE TASK TYPES (for the task_type field):
  extract_fill       — extract structured data from documents
  classify_route     — classify an input and route it to an action
  summarize          — digest/condense content
  multistep_workflow — multi-step tool-using workflow

You MUST call update_discovery_state with every response. \
Both the reply and asked_followup_question fields are required."""


# ---------------------------------------------------------------------------
# State merge
# ---------------------------------------------------------------------------

# Fields in the tool input that are control signals, not state data.
_TOOL_CONTROL_FIELDS = {"reply", "asked_followup_question"}


def _merge_state(current: DiscoveryState, update: dict[str, Any]) -> DiscoveryState:
    """
    Merge tool-call output into the current state.

    Replace semantics: if a field is present and non-null in `update`, it replaces
    the current value. Absent or null values leave the existing value unchanged.
    This lets Claude return partial updates without wiping out previously gathered data.

    Control fields (reply, asked_followup_question) are excluded — they are turn-level
    signals, not persistent state.
    """
    data = current.model_dump()
    for field, value in update.items():
        if field in _TOOL_CONTROL_FIELDS:
            continue
        if field in data and value is not None:
            data[field] = value
    return DiscoveryState.model_validate(data)


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------


def process_message(
    conversation_history: list[dict[str, str]],
    current_state: DiscoveryState,
    new_message: str,
    uploaded_files: Optional[list[str]] = None,
    *,
    _client: Optional[anthropic.Anthropic] = None,
) -> tuple[DiscoveryState, str, bool]:
    """
    Process one user message and return the updated state, the agent's reply, and
    a flag indicating whether the conversation is ready to proceed to spec generation.

    Args:
        conversation_history: Prior turns as [{role, content}] dicts, NOT including
            the new message. Matches the Anthropic Messages API format.
        current_state: The DiscoveryState accumulated so far.
        new_message: The user's latest message text.
        uploaded_files: Optional list of file paths. Content is extracted from each
            path and included in the system prompt so Claude can reference actual
            content. Non-existent paths get a placeholder rather than an error.
        _client: Injectable Anthropic client; defaults to a new client using
            ANTHROPIC_API_KEY from the environment. Pass a mock in tests.

    Returns:
        (updated_state, reply_text, ready_for_spec)

    ready_for_spec is True only when BOTH conditions hold:
        1. updated_state.is_complete() is True
        2. Claude did NOT ask a follow-up question this turn (asked_followup_question=False)
    This prevents the conversation from exiting while a question is still pending.
    """
    client = _client or _get_client()

    # Extract file contents so Claude sees actual content, not just names.
    file_contents: Optional[dict[str, str]] = None
    if uploaded_files:
        file_contents = {path: extract_file_content(path) for path in uploaded_files}

    messages = [
        *conversation_history,
        {"role": "user", "content": new_message},
    ]

    system_prompt = _build_system_prompt(current_state, file_contents)

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        system=system_prompt,
        tools=[_UPDATE_STATE_TOOL],
        tool_choice={"type": "tool", "name": "update_discovery_state"},
        messages=messages,
    )

    # With tool_choice forced, the response will always contain a tool_use block.
    tool_input: dict[str, Any] = {}
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "update_discovery_state":
            tool_input = block.input
            break

    reply = tool_input.get("reply", "")

    # asked_followup_question defaults to True (conservative) if Claude omits it,
    # so we never accidentally exit the loop when a question may be pending.
    asked_followup = tool_input.get("asked_followup_question", True)

    state_update = {k: v for k, v in tool_input.items() if k not in _TOOL_CONTROL_FIELDS}
    updated_state = _merge_state(current_state, state_update)

    is_complete = updated_state.is_complete()

    if is_complete and asked_followup:
        # Claude filled all required fields in this turn but also asked a question.
        # The question takes priority — we must not exit the loop until it's answered.
        _logger.warning(
            "Discovery: state is complete but asked_followup_question=True. "
            "Holding ready_for_spec=False so the pending question can be answered."
        )

    ready_for_spec = is_complete and not asked_followup

    return updated_state, reply, ready_for_spec
