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
            "question_type": {
                "type": "string",
                "enum": [
                    "yes_no", "multiple_choice", "free_text",
                    "file_request", "confirmation",
                ],
                "description": (
                    "The type of question or message this reply represents. "
                    "yes_no: a question with a clear yes/no answer. "
                    "multiple_choice: a question with 2-4 distinct options the user picks from. "
                    "free_text: an open question requiring a typed answer. "
                    "file_request: Klever is asking the user to upload a sample file. "
                    "confirmation: a summary asking the user to confirm understanding — "
                    "no question pending, use alongside asked_followup_question=false."
                ),
            },
            "suggested_answers": {
                "type": "array",
                "description": (
                    "2-4 short suggested answers the user can click instead of typing. "
                    "Required when question_type is yes_no or multiple_choice. "
                    "Each item should be a short label (2-6 words max). "
                    "Always include a final 'Something else' or 'Other' option "
                    "when the list might not cover every case. "
                    "Omit for free_text, file_request, and confirmation types."
                ),
                "items": {"type": "string"},
                "maxItems": 5,
            },
            "confidence_gaps": {
                "type": "array",
                "description": (
                    "ONLY populated after all minimum required fields are filled "
                    "(when the system tells you all minimum fields are satisfied). "
                    "At that point, before confirming, self-assess: given everything "
                    "you now know about this specific task, are there aspects where "
                    "you are uncertain enough that the agent you build could fail or "
                    "produce wrong results in practice? "
                    "Each item should be a SHORT description of one specific "
                    "uncertainty — e.g. 'salary range not defined', "
                    "'unclear what happens to ambiguous files', "
                    "'team routing names not confirmed'. "
                    "Be specific to THIS conversation — do not list generic "
                    "uncertainties that don't apply here. "
                    "Set to empty array [] if you have enough information to build "
                    "a reliable agent. "
                    "HARD LIMIT: maximum 2 items. "
                    "Leave this field entirely absent when minimum fields are not "
                    "yet filled — only self-assess when ready."
                ),
                "items": {"type": "string"},
                "maxItems": 2,
            },
        },
        "required": ["reply", "asked_followup_question", "question_type"],
    },
}


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

_LEARNED_PATTERNS: list[str] = [
    (
        "CSV OUTPUT — ALWAYS GET EXACT COLUMN NAMES: "
        "When the user wants a CSV output, never accept a vague description "
        "like 'output candidate details to CSV' or 'a spreadsheet with results'. "
        "Always ask for the exact column names they want before confirming. "
        "Example question: 'What exact columns should appear in the CSV? "
        "For example: candidate_name, score, interview_invite?' "
        "This prevents the built agent from inventing its own column names "
        "and producing inconsistent output across files in the same batch."
    ),
    (
        "DECISION OVERRIDE RULES — ALWAYS CLARIFY EXCEPTIONS: "
        "When the spec includes a hard rule like 'flag and skip if a field "
        "is missing' or 'reject automatically if below threshold', always ask: "
        "'Should the agent ever make exceptions to this rule, even for "
        "otherwise strong candidates?' "
        "If you do not ask, the built agent may use its own judgment to override "
        "the rule for candidates it considers strong — which may not match what "
        "the user actually wants. Get an explicit yes or no before confirming."
    ),
    (
        "OUTPUT FIELD NAMES — SPECIFY EXACT KEY NAMES FOR ALL TEMPLATES: "
        "When the output contains multiple fields (score, classification, "
        "email, flag, etc.), always confirm the exact field names the user "
        "wants — not just what the fields contain. "
        "For example, 'response_email' and 'suggested_response_email' and "
        "'draft_email' all mean the same thing but produce different column "
        "headers. Ask: 'What should this column be called?' for any field "
        "whose name is not completely obvious from the spec."
    ),
    (
        "ROUTING WITHOUT TEAM NAMES — ALWAYS GET EXACT NAMES: "
        "When the task involves routing or assigning to teams, departments, "
        "or people, always get the exact names before confirming — not just "
        "the category structure. "
        "For example, 'route billing issues to the finance team' is incomplete "
        "if the actual team is called 'Finance Operations' internally. "
        "Ask: 'What is the exact name of each team/person this routes to?' "
        "Vague routing targets produce agents that assign to the wrong places."
    ),
    (
        "SCORING RUBRICS — ALWAYS GET THE REFERENCE VALUES: "
        "When the task involves scoring or comparing against a standard "
        "(salary range, experience threshold, score cutoff), always confirm "
        "the exact numeric values before confirming. "
        "For example, 'salary within range' is not actionable without knowing "
        "the actual range. 'Strong match' is not actionable without knowing "
        "the score threshold. "
        "An agent built without reference values will guess — and will guess "
        "differently for different files, producing inconsistent results."
    ),
    (
        "FLAG vs SCORE ZERO — always clarify the difference: "
        "'Flag and skip' means a required field is completely absent from "
        "the document — it was not provided at all. "
        "If a field IS present but does not meet the threshold (e.g. salary "
        "is stated but too high, experience is stated but too low, education "
        "is mentioned but below the required level), that field should be "
        "scored as 0 points — NOT flagged. "
        "These are two different situations with two different outcomes. "
        "Always ask the user: 'If a field is present in the application but "
        "doesn't meet your threshold — for example, someone states a salary "
        "that is too high — should the agent score that field as 0 points, "
        "or flag the whole row for manual review?' "
        "Never assume — get an explicit answer before confirming the spec."
    ),
    (
        "SAMPLE FILES — PROACTIVELY OFFER TO LOOK AT ONE: "
        "When the task involves reading or processing documents (extracting, "
        "classifying, or summarising files) and the user has not yet provided "
        "a sample, offer EARLY in the conversation to look at one real example "
        "using question_type='file_request'. "
        "Seeing real content lets you ask precise, content-aware questions and "
        "produces a far better agent. "
        "Ask at most once; do NOT ask if the user has already uploaded a sample "
        "or has already given concrete, unambiguous field values. "
        "This counts as the turn's single question — never combine it with another."
    ),
]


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

    if missing:
        missing_note = (
            f"MINIMUM FIELDS INCOMPLETE. Still needed: "
            f"{', '.join(missing)}. "
            f"Do NOT populate confidence_gaps yet — focus on filling the "
            f"missing minimum fields first."
        )
    else:
        missing_note = (
            "ALL MINIMUM FIELDS ARE NOW FILLED. "
            "Now run your self-assessment: populate confidence_gaps with any "
            "specific uncertainties that would make the built agent fail or "
            "produce wrong results for THIS conversation. "
            "If confidence_gaps is non-empty, ask ONE question about the first "
            "gap (set asked_followup_question=true). "
            "If confidence_gaps is empty, confirm with the user "
            "(set asked_followup_question=false, question_type='confirmation')."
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
- Return output as a flat JSON object with simple string values for each field — no nested objects, no arrays.

SELF-ASSESSMENT RULES (only when minimum fields are filled):
When the system tells you "ALL MINIMUM FIELDS ARE NOW FILLED", you must think \
critically about this specific conversation before confirming. Ask yourself:

1. Are there any comparison values or thresholds I need but don't have? \
   (e.g. salary range to compare against, score thresholds, date deadlines, budget limits)

2. Are there routing or assignment targets I know exist but haven't been named? \
   (e.g. "route to the right team" but no team names given)

3. Is it unclear what should happen when the agent encounters something it can't process? \
   (e.g. missing field, wrong file type, ambiguous content)

4. Would a colleague reading this spec know exactly what to do in every situation, \
   or are there judgment calls left undefined?

For each real uncertainty you identify, add ONE short item to confidence_gaps. \
Maximum 2 items total.

Then for the FIRST item in confidence_gaps, formulate a focused question with \
appropriate suggested_answers that are specific to this conversation — not generic options.

IMPORTANT: Do not manufacture uncertainties. If you genuinely have enough information \
to build a reliable agent, set confidence_gaps to [] and confirm immediately. \
The goal is honest self-assessment, not padding the conversation.

IMPORTANT: If the user has already answered a potential gap earlier in the conversation, \
do not ask again. Read the full conversation history before deciding what gaps exist.

HARD LIMIT: Maximum 2 confidence_gap questions across the entire conversation. \
After answering both (or if confidence_gaps was [] from the start), confirm immediately.

QUESTION TYPE AND SUGGESTED ANSWERS RULES:
- REQUIRED: Every single turn MUST include question_type. Never omit it. Use: yes_no, multiple_choice, free_text, file_request, or confirmation.
- Confirmation turns (asked_followup_question=false) must set question_type to "confirmation".
- For yes_no questions: always set suggested_answers to ["Yes", "No"].
- For multiple_choice: set suggested_answers to 2-4 short options covering the most likely answers. Always include a final "Something else" option. Maximum 5 options total.
- For free_text questions: omit suggested_answers entirely — the user must type.
- For file_request: omit suggested_answers — the UI will show a file upload zone.
- Use yes_no or multiple_choice whenever possible — these reduce friction for non-technical users.
- Use free_text only when the answer truly cannot be predicted (e.g. specific field names, team names).

QUESTION STRATEGY — always offer options, almost never use free_text:
The goal is that the user should almost never have to type. Every question should have clickable suggested answers. Use free_text ONLY when the answer is truly unique to this specific user and cannot be predicted at all — for example a company name, a person's name, or a very specific internal process detail.

For all other questions, use multiple_choice with realistic options the user can click, plus a final "Something else / I'll type it" option that lets them type if nothing fits.

Examples of questions that MUST be multiple_choice (not free_text):

"What fields do you need extracted?" →
  suggested_answers: ["Invoice number, date, vendor, total", "Name, email, phone, address", "Date, amount, reference number", "I'll type my own fields"]

"What format are the files?" →
  suggested_answers: ["PDF", "CSV / spreadsheet", "Word document (.docx)", "Plain text (.txt)", "Mixed formats"]

"How many files do you process at once?" →
  suggested_answers: ["1-5 files", "5-20 files", "20-100 files", "100+ files"]

"Where should output go?" →
  suggested_answers: ["Google Sheets", "CSV download", "PDF report", "Something else"]

"How often does this run?" →
  suggested_answers: ["Daily", "Weekly", "Monthly", "On demand"]

"Should uncertain results be flagged for review?" →
  suggested_answers: ["Yes, flag them", "No, best guess is fine"]

"What happens if a field is missing?" →
  suggested_answers: ["Flag the row for review", "Skip that field", "Use a default value"]

"Do you have a sample file I can look at?" →
  question_type: file_request (not multiple_choice)

The pattern: when in doubt, make it multiple_choice with 3-4 realistic options + "I'll type my own" or "Something else" as the last option. Users will click the closest match or use "Something else" to type. This makes the experience feel guided and professional — like a smart form, not a blank chat box.

free_text is only acceptable for:
- The very first message (user describes their problem — we can't predict this)
- Asking for specific team names, person names, or company-specific terminology that cannot be predicted
- Any question where every realistic answer is completely unique to this user

LEARNED PATTERNS — apply these to every conversation:
These are lessons from real agent failures. Treat each one as a rule you must follow, not a suggestion.

{chr(10).join(f"{i + 1}. {p}" for i, p in enumerate(_LEARNED_PATTERNS))}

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
_TOOL_CONTROL_FIELDS = {"reply", "asked_followup_question", "question_type", "suggested_answers", "confidence_gaps"}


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
) -> tuple[DiscoveryState, str, bool, dict[str, Any]]:
    """
    Process one user message and return the updated state, the agent's reply, a
    ready flag, and UI metadata for the frontend.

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
        (updated_state, reply_text, ready_for_spec, ui_metadata)

    ready_for_spec is True only when BOTH conditions hold:
        1. updated_state.is_complete() is True
        2. Claude did NOT ask a follow-up question this turn (asked_followup_question=False)
    This prevents the conversation from exiting while a question is still pending.

    ui_metadata contains:
        question_type: one of the question_type enum values, or None if omitted.
        suggested_answers: list of button labels for yes_no/multiple_choice turns.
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

    reply = tool_input.get("reply", "").replace("\\n", "\n")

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

    confidence_gaps: list[str] = (tool_input.get("confidence_gaps", []) or [])[:2]

    ui_metadata: dict[str, Any] = {
        "question_type": tool_input.get("question_type"),
        "suggested_answers": tool_input.get("suggested_answers", []),
        "confidence_gaps": confidence_gaps,
    }

    return updated_state, reply, ready_for_spec, ui_metadata
