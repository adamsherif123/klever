"""
Converts a completed DiscoveryState into a validated AgentSpec.

The only non-trivial step is task_type inference: when the discovery conversation
did not pin task_type (it's optional for is_complete()), a single lightweight API
call classifies the task from problem_summary and decision_logic so that AgentSpec
—which requires task_type—can always be fully populated.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

import anthropic

from core.discovery_agent import DiscoveryState
from core.spec_schema import CURRENT_SCHEMA_VERSION, AgentSpec

_logger = logging.getLogger(__name__)

# The four template IDs understood by the builder.  Any inference result must be
# one of these; anything else falls back to extract_fill with a warning.
KNOWN_TASK_TYPES: list[str] = [
    "extract_fill",
    "classify_route",
    "summarize",
    "multistep_workflow",
]


def generate_spec(
    state: DiscoveryState,
    *,
    _client: Optional[anthropic.Anthropic] = None,
) -> AgentSpec:
    """
    Convert a completed DiscoveryState into a validated AgentSpec.

    All shared fields are copied directly (they use the same types from
    spec_schema.py).  task_type is inferred via a lightweight API call when the
    discovery conversation left it blank; if it is already set it is used as-is
    with no additional API call.

    Args:
        state:   A DiscoveryState whose is_complete() returns True.
        _client: Injectable Anthropic client.  Defaults to a fresh client using
                 ANTHROPIC_API_KEY from the environment.  Only used when
                 task_type inference is needed.

    Returns:
        A fully validated AgentSpec instance.

    Raises:
        ValueError: if state.is_complete() is False.  Callers must guard against
                    this; passing an incomplete state is a programming error.
    """
    if not state.is_complete():
        missing = state.missing_fields()
        raise ValueError(
            "Cannot generate spec from an incomplete discovery state. "
            f"Missing fields: {', '.join(missing)}"
        )

    task_type = state.task_type
    if not task_type or not task_type.strip():
        task_type = _infer_task_type(state, _client=_client)

    # state.problem_summary is guaranteed non-empty by is_complete(), but the
    # type checker sees Optional[str], so we assert to satisfy Pydantic.
    assert state.problem_summary is not None  # is_complete() guarantees this

    return AgentSpec(
        schema_version=CURRENT_SCHEMA_VERSION,
        task_type=task_type,
        problem_summary=state.problem_summary,
        inputs=state.inputs,
        outputs=state.outputs,
        decision_logic=state.decision_logic,
        tools_required=state.tools_required,
        edge_cases=state.edge_cases,
        success_criteria=state.success_criteria,
        test_cases=state.test_cases,
        expected_output_fields=_extract_output_fields(state.decision_logic),
    )


def _infer_task_type(
    state: DiscoveryState,
    *,
    _client: Optional[anthropic.Anthropic] = None,
) -> str:
    """
    Ask Claude Haiku to classify the task type from problem_summary and
    decision_logic.  Uses a minimal prompt to keep latency and cost low.

    Returns one of KNOWN_TASK_TYPES.  Falls back to 'extract_fill' with a
    warning log if the model returns something unrecognised.
    """
    client = _client or anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    steps = "\n".join(f"- {s}" for s in state.decision_logic)
    prompt = (
        "Classify this AI agent task into exactly one category.\n\n"
        f"Problem: {state.problem_summary}\n\n"
        f"Processing steps:\n{steps}\n\n"
        "Categories:\n"
        "  extract_fill       — extract structured data from documents\n"
        "  classify_route     — classify input and route to an action\n"
        "  summarize          — for tasks where the output is a digest, summary, or structured overview of input documents\n"
        "  multistep_workflow — for tasks requiring multiple sequential steps where each "
        "step's output feeds into the next, such as read-then-draft, "
        "extract-then-validate, or analyse-then-respond workflows\n\n"
        "Reply with ONLY the category name. No other text."
    )

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=20,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip().lower().rstrip(".,;:")

    if raw in KNOWN_TASK_TYPES:
        return raw

    # Substring match as a safety net for unexpected extra words.
    for t in KNOWN_TASK_TYPES:
        if t in raw:
            return t

    _logger.warning(
        "task_type inference returned unrecognised value %r; defaulting to 'extract_fill'",
        raw,
    )
    return "extract_fill"


def generate_project_name(
    problem_summary: str,
    *,
    _client: Optional[anthropic.Anthropic] = None,
) -> Optional[str]:
    """
    Ask Claude Haiku to produce a short 2-4 word agent name from the problem summary.
    Returns None on any failure so callers can fall back gracefully.
    """
    try:
        client = _client or anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=20,
            messages=[{
                "role": "user",
                "content": (
                    "Generate a short 2-4 word name for this automation agent. "
                    "Return only the name, nothing else. "
                    "Examples: 'Invoice Extractor', 'Support Ticket Classifier', "
                    "'Contract Summariser'. "
                    f"Problem summary: {problem_summary}"
                ),
            }],
        )
        name = response.content[0].text.strip().strip('"\'')
        return name if name else None
    except Exception:
        _logger.warning("generate_project_name failed; keeping existing name", exc_info=True)
        return None


def _extract_output_fields(decision_logic: list[str]) -> list[str]:
    """
    Derive expected output field names from decision_logic by finding the step
    that explicitly lists field names after "keys:", "fields:", etc.

    Searches for keywords that introduce a field list (e.g. "with keys:",
    "following fields:", "fields:") and parses the comma-separated names after
    them. Returns [] if no such step is found.
    """
    # Order matters: more specific phrases first to avoid false matches.
    _KEYWORDS = ("with keys:", "following fields:", "output fields:", "fields:", "keys:")

    for step in decision_logic:
        lower = step.lower()
        for kw in _KEYWORDS:
            idx = lower.find(kw)
            if idx == -1:
                continue
            after = step[idx + len(kw):].strip().rstrip(".")
            parts = [p.strip().strip("\"'") for p in after.split(",")]
            fields: list[str] = []
            for part in parts:
                if not part or len(part) > 60:
                    continue
                key = part.lower().strip()
                key = re.sub(r"[\s\-]+", "_", key)
                key = re.sub(r"[^a-z0-9_]", "", key)
                if key:
                    fields.append(key)
            if len(fields) >= 2:
                return fields

    return []
