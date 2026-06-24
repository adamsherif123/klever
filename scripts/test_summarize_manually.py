#!/usr/bin/env python3
"""
Non-interactive end-to-end test for the Summarize template against the real Anthropic API.

Runs a scripted discovery conversation, generates a spec, builds the agent, and prints
the resulting system prompt so you can verify quality before browser testing.

Usage:
    ANTHROPIC_API_KEY=sk-... .venv/bin/python3 scripts/test_summarize_manually.py
"""

from __future__ import annotations

import json
import os
import sys

# Allow running from the project root without installing as a package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.builder import Builder
from core.discovery_agent import DiscoveryState, process_message
from core.spec_generator import generate_spec


def _divider(char: str = "─", width: int = 70) -> str:
    return char * width


def _print_section(title: str, content: str) -> None:
    print(f"\n{_divider('═')}")
    print(title)
    print(_divider("═"))
    print(content)


# ---------------------------------------------------------------------------
# Scripted conversation turns (sent in order after the opening message)
# ---------------------------------------------------------------------------

OPENING_MESSAGE = (
    "We receive long contract PDFs and need someone to read each one and "
    "produce a short structured summary so our team can quickly understand "
    "what each contract covers without reading the full document."
)

# Responses keyed to question topics. The script tries keyword matching;
# if nothing matches it falls back to GENERIC_ANSWER.
TOPIC_ANSWERS: list[tuple[list[str], str]] = [
    (
        ["output", "field", "section", "include", "need", "capture", "cover", "extract"],
        (
            "We need: the parties involved, the contract type, key obligations, "
            "payment terms, termination conditions, and any red flags or unusual clauses."
        ),
    ),
    (
        ["format", "structure", "length", "long", "short", "brief", "present", "minutes"],
        (
            "A structured summary our team can read in under 2 minutes, "
            "plus a list of any action items or deadlines."
        ),
    ),
    (
        ["success", "good", "correct", "quality", "accurate", "measure", "criteria"],
        (
            "The summary correctly identifies all six sections and flags any "
            "unusual clauses the team should review."
        ),
    ),
    (
        ["language", "foreign", "translation", "english"],
        "English only — all contracts are in English.",
    ),
    (
        ["file", "format", "pdf", "type", "upload", "document"],
        "PDF files only, typically 5 to 20 pages each.",
    ),
    (
        ["example", "sample", "test case", "illustration"],
        (
            "A typical contract is between our firm and a software vendor covering "
            "a 12-month SaaS subscription with quarterly payment terms."
        ),
    ),
]

GENERIC_ANSWER = (
    "That all sounds right — please proceed with those defaults."
)

MAX_TURNS = 6


def _pick_answer(question: str) -> str:
    """Return the most relevant scripted answer based on keywords in the question."""
    lower = question.lower()
    for keywords, answer in TOPIC_ANSWERS:
        if any(kw in lower for kw in keywords):
            return answer
    return GENERIC_ANSWER


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        sys.exit(1)

    print(_divider("═"))
    print("KLEVER — Summarize Template Manual Test")
    print("Scripted non-interactive run — no human input required")
    print(_divider("═"))

    state = DiscoveryState()
    history: list[dict[str, str]] = []

    # -----------------------------------------------------------------------
    # Turn 1: send the opening message
    # -----------------------------------------------------------------------
    print(f"\nTurn 1 / You: {OPENING_MESSAGE}\n")
    print("Klever is thinking...\n")

    try:
        state, reply, ready, _ = process_message(
            conversation_history=history,
            current_state=state,
            new_message=OPENING_MESSAGE,
        )
    except Exception as exc:
        print(f"ERROR on turn 1: {exc}")
        sys.exit(1)

    history = [
        *history,
        {"role": "user", "content": OPENING_MESSAGE},
        {"role": "assistant", "content": reply},
    ]
    print(f"Klever: {reply}")
    print(f"\n[complete: {state.is_complete()} | missing: {state.missing_fields()}]")
    print(_divider())

    # -----------------------------------------------------------------------
    # Turns 2–MAX_TURNS: respond to each question with scripted answers
    # -----------------------------------------------------------------------
    for turn_num in range(2, MAX_TURNS + 1):
        if ready or state.is_complete():
            break

        user_msg = _pick_answer(reply)
        print(f"\nTurn {turn_num} / You: {user_msg}\n")
        print("Klever is thinking...\n")

        try:
            state, reply, ready, _ = process_message(
                conversation_history=history,
                current_state=state,
                new_message=user_msg,
            )
        except Exception as exc:
            print(f"ERROR on turn {turn_num}: {exc}")
            sys.exit(1)

        history = [
            *history,
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
        ]
        print(f"Klever: {reply}")
        print(f"\n[complete: {state.is_complete()} | missing: {state.missing_fields()}]")
        print(_divider())

    # -----------------------------------------------------------------------
    # Discovery state dump
    # -----------------------------------------------------------------------
    _print_section("DISCOVERY STATE", json.dumps(state.model_dump(exclude_none=True), indent=2))

    # -----------------------------------------------------------------------
    # Spec generation
    # -----------------------------------------------------------------------
    print("\nGenerating spec...")
    try:
        spec = generate_spec(state)
    except ValueError as exc:
        print(f"\nWARNING: Discovery state may be incomplete — {exc}")
        print("Forcing spec generation with current state for inspection...")
        # Override: build a minimal complete state for testing
        if not state.problem_summary:
            state = state.model_copy(update={"problem_summary": OPENING_MESSAGE})
        if not state.inputs:
            from core.spec_schema import IOSpec
            state = state.model_copy(
                update={"inputs": [IOSpec(name="contract_pdf", file_type="application/pdf",
                                          description="Contract PDF document.")]}
            )
        if not state.outputs:
            from core.spec_schema import IOSpec
            state = state.model_copy(
                update={"outputs": [IOSpec(name="summary", file_type="application/json",
                                           description="Structured contract summary.")]}
            )
        if not state.decision_logic:
            state = state.model_copy(
                update={"decision_logic": ["Identify parties and contract type.",
                                           "Extract key obligations.",
                                           "Note payment terms.",
                                           "Identify termination conditions.",
                                           "Flag unusual clauses."]}
            )
        if not state.success_criteria:
            state = state.model_copy(
                update={"success_criteria": ["All six sections identified correctly.",
                                             "Unusual clauses flagged."]}
            )
        spec = generate_spec(state)

    print(f"\n✓ Spec generated")
    print(f"  task_type        : {spec.task_type}")
    print(f"  inputs           : {[i.name for i in spec.inputs]}")
    print(f"  outputs          : {[o.name for o in spec.outputs]}")
    print(f"  decision_logic   : {len(spec.decision_logic)} steps")
    print(f"  success_criteria : {len(spec.success_criteria)} criteria")

    if spec.task_type != "summarize":
        print(f"\n⚠  WARNING: task_type is '{spec.task_type}', expected 'summarize'.")
        print("   This may mean the inference model returned a different category.")
        print("   Proceeding to build with whatever task_type was inferred...")
    else:
        print(f"\n✓ task_type = 'summarize' — correct!")

    # -----------------------------------------------------------------------
    # Agent build
    # -----------------------------------------------------------------------
    print("\nBuilding agent...")
    try:
        builder = Builder()
        config = builder.build(spec)
    except Exception as exc:
        print(f"ERROR building agent: {exc}")
        sys.exit(1)

    print(f"✓ Agent built")
    print(f"  template_id : {config.metadata.get('template_id')}")
    print(f"  tools       : {[t.name for t in config.tools] or 'none'}")
    print(f"  few-shot ex : {len(config.few_shot_examples)}")

    # -----------------------------------------------------------------------
    # System prompt output — the main thing to inspect
    # -----------------------------------------------------------------------
    _print_section("SYSTEM PROMPT", config.system_prompt)

    # -----------------------------------------------------------------------
    # Quick content checks
    # -----------------------------------------------------------------------
    prompt = config.system_prompt
    checks = [
        ("summarisation agent" in prompt.lower(), "Role: 'summarisation agent'"),
        ("Summarisation Rules" in prompt,          "Section: Summarisation Rules"),
        ("Output Format Instructions" in prompt,   "Section: Output Format Instructions"),
        ("key_points" in prompt,                   "Output field: key_points"),
        ("action_items" in prompt,                 "Output field: action_items"),
        ("sentiment" in prompt,                    "Output field: sentiment"),
        ("General Instructions" in prompt,         "Section: General Instructions"),
    ]

    print("\n" + _divider())
    print("CONTENT CHECKS")
    print(_divider())
    all_passed = True
    for passed, label in checks:
        status = "✓" if passed else "✗"
        print(f"  {status}  {label}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("All checks passed — system prompt looks correct.")
    else:
        print("Some checks FAILED — review the system prompt above.")

    print(_divider("═") + "\n")


if __name__ == "__main__":
    main()
