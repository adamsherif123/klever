#!/usr/bin/env python3
"""
Manual end-to-end test for the discovery agent against the real Anthropic API.

Usage (basic):
    ANTHROPIC_API_KEY=sk-... .venv/bin/python3 scripts/test_discovery_manually.py

With real files (content is extracted and shown to Claude):
    ANTHROPIC_API_KEY=sk-... .venv/bin/python3 scripts/test_discovery_manually.py \
        --files /path/to/invoice.pdf,/path/to/other.txt

Press Ctrl+C or Ctrl+D at any prompt to quit early.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

# Allow running from the project root without installing as a package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.discovery_agent import DiscoveryState, process_message
from core.file_reader import extract_file_content


def _divider(char: str = "─", width: int = 60) -> str:
    return char * width


def _print_state(state: DiscoveryState) -> None:
    data = state.model_dump(exclude_none=True)
    print("\n" + _divider("═"))
    print("FINAL DISCOVERY STATE")
    print(_divider("═"))
    print(json.dumps(data, indent=2, default=str))
    print(_divider("═") + "\n")


def _load_files(paths: list[str]) -> None:
    """Print a summary of what was loaded from each file path."""
    print("\nLoading files...")
    for path in paths:
        content = extract_file_content(path)
        char_count = len(content)
        status = (
            "truncated" if "truncated" in content
            else "error" if content.startswith("[")
            else "ok"
        )
        print(f"  {os.path.basename(path)}: {char_count} chars [{status}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manual discovery agent test against the real Anthropic API."
    )
    parser.add_argument(
        "--files",
        type=str,
        default="",
        help=(
            "Comma-separated list of file PATHS to load and send to Claude as context. "
            "Content is extracted and included in the first-turn system prompt. "
            "Example: --files /tmp/invoice.pdf,/tmp/notes.txt"
        ),
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        sys.exit(1)

    file_paths: Optional[list[str]] = (
        [f.strip() for f in args.files.split(",") if f.strip()] or None
    )

    state = DiscoveryState()
    history: list[dict[str, str]] = []
    turn = 0

    print("\n" + _divider("═"))
    print("KLEVER — Discovery Agent (manual test)")
    print(_divider("═"))

    if file_paths:
        _load_files(file_paths)
        print(f"\nFiles will be sent to Claude on the first turn: {', '.join(os.path.basename(p) for p in file_paths)}")
    else:
        print("No files provided. Use --files /path/to/file.pdf to include file content.")

    print("\nDescribe the task you want to automate. Type Ctrl+C or Ctrl+D to exit.\n")

    try:
        while True:
            turn += 1

            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nExiting.")
                break

            if not user_input:
                continue

            print(f"\n{_divider()}")
            print("Klever is thinking...")

            try:
                updated_state, reply, ready_for_spec = process_message(
                    conversation_history=history,
                    current_state=state,
                    new_message=user_input,
                    # Files are only passed on the first turn; Claude remembers the
                    # content via the conversation history on subsequent turns.
                    uploaded_files=file_paths if turn == 1 else None,
                )
            except Exception as exc:
                print(f"\nERROR calling Anthropic API: {exc}")
                sys.exit(1)

            # Append this turn to the running history.
            history = [
                *history,
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": reply},
            ]
            state = updated_state

            print(f"\nKlever: {reply}")

            status_parts = [f"Turn {turn}", f"complete: {state.is_complete()}"]
            if state.missing_fields():
                status_parts.append(f"missing: {', '.join(state.missing_fields())}")
            print(f"\n[{' — '.join(status_parts)}]")
            print(_divider())

            if ready_for_spec:
                print("\nDiscovery complete. The conversation is ready for spec generation.\n")
                _print_state(state)
                break

    except KeyboardInterrupt:
        print("\n\nExiting early.")

    if not state.is_complete():
        print("\nConversation ended before completion. Current state:")
        _print_state(state)


if __name__ == "__main__":
    main()
