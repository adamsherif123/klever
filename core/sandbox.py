"""
Sandbox: runs a generated agent against uploaded files and spec test cases.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import AsyncGenerator, Optional

import anthropic
from pydantic import BaseModel

from core.file_reader import extract_file_content
from core.spec_schema import AgentSpec
from templates.base import AgentConfig

_logger = logging.getLogger(__name__)

# Status literals
_OK = "ok"
_REVIEW_MISSING = "review_missing_fields"
_REVIEW_MISMATCH = "review_amounts_mismatch"
_ERROR = "error"

# Review flag display strings
FLAG_OK = "OK"
FLAG_MISSING = "REVIEW - Missing Fields"
FLAG_MISMATCH = "REVIEW - Amounts Mismatch"
FLAG_ERROR = "ERROR"


class FileResult(BaseModel):
    filename: str
    status: str  # "ok" | "review_missing_fields" | "review_amounts_mismatch" | "error"
    extracted_fields: dict
    review_flag: str  # "OK" | "REVIEW - Missing Fields" | "REVIEW - Amounts Mismatch" | "ERROR"
    error_message: Optional[str] = None
    raw_response: str


class SandboxResult(BaseModel):
    test_case_index: int
    passed: bool
    output: str
    notes: str = ""


class Sandbox:
    """Executes an AgentConfig against uploaded files or spec test cases."""

    def __init__(
        self,
        *,
        _client: Optional[anthropic.Anthropic] = None,
        _async_client: Optional[anthropic.AsyncAnthropic] = None,
    ) -> None:
        # Sync client — used only by run() (test cases)
        self._client = _client or anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY")
        )
        # Async client — used by run_on_files() (file batch processing)
        self._async_client = _async_client or anthropic.AsyncAnthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY")
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_on_files(
        self,
        config: AgentConfig,
        file_paths: list[str],
        spec: AgentSpec,
        *,
        concurrency_limit: int = 10,
    ) -> AsyncGenerator[FileResult, None]:
        """Process files concurrently and yield FileResults as they complete."""
        if not file_paths:
            return

        sem = asyncio.Semaphore(concurrency_limit)
        queue: asyncio.Queue = asyncio.Queue()

        async def _bounded(fp: str) -> None:
            async with sem:
                result = await self._process_single_file(fp, config, spec)
            await queue.put(result)

        tasks = [asyncio.create_task(_bounded(fp)) for fp in file_paths]
        try:
            for _ in range(len(file_paths)):
                yield await queue.get()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def run(self, spec: AgentSpec, config: AgentConfig) -> list[SandboxResult]:
        """Run all test_cases from the spec and return one SandboxResult per test case."""
        results: list[SandboxResult] = []
        for i, test_case in enumerate(spec.test_cases):
            try:
                user_message = (
                    "Please extract the required data from the following and return valid JSON.\n\n"
                    f"{test_case.input_description}"
                )
                if test_case.input_file_ref:
                    file_content = extract_file_content(test_case.input_file_ref)
                    user_message += f"\n\nFile content:\n{file_content}"

                messages = _build_messages(config, user_message)
                response = self._client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=2048,
                    system=config.system_prompt,
                    messages=messages,
                )
                raw_output = response.content[0].text if response.content else ""
                extracted = _parse_json_response(raw_output) or {}

                if test_case.expected_output_data is not None:
                    passed = _compare_outputs(extracted, test_case.expected_output_data)
                    notes = (
                        ""
                        if passed
                        else (
                            f"Expected: {test_case.expected_output_data!r}\n"
                            f"Got: {extracted!r}"
                        )
                    )
                else:
                    passed = bool(raw_output.strip())
                    notes = f"No expected_output_data to compare. Got: {raw_output[:200]}"

                results.append(
                    SandboxResult(
                        test_case_index=i,
                        passed=passed,
                        output=raw_output,
                        notes=notes,
                    )
                )
            except Exception as exc:
                _logger.exception("Error running test case %d", i)
                results.append(
                    SandboxResult(
                        test_case_index=i,
                        passed=False,
                        output="",
                        notes=f"Error: {exc}",
                    )
                )
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _process_single_file(
        self,
        file_path: str,
        config: AgentConfig,
        spec: AgentSpec,
    ) -> FileResult:
        expected_fields = spec.expected_output_fields
        filename = Path(file_path).name
        try:
            file_content = extract_file_content(file_path)
            user_message = (
                "Please extract the required data from the following document "
                "and return valid JSON.\n\n"
                f"Document content:\n{file_content}"
            )
            messages = _build_messages(config, user_message)
            response = await self._async_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=4096,
                system=config.system_prompt,
                messages=messages,
            )
            raw_response = response.content[0].text if response.content else ""

            if len(raw_response) > 8000:
                _logger.warning(
                    "Long response for %s (%d chars): first 500: %r … last 500: %r",
                    filename,
                    len(raw_response),
                    raw_response[:500],
                    raw_response[-500:],
                )

            extracted = _parse_json_response(raw_response)
            if extracted is not None:
                extracted = _flatten_nested_dicts(extracted)

            if extracted is None:
                return FileResult(
                    filename=filename,
                    status=_ERROR,
                    extracted_fields={},
                    review_flag=FLAG_ERROR,
                    error_message=(
                        "Failed to parse JSON response (tried: direct parse, "
                        "markdown fence extraction, brace-span extraction). "
                        f"Response preview: {raw_response[:200]!r}"
                    ),
                    raw_response=raw_response,
                )

            missing = _check_missing_fields(extracted, expected_fields)
            if missing:
                return FileResult(
                    filename=filename,
                    status=_REVIEW_MISSING,
                    extracted_fields=extracted,
                    review_flag=FLAG_MISSING,
                    error_message=None,
                    raw_response=raw_response,
                )

            if not _check_arithmetic(extracted):
                return FileResult(
                    filename=filename,
                    status=_REVIEW_MISMATCH,
                    extracted_fields=extracted,
                    review_flag=FLAG_MISMATCH,
                    error_message=None,
                    raw_response=raw_response,
                )

            return FileResult(
                filename=filename,
                status=_OK,
                extracted_fields=extracted,
                review_flag=FLAG_OK,
                error_message=None,
                raw_response=raw_response,
            )

        except Exception as exc:
            _logger.exception("Error processing file %s", file_path)
            return FileResult(
                filename=filename,
                status=_ERROR,
                extracted_fields={},
                review_flag=FLAG_ERROR,
                error_message=str(exc),
                raw_response="",
            )


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _build_messages(config: AgentConfig, user_message: str) -> list[dict]:
    """Build the messages list, prepending any few-shot examples."""
    messages: list[dict] = []
    for example in config.few_shot_examples:
        messages.append({"role": "user", "content": example.input})
        messages.append({"role": "assistant", "content": example.output})
    messages.append({"role": "user", "content": user_message})
    return messages


def _flatten_nested_dicts(extracted: dict) -> dict:
    """Hoist nested dict values one level up; top-level keys take precedence on conflict.

    Keys starting with '_' (e.g. _steps, _workflow_complete, _notes) are always kept
    at the top level unchanged — they are never treated as candidates for hoisting or
    removal. Lists are also always preserved as-is; only dict values are expanded.
    """
    result: dict = {}
    nested_pairs: list = []
    for key, value in extracted.items():
        if key.startswith("_"):
            # Underscore-prefixed metadata keys are always preserved verbatim
            result[key] = value
        elif isinstance(value, dict):
            nested_pairs.append((key, value))
        else:
            result[key] = value
    for _parent_key, nested in nested_pairs:
        for nested_key, nested_value in nested.items():
            if nested_key not in result:
                result[nested_key] = nested_value
    return result


def _parse_json_response(text: str) -> Optional[dict]:
    """Extract and parse a JSON object from model output. Returns None on failure."""
    # 1. Try parsing the whole response
    try:
        parsed = json.loads(text.strip())
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Look for a ```json ... ``` code block
    code_block = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if code_block:
        try:
            parsed = json.loads(code_block.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    # 3. Find the first {...} span in the text
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    return None


def _parse_expected_fields(spec: AgentSpec) -> list[str]:
    """
    Derive expected JSON field names from spec.decision_logic.

    Looks for a step (index 2 first, then all steps) that contains a colon
    followed by a comma-separated list of field names. Converts display names
    to snake_case. Returns [] if no such list is found.
    """
    # Check step 3 (index 2) first per the spec convention, then fall back to all steps
    candidates: list[str] = []
    if len(spec.decision_logic) > 2:
        candidates.append(spec.decision_logic[2])
    candidates.extend(spec.decision_logic)

    for step in candidates:
        colon_idx = step.find(":")
        if colon_idx == -1:
            continue
        after_colon = step[colon_idx + 1:].strip()
        parts = [p.strip().strip("\"'") for p in after_colon.split(",")]
        fields: list[str] = []
        for part in parts:
            if not part or len(part) > 60:
                continue
            # Convert to snake_case key
            key = part.lower().strip()
            key = re.sub(r"[\s\-]+", "_", key)
            key = re.sub(r"[^a-z0-9_]", "", key)
            if key:
                fields.append(key)
        if len(fields) >= 3:
            return fields

    return []


def _check_missing_fields(extracted: dict, expected_fields: list[str]) -> list[str]:
    """Return the list of expected field names that are null or absent in extracted."""
    if not expected_fields:
        return []
    return [f for f in expected_fields if extracted.get(f) is None]


def _parse_amount(value: object) -> Optional[float]:
    """Strip currency symbols and commas, then parse to float. Returns None on failure."""
    if value is None:
        return None
    text = re.sub(r"[£$€,\s]", "", str(value))
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def _find_amount(extracted: dict, *patterns: str) -> Optional[float]:
    """Find the first extracted value whose key contains any of the given patterns."""
    for key in extracted:
        normalised = key.lower().replace(" ", "_").replace("-", "_")
        for pat in patterns:
            if pat in normalised:
                return _parse_amount(extracted[key])
    return None


def _check_arithmetic(extracted: dict) -> bool:
    """
    Verify Payments Made + Balance Due ≈ Session Total (or Assets Total).

    Returns True if the check cannot be run (missing or non-numeric fields) so
    that unreadable amounts are not incorrectly flagged.
    """
    payments_made = _find_amount(extracted, "payments_made", "payments")
    balance_due = _find_amount(extracted, "balance_due")
    session_total = _find_amount(
        extracted, "session_total", "assets_total", "total_amount", "total"
    )

    if payments_made is None or balance_due is None or session_total is None:
        return True  # can't check — don't flag

    return abs((payments_made + balance_due) - session_total) < 0.02


def _compare_outputs(extracted: dict, expected: dict) -> bool:
    """Field-by-field comparison with normalised keys. All expected fields must match."""
    if not expected:
        return True

    def _normalise(d: dict) -> dict:
        return {
            re.sub(r"[^a-z0-9]", "_", k.lower()): str(v).strip()
            for k, v in d.items()
        }

    ext_norm = _normalise(extracted)
    for raw_key, expected_value in expected.items():
        norm_key = re.sub(r"[^a-z0-9]", "_", raw_key.lower())
        if ext_norm.get(norm_key) != str(expected_value).strip():
            return False
    return True
