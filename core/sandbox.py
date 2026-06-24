"""
Sandbox: runs a generated agent against uploaded files and spec test cases.
"""

from __future__ import annotations

import asyncio
import csv as _csv
import io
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
                extracted = _normalize_extracted_fields(
                    extracted,
                    ordered_keys=spec.expected_output_fields or None,
                )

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


def _flatten_nested_dicts(extracted: dict, _depth: int = 0) -> dict:
    """Flatten nested dicts up to 3 levels deep; top-level keys win on collision.

    Rules applied at every level:
    - Keys starting with '_' at the current top level are preserved verbatim
      (their values are never expanded, even if the value is itself a dict).
    - Dict values are expanded: their keys are hoisted to the current level.
    - A list value containing exactly one dict is unwrapped and its keys hoisted.
      Multi-element lists and lists of non-dicts are kept as-is.
    - On key collision, the already-present (shallower) key wins.
    - Recursion stops after 3 passes to avoid pathological inputs.
    """
    if _depth >= 3:
        return extracted

    result: dict = {}
    needs_another_pass = False

    for key, value in extracted.items():
        if key.startswith("_"):
            result[key] = value
        elif isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
            # Unwrap single-element list-of-dict — most common agent failure mode.
            for nested_key, nested_value in value[0].items():
                if nested_key not in result:
                    result[nested_key] = nested_value
                    if isinstance(nested_value, dict):
                        needs_another_pass = True
        elif isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if nested_key not in result:
                    result[nested_key] = nested_value
                    if isinstance(nested_value, dict):
                        needs_another_pass = True
        else:
            result[key] = value

    if needs_another_pass:
        return _flatten_nested_dicts(result, _depth + 1)
    return result


def _order_fields(fields: dict, ordered_keys: list[str]) -> dict:
    """Reorder fields dict so keys matching ordered_keys come first (in that order),
    followed by remaining non-underscore keys, followed by underscore-prefixed keys.

    Matching is case-insensitive and snake_case-normalised so 'Candidate Name'
    matches 'candidate_name' in ordered_keys.
    """
    def _norm(k: str) -> str:
        return k.lower().replace(" ", "_")

    ordered_normalised = [_norm(k) for k in ordered_keys]

    primary: dict = {}
    secondary: dict = {}
    internal: dict = {}

    for key, value in fields.items():
        if key.startswith("_"):
            internal[key] = value
        elif _norm(key) in ordered_normalised:
            primary[key] = value
        else:
            secondary[key] = value

    result: dict = {}
    for ok in ordered_keys:
        norm_ok = _norm(ok)
        for key in primary:
            if _norm(key) == norm_ok:
                result[key] = primary[key]
                break
    result.update(secondary)
    result.update(internal)
    return result


def _try_hoist_csv(value: str) -> dict | None:
    """Parse a two-row CSV string (header + data) and return snake_case field dict.

    Returns None when counting or parsing fails so the caller can try another path.
    """
    try:
        reader = _csv.reader(io.StringIO(value.strip()))
        rows = list(reader)
        if len(rows) >= 2:
            headers = [h.strip().lower().replace(" ", "_") for h in rows[0]]
            vals = rows[1]
            if len(headers) == len(vals) and all(headers):
                return {
                    h: v.strip()
                    for h, v in zip(headers, vals)
                    if h and not h.startswith("_")
                }
    except Exception:
        pass
    return None


def _looks_like_csv_container(
    key: str, value: str, ordered_keys: list[str] | None
) -> bool:
    """Return True only when we are confident the value is a CSV blob, not free text.

    Fires when at least one guard holds:
    - The key name matches /csv|results?_?(csv|table)/i
    - The snake-cased first-line tokens overlap ordered_keys by >= 2 names
    - The first line has >= 3 short, punctuation-free header-like tokens
    """
    if re.search(r"csv|results?_?(csv|table)", key, re.IGNORECASE):
        return True
    first_line = value.strip().split("\n")[0]
    if ordered_keys:
        first_tokens = {
            t.strip().lower().replace(" ", "_") for t in first_line.split(",")
        }
        norm_ordered = {k.lower().replace(" ", "_") for k in ordered_keys}
        if len(first_tokens & norm_ordered) >= 2:
            return True
    tokens = [t.strip() for t in first_line.split(",")]
    if len(tokens) >= 3 and all(
        len(t) <= 40 and not any(p in t for p in ".!?") for t in tokens
    ):
        return True
    return False


def _normalize_extracted_fields(raw: dict, ordered_keys: list[str] | None = None) -> dict:
    """Normalize parsed JSON from any agent template into a clean flat dict.

    Runs a deterministic pipeline. Underscore-prefixed keys (_steps, _notes,
    _workflow_complete, _extraction_notes) are never modified by any pass.

    Pre-pass: Strip leading/trailing whitespace from all keys.
    Pass 1+2: _flatten_nested_dicts — single-element list-of-dict unwrap and
              recursive dict hoisting up to 3 levels.
    Pass 3:   Multi-element list of dicts → semicolon-separated "k=v, ..." string.
    Pass 4:   List of primitives → comma-joined string.
    Pass 5:   Booleans / "true"/"false" strings → "Yes"/"No".
    Pass 6:   Numbers → string representation.
    Pass 7:   None / "null" strings → key removed from result.
    If ordered_keys is provided, fields are reordered via _order_fields().
    """
    raw = {k.strip(): v for k, v in raw.items()}
    result = _flatten_nested_dicts(raw)

    normalised: dict = {}
    for key, value in result.items():
        if key.startswith("_"):
            normalised[key] = value
            continue

        if isinstance(value, list):
            if len(value) == 0:
                pass  # drop — nothing to display
            elif len(value) == 1 and isinstance(value[0], dict):
                # Single-element list-of-dict that survived structural flattening
                # (was nested inside another dict during pass 2). Format as k=v string.
                normalised[key] = ", ".join(f"{k}={v}" for k, v in value[0].items())
            elif all(isinstance(item, dict) for item in value):
                # Pass 3: multi-element list of dicts → semicolon-separated.
                parts = [", ".join(f"{k}={v}" for k, v in item.items()) for item in value]
                normalised[key] = "; ".join(parts)
            else:
                # Pass 4: list of primitives → comma-joined string.
                normalised[key] = ", ".join(str(item) for item in value)
        elif isinstance(value, bool):
            # Pass 5: bool → "Yes"/"No" (must check before int: bool is subclass of int).
            normalised[key] = "Yes" if value else "No"
        elif isinstance(value, str) and value.strip().lower() in ("true", "false"):
            # Pass 5: string "true"/"false" → "Yes"/"No".
            normalised[key] = "Yes" if value.strip().lower() == "true" else "No"
        elif value is None or (isinstance(value, str) and value.strip().lower() == "null"):
            # Pass 7: strip None/"null" values entirely.
            pass
        elif isinstance(value, (int, float)):
            # Pass 6: number → string.
            normalised[key] = str(value)
        else:
            if (
                isinstance(value, str)
                and "\n" in value
                and "," in value
                and not value.strip().startswith("{")
                and not value.strip().startswith("[")
                and _looks_like_csv_container(key, value, ordered_keys)
            ):
                hoisted = _try_hoist_csv(value)
                if hoisted is not None:
                    # Success path: hoist all fields, drop original key.
                    for h, v in hoisted.items():
                        normalised[h] = v
                    continue
                else:
                    # Drop path: CSV container that can't be cleanly parsed.
                    continue
            normalised[key] = value

    normalised = {
        (k.lower().replace(" ", "_") if not k.startswith("_") else k): v
        for k, v in normalised.items()
    }
    if ordered_keys:
        normalised = _order_fields(normalised, ordered_keys)
    return normalised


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
