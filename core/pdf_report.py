"""
PDF report builder for Klever agent runs.

Produces a sectioned document: a summary block at the top followed by one
section per FileResult. Each section has a title derived from the filename,
a colour-coded status line, and the extracted field values in the same order
as the CSV export.
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

from core.sandbox import FileResult
from core.spec_schema import AgentSpec


# ---------------------------------------------------------------------------
# Text safety helpers
# ---------------------------------------------------------------------------


def _safe_text(s: str) -> str:
    """Encode to latin-1, replacing characters outside that range with '?'.

    fpdf2's built-in fonts are latin-1 only. £ (U+00A3) and accented latin
    characters up to U+00FF survive; em-dashes and smart quotes become '?'.
    """
    if not isinstance(s, str):
        s = str(s)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _display_title(filename: str) -> str:
    """Strip extension and return a human-readable section title.

    If the stem looks like a bare UUID, fall back to the raw filename so the
    section heading is at least somewhat identifiable.
    """
    stem = Path(filename).stem
    if re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        stem,
        re.IGNORECASE,
    ):
        return filename
    return stem


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_report(
    results: list[FileResult],
    spec: AgentSpec,
    meta: dict,
) -> bytes:
    """Build a PDF report and return it as bytes.

    meta keys expected:
      agent_name  (str)  — title at the top of the document
      run_date    (str)  — ISO-ish date string
      ok          (int)  — count of OK results
      review      (int)  — count of REVIEW results
      error       (int)  — count of ERROR results
      total       (int)  — total files processed
    """
    # Lazy import to avoid a circular dependency: routes.py imports this module,
    # so we resolve the helpers at call-time instead of import-time.
    from api.routes import _collect_field_keys, _to_field_header  # noqa: PLC0415

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(left=20, top=20, right=20)
    pdf.add_page()

    # --- Summary block -------------------------------------------------------
    agent_name = _safe_text(meta.get("agent_name", "Klever Report"))
    run_date = _safe_text(meta.get("run_date", ""))
    total = meta.get("total", len(results))
    ok_count = meta.get("ok", 0)
    review_count = meta.get("review", 0)
    error_count = meta.get("error", 0)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, agent_name, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    if run_date:
        pdf.cell(0, 6, f"Run date: {run_date}", new_x="LMARGIN", new_y="NEXT")

    summary = (
        f"{total} file{'s' if total != 1 else ''}  —  "
        f"{ok_count} OK / {review_count} review / {error_count} error"
    )
    pdf.cell(0, 6, _safe_text(summary), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)

    # --- No results guard ----------------------------------------------------
    if not results:
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 10, "No files processed.", new_x="LMARGIN", new_y="NEXT")
        return bytes(pdf.output())

    # --- One section per result ----------------------------------------------
    for result in results:
        field_keys = _collect_field_keys(
            [result], preferred_order=spec.expected_output_fields or None
        )
        _render_section(pdf, result, field_keys, _to_field_header)

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _render_section(
    pdf: FPDF,
    result: FileResult,
    field_keys: list[str],
    to_header,
) -> None:
    """Render one file section onto the PDF."""
    # Section title
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0, 8, _safe_text(_display_title(result.filename)), new_x="LMARGIN", new_y="NEXT"
    )

    # Status line, colour-coded
    flag = result.review_flag
    if flag == "OK":
        pdf.set_text_color(0, 128, 0)      # green
    elif "REVIEW" in flag:
        pdf.set_text_color(180, 100, 0)    # amber
    else:
        pdf.set_text_color(200, 0, 0)      # red

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, _safe_text(f"Status: {flag}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)

    # Content
    pdf.set_font("Helvetica", "", 10)
    if result.status == "error":
        pdf.multi_cell(
            0, 6,
            _safe_text(f"Error: {result.error_message or 'Unknown error'}"),
            new_x="LMARGIN", new_y="NEXT",
        )
    else:
        for key in field_keys:
            label = to_header(key)
            value = str(result.extracted_fields.get(key, ""))
            pdf.multi_cell(
                0, 6, _safe_text(f"{label}: {value}"),
                new_x="LMARGIN", new_y="NEXT",
            )

    pdf.ln(6)
