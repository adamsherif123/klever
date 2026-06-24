"""Tests for core/file_reader.py — content extraction from uploaded files."""

from __future__ import annotations

import pytest

from core.file_reader import MAX_CHARS, extract_file_content


# ---------------------------------------------------------------------------
# Plain text files
# ---------------------------------------------------------------------------


def test_txt_file_content_returned(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Invoice #001\nVendor: Acme Corp\nTotal: $1500.00", encoding="utf-8")
    result = extract_file_content(str(f))
    assert "Invoice #001" in result
    assert "Acme Corp" in result
    assert "1500" in result


def test_txt_file_full_content_when_under_limit(tmp_path):
    content = "x" * 100
    f = tmp_path / "short.txt"
    f.write_text(content)
    result = extract_file_content(str(f))
    assert result == content


def test_txt_file_truncated_when_over_limit(tmp_path):
    content = "a" * (MAX_CHARS + 500)
    f = tmp_path / "long.txt"
    f.write_text(content)
    result = extract_file_content(str(f))
    assert len(result) < len(content)
    assert "truncated" in result
    assert str(MAX_CHARS) in result


def test_txt_file_truncation_preserves_leading_content(tmp_path):
    marker = "IMPORTANT_MARKER"
    rest = "z" * (MAX_CHARS + 1000)
    f = tmp_path / "marked.txt"
    f.write_text(marker + rest)
    result = extract_file_content(str(f))
    assert result.startswith(marker)


# ---------------------------------------------------------------------------
# Non-existent files
# ---------------------------------------------------------------------------


def test_nonexistent_file_returns_placeholder():
    result = extract_file_content("/no/such/file/anywhere.txt")
    assert "file not found" in result
    assert "/no/such/file/anywhere.txt" in result


def test_nonexistent_file_does_not_raise():
    # Must return a string, never raise
    result = extract_file_content("/definitely/does/not/exist.pdf")
    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# Unsupported file types
# ---------------------------------------------------------------------------


def test_unsupported_type_returns_placeholder(tmp_path):
    f = tmp_path / "spreadsheet.xlsx"
    f.write_bytes(b"fake xlsx content")
    result = extract_file_content(str(f))
    assert "not yet supported" in result


def test_unsupported_type_mentions_extension(tmp_path):
    f = tmp_path / "data.xlsx"
    f.write_bytes(b"fake")
    result = extract_file_content(str(f))
    assert ".xlsx" in result


def test_unknown_extension_returns_placeholder(tmp_path):
    f = tmp_path / "mystery.zyx"
    f.write_bytes(b"something")
    result = extract_file_content(str(f))
    assert "not yet supported" in result


# ---------------------------------------------------------------------------
# PDF files
# ---------------------------------------------------------------------------


def _make_pdf(path, text: str) -> None:
    """Create a minimal test PDF at `path` containing `text`."""
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 10, text=text)
    pdf.output(str(path))


def test_pdf_text_extracted(tmp_path):
    pdf_path = tmp_path / "invoice.pdf"
    _make_pdf(pdf_path, "Invoice #002\nVendor: Beta LLC\nTotal: $750.00")
    result = extract_file_content(str(pdf_path))
    # Should contain some of the text (pdfplumber + standard fonts)
    assert isinstance(result, str)
    assert len(result) > 0
    assert "not yet supported" not in result
    assert "file not found" not in result


def test_pdf_content_contains_expected_text(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    _make_pdf(pdf_path, "UNIQUE_MARKER_12345")
    result = extract_file_content(str(pdf_path))
    assert "UNIQUE_MARKER_12345" in result


def test_pdf_truncated_when_content_exceeds_limit(tmp_path):
    long_text = "word " * 4000  # well over 8000 chars when extracted
    pdf_path = tmp_path / "long.pdf"
    _make_pdf(pdf_path, long_text)
    result = extract_file_content(str(pdf_path))
    assert len(result) <= MAX_CHARS + 200  # allow for truncation note
    assert "truncated" in result


def test_pdf_does_not_raise_on_read(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    _make_pdf(pdf_path, "Content here.")
    result = extract_file_content(str(pdf_path))
    assert isinstance(result, str)


def test_corrupt_pdf_returns_error_string(tmp_path):
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"this is not a valid pdf file at all")
    result = extract_file_content(str(bad_pdf))
    # Should not raise — returns an error description
    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------


def test_csv_content_returned(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,score,result\nAlice,90,pass\nBob,55,fail", encoding="utf-8")
    result = extract_file_content(str(f))
    assert "Alice" in result
    assert "score" in result


def test_csv_full_content_when_under_limit(tmp_path):
    content = "a,b,c\n1,2,3\n"
    f = tmp_path / "small.csv"
    f.write_text(content, encoding="utf-8")
    result = extract_file_content(str(f))
    assert result == content


def test_csv_truncated_when_over_limit(tmp_path):
    header = "col\n"
    rows = "x" * 10 + "\n"
    content = header + rows * 1000
    f = tmp_path / "large.csv"
    f.write_text(content, encoding="utf-8")
    result = extract_file_content(str(f))
    assert len(result) < len(content)
    assert "truncated" in result


def test_csv_does_not_raise(tmp_path):
    f = tmp_path / "simple.csv"
    f.write_text("x,y\n1,2", encoding="utf-8")
    result = extract_file_content(str(f))
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Word (.docx) files
# ---------------------------------------------------------------------------


def _make_docx(path, text: str) -> None:
    """Create a minimal .docx file containing `text`."""
    import docx as _docx
    doc = _docx.Document()
    doc.add_paragraph(text)
    doc.save(str(path))


def test_docx_content_returned(tmp_path):
    path = tmp_path / "report.docx"
    _make_docx(path, "Contract between Alpha Ltd and Beta Corp.")
    result = extract_file_content(str(path))
    assert "Alpha Ltd" in result
    assert "Beta Corp" in result


def test_docx_unique_marker_present(tmp_path):
    path = tmp_path / "test.docx"
    _make_docx(path, "UNIQUE_DOCX_MARKER_99")
    result = extract_file_content(str(path))
    assert "UNIQUE_DOCX_MARKER_99" in result


def test_docx_truncated_when_over_limit(tmp_path):
    long_text = "word " * 3000  # well over 8000 chars
    path = tmp_path / "long.docx"
    _make_docx(path, long_text)
    result = extract_file_content(str(path))
    assert len(result) <= MAX_CHARS + 200
    assert "truncated" in result


def test_docx_does_not_raise(tmp_path):
    path = tmp_path / "doc.docx"
    _make_docx(path, "Some content.")
    result = extract_file_content(str(path))
    assert isinstance(result, str)


def test_corrupt_docx_returns_error_string(tmp_path):
    path = tmp_path / "bad.docx"
    path.write_bytes(b"this is not a valid docx file")
    result = extract_file_content(str(path))
    assert isinstance(result, str)
    assert len(result) > 0
