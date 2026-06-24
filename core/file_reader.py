"""
File content extraction for discovery intake.

Extracts readable text from uploaded files so Claude can see actual content
rather than just filenames. Caps output at MAX_CHARS to keep it within a
reasonable fraction of the model's context window.

Supported: .pdf, .txt, .csv, .docx
Unsupported: returns a clear placeholder — never raises.
"""

from __future__ import annotations

from pathlib import Path

MAX_CHARS = 8000


def extract_file_content(file_path: str) -> str:
    """
    Return the text content of a file, or a descriptive placeholder on any error.

    Truncates at MAX_CHARS with a note so the model knows it's seeing partial content.
    Never raises — callers always get a string back.
    """
    path = Path(file_path)

    if not path.exists():
        return f"[file not found: {file_path}]"

    suffix = path.suffix.lower()

    if suffix == ".txt":
        return _read_text(path)
    elif suffix == ".csv":
        return _read_text(path)
    elif suffix == ".pdf":
        return _read_pdf(path)
    elif suffix == ".docx":
        return _read_docx(path)
    else:
        return (
            f"[file type not yet supported for content extraction: "
            f"{suffix if suffix else 'unknown extension'}]"
        )


def _read_text(path: Path) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return _truncate(content)
    except OSError as exc:
        return f"[error reading {path.name}: {exc}]"


def _read_pdf(path: Path) -> str:
    try:
        import pdfplumber
    except ImportError:
        return "[pdfplumber is not installed — run: pip install pdfplumber]"

    try:
        pages: list[str] = []
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(text)
        full_text = "\n\n".join(pages).strip()
        if not full_text:
            return (
                f"[no text extracted from {path.name} — "
                "the file may be a scanned image or an empty PDF]"
            )
        return _truncate(full_text)
    except Exception as exc:
        return f"[error reading PDF {path.name}: {exc}]"


def _read_docx(path: Path) -> str:
    try:
        import docx
    except ImportError:
        return "[python-docx is not installed — run: pip install python-docx]"

    try:
        doc = docx.Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n".join(paragraphs).strip()
        if not full_text:
            return f"[no text extracted from {path.name} — the document may be empty or image-only]"
        return _truncate(full_text)
    except Exception as exc:
        return f"[error reading Word document {path.name}: {exc}]"


def _truncate(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return (
        text[:MAX_CHARS]
        + f"\n\n[... content truncated at {MAX_CHARS} characters "
        f"({len(text) - MAX_CHARS} characters omitted) ...]"
    )
