"""PDF parse helpers (page count + text extract)."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def page_count(pdf_path: Path) -> int:
    reader = PdfReader(str(pdf_path))
    return len(reader.pages)


def first_page_text(pdf_path: Path, max_chars: int = 2000) -> str:
    reader = PdfReader(str(pdf_path))
    if not reader.pages:
        return ""
    text = reader.pages[0].extract_text() or ""
    return text[:max_chars]


def extract_full_text(pdf_path: Path) -> str:
    """Extract plain text from all pages (page breaks as blank lines)."""
    reader = PdfReader(str(pdf_path))
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        if t.strip():
            parts.append(t.strip())
    return "\n\n".join(parts)
