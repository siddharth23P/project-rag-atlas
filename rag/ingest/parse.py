"""PDF parse helpers (page count + light text peek)."""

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
