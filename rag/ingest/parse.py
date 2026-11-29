"""PDF / HTML / plaintext parse helpers."""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

from pypdf import PdfReader

_SCRIPT_RE = re.compile(r"<script[^>]*>.*?</script>", re.I | re.S)
_STYLE_RE = re.compile(r"<style[^>]*>.*?</style>", re.I | re.S)
_BR_RE = re.compile(r"<br\s*/?>", re.I)
_BLOCK_CLOSE_RE = re.compile(r"</(p|div|h[1-6]|li|tr|section|pre|article)>", re.I)
_H_OPEN_RE = re.compile(r"<h([1-3])[^>]*>", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_MD_CONTENT_RE = re.compile(
    r'<div[^>]*class="[^"]*sl-markdown-content[^"]*"[^>]*>([\s\S]*?)</div>\s*'
    r'(?:<footer|</article|<div class="pagination"|<script|</main)',
    re.I,
)
# MkDocs Material (Read the Docs): prefer the article body, not the nav shell.
_MKDOCS_ARTICLE_RE = re.compile(
    r'<article[^>]*class="[^"]*md-content__inner[^"]*"[^>]*>([\s\S]*?)</article>',
    re.I,
)
# PostgreSQL docs (www.postgresql.org/docs): DocBook body, not site chrome.
# Match to the pgContentWrap HTML comment (nested </div> would break non-greedy).
_PG_CONTENT_RE = re.compile(
    r'<div[^>]*id="docContent"[^>]*>([\s\S]*?)<!--\s*pgContentWrap\s*-->',
    re.I,
)
_MAIN_RE = re.compile(r"<main[^>]*>([\s\S]*?)</main>", re.I)
_ARTICLE_RE = re.compile(r"<article[^>]*>([\s\S]*?)</article>", re.I)
# Google SRE Book (and similar): chapter body lives in #content / data-type=chapter.
_CONTENT_ID_OPEN_RE = re.compile(r'<div[^>]*\bid=["\']content["\'][^>]*>', re.I)
_CHAPTER_SECTION_OPEN_RE = re.compile(
    r'<section[^>]*data-type=["\']chapter["\'][^>]*>',
    re.I,
)
_TAG_TOKEN_RE = re.compile(r"</?([a-zA-Z0-9]+)(?:\s[^>]*)?>", re.I)


def _balanced_inner(html: str, open_match: re.Match[str], tag: str) -> str | None:
    """Return inner HTML for a start tag, respecting nested same-tag elements."""
    start = open_match.end()
    depth = 1
    for token in _TAG_TOKEN_RE.finditer(html, start):
        name = token.group(1).lower()
        if name != tag.lower():
            continue
        raw = token.group(0)
        if raw.startswith("</"):
            depth -= 1
            if depth == 0:
                return html[start : token.start()]
        elif raw.endswith("/>"):
            continue
        else:
            depth += 1
    return None


def _prefer_sre_or_content_body(html: str) -> str | None:
    """Prefer #content or section[data-type=chapter] over <main> (avoids TOC nav)."""
    content_open = _CONTENT_ID_OPEN_RE.search(html)
    if content_open:
        inner = _balanced_inner(html, content_open, "div")
        if inner and len(inner.strip()) > 200:
            return inner
    chapter_open = _CHAPTER_SECTION_OPEN_RE.search(html)
    if chapter_open:
        inner = _balanced_inner(html, chapter_open, "section")
        if inner and len(inner.strip()) > 200:
            return inner
    return None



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


def html_to_text(html: str) -> str:
    """Extract readable text from a docs HTML page (Starlight / MkDocs / main)."""
    body_match = _MD_CONTENT_RE.search(html)
    if body_match:
        body = body_match.group(1)
    else:
        mk = _MKDOCS_ARTICLE_RE.search(html)
        if mk:
            body = mk.group(1)
        else:
            pg = _PG_CONTENT_RE.search(html)
            if pg:
                body = pg.group(1)
            else:
                preferred = _prefer_sre_or_content_body(html)
                if preferred is not None:
                    body = preferred
                else:
                    main_match = _MAIN_RE.search(html)
                    if main_match:
                        body = main_match.group(1)
                    else:
                        art = _ARTICLE_RE.search(html)
                        body = art.group(1) if art else html

    body = _SCRIPT_RE.sub("", body)
    body = _STYLE_RE.sub("", body)
    # Promote h1–h3 to Markdown ATX so section splitters see them.
    body = _H_OPEN_RE.sub(lambda m: "\n" + "#" * int(m.group(1)) + " ", body)
    body = _BR_RE.sub("\n", body)
    body = _BLOCK_CLOSE_RE.sub("\n", body)
    body = _TAG_RE.sub("", body)
    body = html_lib.unescape(body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def extract_document_text(path: Path) -> str:
    """Load document text from PDF, plaintext, Markdown, or HTML on disk."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_full_text(path)
    raw = path.read_text(encoding="utf-8")
    if suffix in {".html", ".htm"}:
        return html_to_text(raw)
    return raw
