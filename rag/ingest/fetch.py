"""arXiv metadata + PDF download with rate limits and validation."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import httpx

from rag.config.allowlist import host_allowed
from rag.ingest.rate_limit import ARXIV_LIMITER

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{arxiv_id}.pdf"
ARXIV_ABS = "https://arxiv.org/abs/{arxiv_id}"

MIN_PDF_BYTES = 50 * 1024
MAX_PDF_BYTES = 50 * 1024 * 1024

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass
class ArxivMeta:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str | None
    published_date: date | None
    source_url: str
    pdf_url: str


def normalize_arxiv_id(raw: str) -> str:
    """Accept '1706.03762', 'arxiv:1706.03762', or abs/pdf URLs."""
    s = raw.strip()
    s = re.sub(r"^arxiv:", "", s, flags=re.I)
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]+\.[0-9]+)(v\d+)?", s)
    if m:
        return m.group(1)
    m = re.match(r"^([0-9]+\.[0-9]+)(v\d+)?$", s)
    if m:
        return m.group(1)
    raise ValueError(f"Unrecognized arXiv id: {raw!r}")


def doc_id_for_arxiv(arxiv_id: str) -> str:
    return f"arxiv:{normalize_arxiv_id(arxiv_id)}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_arxiv_atom(arxiv_id: str, client: httpx.Client | None = None) -> ArxivMeta:
    """Query export.arxiv.org Atom API (rate-limited)."""
    aid = normalize_arxiv_id(arxiv_id)
    own = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=True)
    try:
        ARXIV_LIMITER.wait()
        resp = client.get(ARXIV_API, params={"id_list": aid})
        resp.raise_for_status()
        return _parse_atom(resp.text, aid)
    finally:
        if own:
            client.close()


def _parse_atom(xml_text: str, expected_id: str) -> ArxivMeta:
    root = ET.fromstring(xml_text)
    entry = root.find("atom:entry", _ATOM_NS)
    if entry is None:
        raise RuntimeError(f"No Atom entry for arXiv:{expected_id}")

    title_el = entry.find("atom:title", _ATOM_NS)
    title = " ".join((title_el.text or "").split()) if title_el is not None else ""

    authors: list[str] = []
    for a in entry.findall("atom:author", _ATOM_NS):
        name = a.find("atom:name", _ATOM_NS)
        if name is not None and name.text:
            authors.append(name.text.strip())

    summary_el = entry.find("atom:summary", _ATOM_NS)
    abstract = None
    if summary_el is not None and summary_el.text:
        abstract = " ".join(summary_el.text.split())

    published_date: date | None = None
    pub_el = entry.find("atom:published", _ATOM_NS)
    if pub_el is not None and pub_el.text:
        published_date = date.fromisoformat(pub_el.text[:10])

    # Prefer id element; fall back to constructed abs URL
    id_el = entry.find("atom:id", _ATOM_NS)
    source_url = ARXIV_ABS.format(arxiv_id=expected_id)
    if id_el is not None and id_el.text:
        source_url = id_el.text.strip().replace("http://", "https://")

    pdf_url = ARXIV_PDF.format(arxiv_id=expected_id)
    for link in entry.findall("atom:link", _ATOM_NS):
        if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
            href = link.attrib.get("href")
            if href:
                pdf_url = href.replace("http://", "https://")
                break

    return ArxivMeta(
        arxiv_id=expected_id,
        title=title,
        authors=authors,
        abstract=abstract,
        published_date=published_date,
        source_url=source_url,
        pdf_url=pdf_url,
    )


def download_pdf(
    pdf_url: str,
    dest: Path,
    *,
    client: httpx.Client | None = None,
) -> tuple[bytes, str]:
    """Download PDF from allowlisted host; validate magic + size; write dest.

    Returns (bytes, sha256_hex).
    """
    if not host_allowed(pdf_url):
        raise PermissionError(
            f"PDF host not on allowlist: {urlparse(pdf_url).hostname!r} ({pdf_url})"
        )

    own = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        ARXIV_LIMITER.wait()
        resp = client.get(pdf_url)
        resp.raise_for_status()

        # After redirects, final URL must still be allowlisted
        final = str(resp.url)
        if not host_allowed(final):
            raise PermissionError(
                f"Redirect left allowlist: {urlparse(final).hostname!r} ({final})"
            )

        data = resp.content
        if not data.startswith(b"%PDF-"):
            raise ValueError("Downloaded bytes are not a PDF (%PDF- magic missing)")
        if not (MIN_PDF_BYTES <= len(data) <= MAX_PDF_BYTES):
            raise ValueError(
                f"PDF size {len(data)} outside bounds "
                f"[{MIN_PDF_BYTES}, {MAX_PDF_BYTES}]"
            )

        digest = sha256_bytes(data)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return data, digest
    finally:
        if own:
            client.close()
