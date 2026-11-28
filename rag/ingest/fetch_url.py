"""Allowlisted HTTPS URL fetches for Wave E Batch 3 library docs (no open crawl)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from rag.config.allowlist import url_host_allowed
from rag.ingest.fetch import sha256_bytes
from rag.ingest.parse import html_to_text
from rag.ingest.rate_limit import URL_LIMITER

USER_AGENT = (
    "Mozilla/5.0 (compatible; project-rag-atlas/0.1; research-ingest; "
    "+https://github.com/siddharth23P/project-rag-atlas)"
)

MIN_HTML_BYTES = 500
MAX_HTML_BYTES = 5 * 1024 * 1024

_TITLE_RE = re.compile(r"<title>([^<]+)</title>", re.I)


@dataclass(frozen=True)
class SeedPage:
    url: str
    title: str
    final_url: str
    html: str
    text: str
    sha256: str


@dataclass(frozen=True)
class UrlDocBundle:
    doc_id: str
    title: str
    source_url: str
    seed_urls: list[str]
    pages: list[SeedPage]
    concatenated_text: str
    content_sha256: str
    byte_size: int


def doc_id_for_url_slug(slug: str) -> str:
    s = slug.strip().lower().replace(" ", "-")
    s = re.sub(r"^url:", "", s)
    s = re.sub(r"[^a-z0-9._-]+", "-", s).strip("-")
    if not s:
        raise ValueError(f"empty URL doc slug: {slug!r}")
    return f"url:{s}"


def _page_title(html: str, fallback: str) -> str:
    m = _TITLE_RE.search(html)
    if not m:
        return fallback
    title = " ".join(html_lib_unescape(m.group(1)).split())
    # Strip site suffix: "Models | Pydantic Docs" → "Models"
    if "|" in title:
        title = title.split("|", 1)[0].strip()
    return title or fallback


def html_lib_unescape(s: str) -> str:
    import html as html_lib

    return html_lib.unescape(s)


def fetch_seed_page(
    url: str,
    *,
    client: httpx.Client | None = None,
) -> SeedPage:
    """GET one allowlisted HTTPS seed page; return HTML + extracted text."""
    if not url.lower().startswith("https://"):
        raise PermissionError(f"URL must be HTTPS: {url}")
    if not url_host_allowed(url):
        raise PermissionError(
            f"URL host not on allowlist: {urlparse(url).hostname!r} ({url})"
        )

    own = client is None
    client = client or httpx.Client(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )
    try:
        URL_LIMITER.wait()
        resp = client.get(url)
        resp.raise_for_status()
        final = str(resp.url)
        if not url_host_allowed(final):
            raise PermissionError(
                f"Redirect left allowlist: {urlparse(final).hostname!r} ({final})"
            )
        data = resp.content
        if not (MIN_HTML_BYTES <= len(data) <= MAX_HTML_BYTES):
            raise ValueError(
                f"body size {len(data)} outside bounds "
                f"[{MIN_HTML_BYTES}, {MAX_HTML_BYTES}] for {url}"
            )
        body = data.decode(resp.encoding or "utf-8", errors="replace")
        ctype = (resp.headers.get("content-type") or "").lower()
        path = urlparse(final).path.lower()
        host = (urlparse(final).hostname or "").lower()

        # PyPI JSON API — project pages are JS-walled; description is the README.
        if (
            host.endswith("pypi.org")
            and path.startswith("/pypi/")
            and path.rstrip("/").endswith("/json")
            and "json" in ctype
        ):
            payload = json.loads(body)
            info = payload.get("info") or {}
            name = (info.get("name") or path.split("/")[2] or "package").strip()
            summary = (info.get("summary") or "").strip()
            desc = (info.get("description") or "").strip()
            parts = [p for p in (f"# {name}", summary, desc) if p]
            text = "\n\n".join(parts).strip()
            html = body  # provenance: raw JSON
            title = name
        else:
            is_plain = (
                path.endswith(".md")
                or path.endswith(".markdown")
                or path.endswith(".rst")
                or "text/markdown" in ctype
                or "text/plain" in ctype
                or "text/x-rst" in ctype
            )
            if is_plain and "<html" not in body[:500].lower():
                text = body.strip()
                html = body  # raw markdown/rst stored for provenance
                leaf = (
                    path.rsplit("/", 1)[-1]
                    .removesuffix(".md")
                    .removesuffix(".markdown")
                    .removesuffix(".rst")
                )
                title = leaf or urlparse(final).path.rsplit("/", 2)[-2] or url
            else:
                html = body
                text = html_to_text(html)
                title = _page_title(
                    html, fallback=urlparse(final).path.rsplit("/", 2)[-2] or url
                )
        if len(text.strip()) < 80:
            raise ValueError(f"Extracted text too short for {url}")
        return SeedPage(
            url=url,
            title=title,
            final_url=final,
            html=html,
            text=text,
            sha256=sha256_bytes(data),
        )
    finally:
        if own:
            client.close()


def concatenate_seed_pages(pages: list[SeedPage]) -> str:
    """Build a single plaintext corpus with numbered page headings for section split."""
    parts: list[str] = []
    for i, page in enumerate(pages, start=1):
        heading = f"# {i} {page.title}"
        parts.append(
            f"{heading}\nURL: {page.url}\n\n{page.text.strip()}\n"
        )
    return "\n\n".join(parts).strip() + "\n"


def fetch_url_doc(
    *,
    doc_id: str,
    seed_urls: list[str],
    title: str,
    source_url: str,
    dest_text: Path,
) -> UrlDocBundle:
    """Fetch bounded seed URLs only (no link crawl); write concatenated ``.txt``."""
    if not seed_urls:
        raise ValueError("seed_urls must be non-empty")
    # Deduplicate while preserving order
    seen: set[str] = set()
    urls: list[str] = []
    for u in seed_urls:
        if u not in seen:
            seen.add(u)
            urls.append(u)

    pages: list[SeedPage] = []
    with httpx.Client(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for u in urls:
            pages.append(fetch_seed_page(u, client=client))

    text = concatenate_seed_pages(pages)
    raw = text.encode("utf-8")
    digest = sha256_bytes(raw)
    dest_text.parent.mkdir(parents=True, exist_ok=True)
    dest_text.write_bytes(raw)

    return UrlDocBundle(
        doc_id=doc_id,
        title=title,
        source_url=source_url,
        seed_urls=urls,
        pages=pages,
        concatenated_text=text,
        content_sha256=digest,
        byte_size=len(raw),
    )
