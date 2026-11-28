"""HTTPS host allowlist for PDF downloads (no open crawl)."""

from __future__ import annotations

from urllib.parse import urlparse

# Primary: arXiv PDF hosts. Optional OA hosts may be added later.
ALLOWED_PDF_HOSTS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "export.arxiv.org",
        "www.arxiv.org",
        # CDN / mirrors commonly used by arXiv redirects
        "arxiv.org",
        "export.arxiv.org",
        "cfcdn.arxiv.org",
        "ar5iv.labs.arxiv.org",
    }
)


def host_allowed(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    if host in ALLOWED_PDF_HOSTS:
        return True
    # Allow arxiv.org subdomains (e.g. regional CDN)
    return host.endswith(".arxiv.org")
