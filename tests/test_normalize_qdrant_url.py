"""HTTPS Qdrant URL port normalization (Cloudflare / reverse-proxy)."""

from __future__ import annotations

from rag.retrieve.qdrant_ops import normalize_qdrant_url


def test_https_portless_becomes_443() -> None:
    assert (
        normalize_qdrant_url("https://buck-watched-supporting-evans.trycloudflare.com")
        == "https://buck-watched-supporting-evans.trycloudflare.com:443"
    )
    assert (
        normalize_qdrant_url("https://example.com/")
        == "https://example.com:443"
    )


def test_https_explicit_port_preserved() -> None:
    assert (
        normalize_qdrant_url("https://example.com:8443/path")
        == "https://example.com:8443/path"
    )


def test_http_localhost_unchanged() -> None:
    assert normalize_qdrant_url("http://localhost:6333") == "http://localhost:6333"
