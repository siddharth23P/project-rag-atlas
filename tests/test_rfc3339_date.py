"""published_date → RFC3339 for Qdrant DATETIME indexes."""

from __future__ import annotations

from datetime import date

from rag.ingest.chunk import rfc3339_date


def test_rfc3339_from_date() -> None:
    assert rfc3339_date(date(2017, 6, 12)) == "2017-06-12T00:00:00Z"


def test_rfc3339_from_iso_date_string() -> None:
    assert rfc3339_date("2017-06-12") == "2017-06-12T00:00:00Z"


def test_rfc3339_passthrough_zulu() -> None:
    assert rfc3339_date("2017-06-12T00:00:00Z") == "2017-06-12T00:00:00Z"


def test_rfc3339_none() -> None:
    assert rfc3339_date(None) is None
