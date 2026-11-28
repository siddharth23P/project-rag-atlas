"""Per-doc download receipts (checksum + provenance)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from rag.config.paths import receipt_path_for


class FetchReceipt(BaseModel):
    doc_id: str
    # arXiv ingest fills this; URL ingest leaves it null.
    arxiv_id: str | None = None
    pdf_url: str | None = None
    pdf_path: str
    pdf_sha256: str
    byte_size: int
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = "arxiv"
    ok: bool = True
    notes: list[str] = Field(default_factory=list)
    seed_urls: list[str] = Field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def write_receipt(receipt: FetchReceipt, path: Path | None = None) -> Path:
    out = path or receipt_path_for(receipt.doc_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(receipt.to_json_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out
