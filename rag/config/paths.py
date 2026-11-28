"""Filesystem paths for Phase 1 ingest artifacts."""

from __future__ import annotations

from pathlib import Path

# Repo root = parents[2] from rag/config/paths.py → rag/config → rag → root
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
META_DIR = DATA_DIR / "meta"
EVAL_DIR = DATA_DIR / "eval"
RECEIPTS_DIR = DATA_DIR / "receipts"
SEEDS_DIR = DATA_DIR / "seeds"
SEED_LIST_PATH = SEEDS_DIR / "seed_list.json"


def doc_id_to_slug(doc_id: str) -> str:
    """Filesystem-safe slug; doc_id itself keeps the arxiv: / doi: form."""
    return doc_id.replace(":", "_").replace("/", "_")


def pdf_path_for(doc_id: str) -> Path:
    return RAW_DIR / f"{doc_id_to_slug(doc_id)}.pdf"


def meta_path_for(doc_id: str) -> Path:
    return META_DIR / f"{doc_id_to_slug(doc_id)}.json"


def receipt_path_for(doc_id: str) -> Path:
    return RECEIPTS_DIR / f"{doc_id_to_slug(doc_id)}.receipt.json"


def eval_path_for(doc_id: str) -> Path:
    return EVAL_DIR / f"{doc_id_to_slug(doc_id)}.json"


def ensure_data_dirs() -> None:
    for d in (RAW_DIR, META_DIR, EVAL_DIR, RECEIPTS_DIR, SEEDS_DIR):
        d.mkdir(parents=True, exist_ok=True)
