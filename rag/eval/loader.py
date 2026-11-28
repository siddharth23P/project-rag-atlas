"""Load and validate Phase 1 gold eval JSON (Step 3)."""

from __future__ import annotations

from pathlib import Path

from rag.config.paths import doc_id_to_slug, eval_path_for
from rag.models.eval_case import EvalSet


def load_eval_set(path: Path | str) -> EvalSet:
    """Parse a gold file; raises ValidationError on schema mismatch."""
    return EvalSet.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_eval_set_for_doc(doc_id: str, *, eval_dir: Path | None = None) -> EvalSet:
    """Load ``data/eval/<slug>.json`` for ``doc_id``."""
    path = (
        Path(eval_dir) / f"{doc_id_to_slug(doc_id)}.json"
        if eval_dir is not None
        else eval_path_for(doc_id)
    )
    return load_eval_set(path)
