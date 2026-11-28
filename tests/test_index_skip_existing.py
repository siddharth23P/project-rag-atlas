"""index_doc / run_index skips re-embed when shared Qdrant already has doc_id."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from rag.ingest.index_pipeline import run_index
from rag.models.chunk import ChunkConfig, ChunkStrategy
from scripts import index_doc as index_doc_script


DOC_ID = "arxiv:1706.03762"
STRATEGY = "agentic_v1_c1000_o0_std"


def test_run_index_skips_when_doc_points_exist() -> None:
    client = MagicMock()
    with (
        patch("rag.ingest.index_pipeline.get_qdrant_client", return_value=client),
        patch("rag.ingest.index_pipeline.ensure_collection", return_value="exists:x"),
        patch(
            "rag.ingest.index_pipeline.collection_point_count",
            side_effect=[42, 1000],  # existing for doc_id, then total
        ) as count,
        patch("rag.ingest.index_pipeline.embed_texts") as embed,
        patch("rag.ingest.index_pipeline.upsert_chunks") as upsert,
    ):
        result = run_index(
            DOC_ID,
            config=ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0),
            use_locked_chunks=True,
            force=False,
        )
    assert result.skipped is True
    assert result.points_upserted == 0
    assert result.collection_points == 1000
    assert result.skip_reason is not None
    assert DOC_ID in result.skip_reason
    assert count.call_args_list[0].kwargs.get("doc_id") == DOC_ID or (
        len(count.call_args_list[0].args) >= 1
    )
    # First count call must scope by doc_id
    assert count.call_args_list[0].kwargs["doc_id"] == DOC_ID
    embed.assert_not_called()
    upsert.assert_not_called()


def test_run_index_force_bypasses_skip(tmp_path: Path) -> None:
    """With force=True, skip check is not used to abort before embed path."""
    client = MagicMock()
    fake_chunks = [
        MagicMock(
            text="hello",
            chunk_id=f"{DOC_ID}::c0000",
            chunk_strategy_id=STRATEGY,
            payload=lambda: {"doc_id": DOC_ID},
        )
    ]
    with (
        patch("rag.ingest.index_pipeline.get_qdrant_client", return_value=client),
        patch("rag.ingest.index_pipeline.ensure_collection", return_value="exists:x"),
        patch(
            "rag.ingest.index_pipeline.collection_point_count",
            return_value=0,
        ),
        patch(
            "rag.ingest.index_pipeline._chunks_from_lock",
            return_value=fake_chunks,
        ),
        patch("rag.ingest.index_pipeline.require_openai_api_key"),
        patch(
            "rag.ingest.index_pipeline.embed_texts",
            return_value=[[0.0] * 8],
        ) as embed,
        patch("rag.ingest.index_pipeline.upsert_chunks", return_value=1) as upsert,
        patch(
            "rag.ingest.index_pipeline.update_meta_chunk_strategy",
            return_value=Path("data/meta/arxiv_1706.03762.json"),
        ),
        patch.object(client, "delete"),
    ):
        result = run_index(
            DOC_ID,
            config=ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0),
            use_locked_chunks=True,
            force=True,
        )
    assert result.skipped is False
    assert result.points_upserted == 1
    embed.assert_called_once()
    upsert.assert_called_once()


def test_index_doc_cli_reports_skip(capsys) -> None:
    skipped = MagicMock(
        doc_id=DOC_ID,
        chunk_strategy_id=STRATEGY,
        chunk_count=0,
        points_upserted=0,
        collection_points=500,
        meta_path=Path("data/meta/x.json"),
        blocked=None,
        skipped=True,
        skip_reason=f"skip: collection already has 12 point(s) for doc_id={DOC_ID}",
    )
    with patch("scripts.index_doc.run_index", return_value=skipped):
        code = index_doc_script.main(["--doc-id", DOC_ID, "--from-lock"])
    assert code == 0
    out = capsys.readouterr().out
    assert "skipped" in out
    assert "Index skipped" in out
