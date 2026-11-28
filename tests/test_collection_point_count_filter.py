"""Doc/strategy-scoped collection_point_count uses filtered count API."""

from __future__ import annotations

from unittest.mock import MagicMock

from rag.retrieve.qdrant_ops import collection_point_count


def test_unfiltered_uses_collection_points_count() -> None:
    client = MagicMock()
    client.get_collection.return_value = MagicMock(points_count=42)
    assert collection_point_count(client, collection="c") == 42
    client.count.assert_not_called()


def test_filtered_uses_count_api() -> None:
    client = MagicMock()
    client.count.return_value = MagicMock(count=7)
    n = collection_point_count(
        client,
        collection="c",
        doc_id="arxiv:1706.03762",
        chunk_strategy_id="recursive_v1_c2800_o350_std",
    )
    assert n == 7
    client.get_collection.assert_not_called()
    client.count.assert_called_once()
    kwargs = client.count.call_args.kwargs
    assert kwargs["collection_name"] == "c"
    assert kwargs["exact"] is True
    assert kwargs["count_filter"] is not None
