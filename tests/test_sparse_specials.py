"""C2 specials-only sparse helpers."""

from __future__ import annotations

from rag.retrieve.sparse_specials import (
    sparse_from_query,
    specials_to_sparse,
    token_index,
)


def test_token_index_stable() -> None:
    assert token_index("StreamingLLM") == token_index("streamingllm")
    assert token_index("AWQ") != token_index("Dynamo")


def test_specials_to_sparse_empty() -> None:
    assert specials_to_sparse([]) is None


def test_sparse_from_query_gates_common() -> None:
    # Conceptual query without specials → None (no sparse fire)
    assert sparse_from_query("What is the main contribution of this paper?") is None
    vec = sparse_from_query("How does StreamingLLM attention sink work with AWQ?")
    assert vec is not None
    assert len(vec.indices) >= 1
    assert len(vec.indices) == len(vec.values)
