"""ensure_collection backfills missing payload indexes."""

from __future__ import annotations

from typing import Any

from rag.retrieve import qdrant_ops as qo


class _FakeCollections:
    def __init__(self, names: list[str]) -> None:
        self.collections = [type("C", (), {"name": n})() for n in names]


class _FakeClient:
    def __init__(self, *, exists: bool, payload_schema: dict[str, Any] | None) -> None:
        self._exists = exists
        self._payload_schema = payload_schema or {}
        self.created_collection = False
        self.created_indexes: list[str] = []

    def get_collections(self) -> _FakeCollections:
        return _FakeCollections(["research_chunks_v1"] if self._exists else [])

    def get_collection(self, name: str) -> Any:
        return type("Info", (), {"payload_schema": dict(self._payload_schema)})()

    def create_collection(self, **kwargs: Any) -> None:
        self.created_collection = True

    def create_payload_index(self, **kwargs: Any) -> None:
        self.created_indexes.append(kwargs["field_name"])


def test_creates_collection_and_indexes(monkeypatch: Any) -> None:
    client = _FakeClient(exists=False, payload_schema=None)
    monkeypatch.setattr(qo, "get_settings", lambda: type("S", (), {
        "qdrant_collection": "research_chunks_v1",
        "embedding_dim": 1536,
    })())
    status = qo.ensure_collection(client)
    assert status.startswith("created:")
    assert client.created_collection
    assert set(client.created_indexes) == {name for name, _ in qo.PAYLOAD_INDEXES}


def test_backfills_missing_indexes_on_existing(monkeypatch: Any) -> None:
    # Pretend only doc_id index exists
    client = _FakeClient(exists=True, payload_schema={"doc_id": {}})
    monkeypatch.setattr(qo, "get_settings", lambda: type("S", (), {
        "qdrant_collection": "research_chunks_v1",
        "embedding_dim": 1536,
    })())
    status = qo.ensure_collection(client)
    assert status.startswith("exists:research_chunks_v1+indexes:")
    assert "doc_id" not in client.created_indexes
    assert "chunk_strategy_id" in client.created_indexes
