"""Unit tests for Batch API helpers (mocked OpenAI — no live network)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag.openai_batch import (
    chat_completions_batch,
    embed_texts_batch,
    should_use_batch,
    submit_and_await_batch,
)


def test_should_use_batch_respects_override_and_min(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_USE_BATCH", "1")
    monkeypatch.setenv("OPENAI_BATCH_MIN_ITEMS", "8")
    from rag.config.settings import get_settings

    get_settings.cache_clear()
    assert should_use_batch(10) is True
    assert should_use_batch(3) is False
    assert should_use_batch(100, override=False) is False
    # override True still requires min_items
    assert should_use_batch(1, override=True) is False
    assert should_use_batch(8, override=True) is True
    get_settings.cache_clear()


def test_submit_and_await_batch_parses_output() -> None:
    out_lines = [
        json.dumps(
            {
                "custom_id": "a",
                "response": {
                    "status_code": 200,
                    "body": {"choices": [{"message": {"content": " hi "}}]},
                },
            }
        )
    ]
    files = MagicMock()
    files.create.return_value = SimpleNamespace(id="file-in")
    files.content.return_value = SimpleNamespace(text="\n".join(out_lines) + "\n")

    batches = MagicMock()
    batches.create.return_value = SimpleNamespace(id="batch-1", status="validating")
    batches.retrieve.return_value = SimpleNamespace(
        id="batch-1",
        status="completed",
        output_file_id="file-out",
        error_file_id=None,
    )

    client = MagicMock()
    client.files = files
    client.batches = batches

    job = submit_and_await_batch(
        [
            {
                "custom_id": "a",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": "m", "messages": []},
            }
        ],
        endpoint="/v1/chat/completions",
        client=client,
        poll_seconds=0.01,
        timeout_seconds=5,
    )
    assert job.batch_id == "batch-1"
    assert job.n_succeeded == 1
    assert "a" in job.results_by_custom_id


def test_embed_texts_batch_preserves_order() -> None:
    # One request covering 2 texts
    body = {
        "data": [
            {"index": 1, "embedding": [0.2, 0.2]},
            {"index": 0, "embedding": [0.1, 0.1]},
        ]
    }
    out_lines = [
        json.dumps(
            {
                "custom_id": "emb-000000",
                "response": {"status_code": 200, "body": body},
            }
        )
    ]
    files = MagicMock()
    files.create.return_value = SimpleNamespace(id="file-in")
    files.content.return_value = SimpleNamespace(text="\n".join(out_lines) + "\n")
    batches = MagicMock()
    batches.create.return_value = SimpleNamespace(id="batch-e", status="validating")
    batches.retrieve.return_value = SimpleNamespace(
        id="batch-e",
        status="completed",
        output_file_id="file-out",
        error_file_id=None,
    )
    client = MagicMock()
    client.files = files
    client.batches = batches

    vectors = embed_texts_batch(["a", "b"], model="text-embedding-3-small", client=client)
    assert vectors == [[0.1, 0.1], [0.2, 0.2]]


def test_embed_query_forces_sync_when_batch_env_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interactive retrieve must not wait on Batch even if OPENAI_USE_BATCH=1."""
    from rag.config.settings import get_settings
    from rag.ingest import embed as embed_mod

    monkeypatch.setenv("OPENAI_USE_BATCH", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    get_settings.cache_clear()

    called: dict[str, object] = {}

    def fake_embed_texts(texts, *, model=None, use_batch=None):  # noqa: ANN001
        called["use_batch"] = use_batch
        called["n"] = len(texts)
        return [[0.0, 1.0]]

    monkeypatch.setattr(embed_mod, "embed_texts", fake_embed_texts)
    # Bypass require_openai_api_key path inside embed_texts by calling embed_query
    # which wraps embed_texts(..., use_batch=False).
    out = embed_mod.embed_query("hello")
    assert out == [0.0, 1.0]
    assert called["use_batch"] is False
    assert called["n"] == 1
    get_settings.cache_clear()


def test_chat_completions_batch_extracts_content() -> None:
    out_lines = [
        json.dumps(
            {
                "custom_id": "q1",
                "response": {
                    "status_code": 200,
                    "body": {"choices": [{"message": {"content": "answer"}}]},
                },
            }
        )
    ]
    files = MagicMock()
    files.create.return_value = SimpleNamespace(id="file-in")
    files.content.return_value = SimpleNamespace(text="\n".join(out_lines) + "\n")
    batches = MagicMock()
    batches.create.return_value = SimpleNamespace(id="batch-c", status="validating")
    batches.retrieve.return_value = SimpleNamespace(
        id="batch-c",
        status="completed",
        output_file_id="file-out",
        error_file_id=None,
    )
    client = MagicMock()
    client.files = files
    client.batches = batches

    out = chat_completions_batch(
        [
            {
                "custom_id": "q1",
                "body": {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            }
        ],
        client=client,
    )
    assert out == {"q1": "answer"}
