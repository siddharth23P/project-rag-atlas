"""Tests for SQLite tutor memory + export/import bundle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend import tutor as tutor_svc
from backend import tutor_bundle
from backend import tutor_cache
from backend import tutor_memory


@pytest.fixture()
def mem_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(tutor_memory, "MEMORY_DIR", tmp_path / "tutor_memory")
    monkeypatch.setattr(tutor_memory, "DB_PATH", tmp_path / "tutor_memory" / "atlas_memory.sqlite")
    monkeypatch.setattr(tutor_svc, "SESSIONS_DIR", tmp_path / "tutor_sessions")
    monkeypatch.setattr(tutor_cache, "CACHE_DIR", tmp_path / "tutor_cache")
    monkeypatch.setattr(tutor_cache, "_mem", {})
    monkeypatch.setattr(tutor_bundle, "SESSIONS_DIR", tmp_path / "tutor_sessions")
    monkeypatch.setattr(tutor_bundle, "LAB_DIR", tmp_path / "tutor_lab")
    monkeypatch.setattr(tutor_bundle, "EXPORTS_DIR", tmp_path / "exports")
    monkeypatch.setattr(
        tutor_cache,
        "_default_embed",
        lambda text: [1.0, 0.0, 0.0],
    )
    tutor_memory.ensure_schema()
    return tmp_path


def test_upsert_session_and_stats(mem_tmp: Path) -> None:
    session = {
        "session_id": "abc123",
        "subject": "A · B",
        "phase": "diagnostic",
        "mastery_gate": 0.8,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "mind_map": {
            "nodes": [
                {
                    "id": "n_attn",
                    "label": "attention",
                    "kind": "concept",
                    "paper_id": "arxiv:1",
                    "understanding": 0.5,
                    "mastery": 0.5,
                    "status": "learning",
                    "source": "test",
                }
            ],
            "edges": [
                {
                    "id": "e1",
                    "source": "n_attn",
                    "target": "n_attn",
                    "rel": "related",
                    "weight": 0.4,
                }
            ],
        },
        "papers": {
            "arxiv:1": {
                "doc_id": "arxiv:1",
                "title": "P1",
                "mastery": 0.5,
                "status": "active",
                "cleared_gates": [],
                "topics": ["attention"],
            }
        },
        "deferred_corrections": [],
    }
    # Self-edge would be odd but table accepts it; use two nodes instead.
    session["mind_map"]["nodes"].append(
        {
            "id": "n_ffn",
            "label": "ffn",
            "kind": "concept",
            "paper_id": "arxiv:1",
            "understanding": 0.2,
            "mastery": 0.2,
            "status": "gap",
            "source": "test",
        }
    )
    session["mind_map"]["edges"] = [
        {
            "id": "e1",
            "source": "n_attn",
            "target": "n_ffn",
            "rel": "prereq",
            "weight": 0.8,
        }
    ]
    tutor_memory.upsert_session(session)
    loaded = tutor_memory.load_session("abc123")
    assert loaded and loaded["subject"] == "A · B"
    st = tutor_memory.stats()
    assert st["sessions"] == 1
    assert st["graph_nodes"] == 2
    assert st["paper_mastery"] == 1


def test_export_import_roundtrip(mem_tmp: Path) -> None:
    sid = "deadbeef"
    session = {
        "session_id": sid,
        "subject": "Pair",
        "phase": "ready",
        "mastery_gate": 0.9,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "mind_map": {"nodes": [], "edges": []},
        "papers": {
            "arxiv:9": {
                "doc_id": "arxiv:9",
                "title": "X",
                "mastery": 0.91,
                "status": "cleared",
                "cleared_gates": [0.8],
            }
        },
        "deferred_corrections": [
            {
                "id": "d1",
                "source_chapter": 1,
                "reveal_at_chapter": 3,
                "topic": "t",
                "revealed": False,
            }
        ],
    }
    tutor_svc.save_session(session)
    tutor_cache.store("unit", "hello-cache-key", {"v": 1})

    zip_path = mem_tmp / "bundle.zip"
    manifest = tutor_bundle.export_bundle(zip_path, with_qdrant_snapshot=False)
    assert manifest["format"] == "atlas-tutor-bundle"
    assert zip_path.is_file()

    # Wipe local state
    for p in (mem_tmp / "tutor_sessions").glob("*.json"):
        p.unlink()
    for p in (mem_tmp / "tutor_cache").glob("*.jsonl"):
        p.unlink()
    tutor_memory.db_path().unlink()
    tutor_cache._mem.clear()

    result = tutor_bundle.import_bundle(zip_path)
    assert result["ok"] is True
    assert tutor_memory.load_session(sid)["mastery_gate"] == 0.9
    assert (mem_tmp / "tutor_sessions" / f"{sid}.json").is_file()
    assert any((mem_tmp / "tutor_cache").glob("*.jsonl"))


def test_save_session_writes_sqlite(mem_tmp: Path) -> None:
    tutor_svc.save_session(
        {
            "session_id": "cafe01",
            "subject": "s",
            "phase": "boot",
            "mastery_gate": 0.8,
            "mind_map": {"nodes": [], "edges": []},
            "papers": {},
        }
    )
    assert tutor_memory.load_session("cafe01") is not None


def test_zip_slip_rejected(mem_tmp: Path) -> None:
    import zipfile

    evil = mem_tmp / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../outside.txt", "nope")
        zf.writestr("MANIFEST.json", "{}")
    with pytest.raises(ValueError, match="zip slip|absolute"):
        tutor_bundle._extract_to(evil, mem_tmp / "extracted")


def test_import_path_must_stay_under_data_dir(mem_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend import app as app_mod
    import rag.config.paths as paths_mod

    monkeypatch.setenv("TUTOR_HTTP_CONTROL", "1")
    monkeypatch.setattr(paths_mod, "DATA_DIR", mem_tmp)
    body = app_mod.TutorImportRequest(path="/etc/passwd")
    with pytest.raises(Exception) as exc:
        app_mod.tutor_import(body)
    detail = getattr(exc.value, "detail", str(exc.value))
    assert "data directory" in str(detail).lower() or "under" in str(detail).lower()


def test_http_export_requires_control_plane(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend import app as app_mod

    monkeypatch.delenv("TUTOR_HTTP_CONTROL", raising=False)
    with pytest.raises(Exception) as exc:
        app_mod.tutor_export(app_mod.TutorExportRequest())
    assert getattr(exc.value, "status_code", None) == 403
