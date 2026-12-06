"""Demo lab registry + MCP tool dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend import demo_lab
from backend import mcp_tutor_server as mcp
from backend import mind_graph


@pytest.fixture()
def lab_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(demo_lab, "LAB_DIR", tmp_path / "tutor_lab")
    monkeypatch.setattr(demo_lab, "DEMOS_PATH", tmp_path / "tutor_lab" / "demos.json")
    monkeypatch.setattr(demo_lab, "LESSONS_PATH", tmp_path / "tutor_lab" / "lessons.json")
    return tmp_path


def test_register_and_resolve(lab_tmp: Path) -> None:
    demo_lab.ensure_default_demos()
    d = demo_lab.register_demo(
        engine="softmax_temperature",
        demo_id="custom-soft",
        topics=["attention", "transformers"],
    )
    assert d["id"] == "custom-soft"
    demo_lab.attach_demo_to_topic("custom-soft", "scaled-dot-product")
    resolved = demo_lab.resolve_demos_for_topics(["attention", "rag"], limit=3)
    assert resolved
    assert any(x["engine"] for x in resolved)


def test_mcp_tools_list_and_call(lab_tmp: Path) -> None:
    init = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init and init["result"]["serverInfo"]["name"] == "atlas-tutor-lab"
    listed = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "register_demo" in names
    assert "upsert_lesson_section" in names
    called = mcp.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "list_demo_engines",
                "arguments": {},
            },
        }
    )
    assert "content" in called["result"]


def test_mind_graph_decisions_edges() -> None:
    def decide(*, input, questions):
        answers = []
        for q in questions:
            if q["type"] == "predicate":
                answers.append({"type": "predicate", "name": q["name"], "probability": 0.7})
            elif q["type"] == "choice":
                vals = [c["value"] for c in q.get("choices") or []]
                choice = "prereq" if "prereq" in vals else vals[0]
                answers.append({"type": "choice", "name": q["name"], "choice": choice, "confidence": 0.6})
        return {"answers": answers}

    g = mind_graph.decisions_update_graph(
        None,
        subject="transformers",
        ratings=[
            {"topic": "attention", "passed": True, "understanding": 0.8},
            {"topic": "softmax", "passed": False, "understanding": 0.2},
            {"topic": "positional", "passed": True, "understanding": 0.5},
        ],
        decision_fn=decide,
        source="diagnostic",
    )
    assert len(g["nodes"]) == 3
    assert g["edges"]
    assert all(e["rel"] in {"prereq", "related", "mastery"} for e in g["edges"])
    pub = mind_graph.public_graph(g)
    assert "nodes" in pub and "edges" in pub
