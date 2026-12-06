"""Minimal stdio MCP server for ATLAS tutor demo lab + lessons.

Run: ``python -m backend.mcp_tutor_server``

Tools (agents call these while chapters generate):
- list_demo_engines
- register_demo
- attach_demo_to_topic
- list_demos
- resolve_demos_for_topics
- upsert_lesson_section
- list_lessons

Chapter generation in ``backend.tutor.get_chapter`` also calls
``demo_lab.resolve_demos_for_topics`` so demos attach without an agent.
The agent+MCP loop is for custom demos/lessons beyond builtins.

Model split unchanged: Decisions / Chat / embeddings stay in the tutor API —
this MCP only mutates the demo/lesson registry on disk.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from backend import demo_lab


SERVER_INFO = {"name": "atlas-tutor-lab", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_demo_engines",
        "description": "List built-in interactive demo engines (params, viz, metrics).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "register_demo",
        "description": (
            "Scaffold/register a playable demo (engine, params, viz type, impact metrics) "
            "and optionally bind topics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {"type": "string"},
                "demo_id": {"type": "string"},
                "title": {"type": "string"},
                "topics": {"type": "array", "items": {"type": "string"}},
                "viz_type": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["engine"],
            "additionalProperties": True,
        },
    },
    {
        "name": "attach_demo_to_topic",
        "description": "Attach an existing demo to a chapter topic label.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "demo_id": {"type": "string"},
                "topic": {"type": "string"},
            },
            "required": ["demo_id", "topic"],
        },
    },
    {
        "name": "list_demos",
        "description": "List registered demos; optional topic filter.",
        "inputSchema": {
            "type": "object",
            "properties": {"topic": {"type": "string"}},
        },
    },
    {
        "name": "resolve_demos_for_topics",
        "description": "Pick demos for a chapter topic list (same path tutor uses).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topics": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer"},
            },
            "required": ["topics"],
        },
    },
    {
        "name": "upsert_lesson_section",
        "description": "Create/update lesson content for a topic (agent-authored chapter text).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lesson_key": {"type": "string"},
                "topic": {"type": "string"},
                "title": {"type": "string"},
                "content": {"type": "string"},
                "session_id": {"type": "string"},
                "chapter_index": {"type": "integer"},
                "demo_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["lesson_key", "topic", "title", "content"],
        },
    },
    {
        "name": "list_lessons",
        "description": "List stored lesson sections; optional topic filter.",
        "inputSchema": {
            "type": "object",
            "properties": {"topic": {"type": "string"}},
        },
    },
]


def _result(obj: Any) -> dict[str, Any]:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    return {"content": [{"type": "text", "text": text}]}


def call_tool(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    args = arguments or {}
    try:
        if name == "list_demo_engines":
            return _result(demo_lab.list_engines())
        if name == "register_demo":
            return _result(
                demo_lab.register_demo(
                    engine=str(args["engine"]),
                    demo_id=args.get("demo_id"),
                    title=args.get("title"),
                    topics=args.get("topics"),
                    viz_type=args.get("viz_type"),
                    description=args.get("description"),
                    metadata=args.get("metadata") if isinstance(args.get("metadata"), dict) else None,
                )
            )
        if name == "attach_demo_to_topic":
            return _result(
                demo_lab.attach_demo_to_topic(str(args["demo_id"]), str(args["topic"]))
            )
        if name == "list_demos":
            return _result(demo_lab.list_demos(topic=args.get("topic")))
        if name == "resolve_demos_for_topics":
            return _result(
                demo_lab.resolve_demos_for_topics(
                    list(args.get("topics") or []),
                    limit=int(args.get("limit") or 3),
                )
            )
        if name == "upsert_lesson_section":
            return _result(
                demo_lab.upsert_lesson_section(
                    lesson_key=str(args["lesson_key"]),
                    topic=str(args["topic"]),
                    title=str(args["title"]),
                    content=str(args["content"]),
                    session_id=args.get("session_id"),
                    chapter_index=args.get("chapter_index"),
                    demo_ids=args.get("demo_ids"),
                )
            )
        if name == "list_lessons":
            return _result(demo_lab.list_lessons(topic=args.get("topic")))
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"unknown tool: {name}"}],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
        }


def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        return {"jsonrpc": "2.0", "id": req_id, "result": call_tool(name, arguments)}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if req_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return None


def main() -> None:
    demo_lab.ensure_default_demos()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
