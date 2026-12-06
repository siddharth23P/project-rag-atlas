"""FastAPI entry: health, retrieve, LangGraph chat, adaptive tutor.

Run: ``uvicorn backend.app:app --host 127.0.0.1 --port 8000``
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import tutor as tutor_svc
from backend import ux_improve as ux_improve_svc
from backend import ux_metrics as ux_metrics_svc
from backend import ux_pr_gate as ux_pr_gate_svc
from backend.graph import run_rag
from rag.config import get_settings
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve
from rag.retrieve.qdrant_ops import collection_point_count, get_qdrant_client

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _tutor_control_plane_enabled() -> bool:
    """HTTP export/import is a local control-plane action — off unless opted in."""
    return os.environ.get("TUTOR_HTTP_CONTROL", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _require_tutor_control_plane() -> None:
    if not _tutor_control_plane_enabled():
        raise HTTPException(
            status_code=403,
            detail=(
                "tutor export/import via HTTP is disabled; "
                "set TUTOR_HTTP_CONTROL=1 for local control-plane access, "
                "or use `python -m backend.tutor_bundle`"
            ),
        )

# --- schemas -----------------------------------------------------------------


class HealthServiceStatus(BaseModel):
    ok: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    qdrant: HealthServiceStatus
    langfuse: HealthServiceStatus
    collection: str
    collection_points: int | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None
    topics: list[str] | None = None
    paper_type: str | None = None
    chunk_strategy_id: str | None = None
    mode: Literal["dense", "hybrid"] | None = None
    rerank: bool | None = None


class RetrieveHit(BaseModel):
    chunk_id: str | None = None
    doc_id: str | None = None
    score: float | None = None
    text: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class RetrieveResponse(BaseModel):
    query: str
    k: int
    mode: str
    hits: list[RetrieveHit]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None
    topics: list[str] | None = None
    paper_type: str | None = None
    chunk_strategy_id: str | None = None
    mode: Literal["dense", "hybrid"] | None = None
    rerank: bool | None = None


class ChatResponse(BaseModel):
    query: str
    answer: str
    hits: list[RetrieveHit]
    mode: str
    model: str


class TutorStartRequest(BaseModel):
    """Paper-pair start: inventory → pick 2 → mental model → diagnostic."""

    k: int = Field(default=8, ge=1, le=50)
    n_questions: int = Field(default=6, ge=2, le=10)
    seed: int | None = None


class TutorDiagnosticStartRequest(BaseModel):
    """Deprecated alias fields — subject/doc_id ignored; runs paper-pair start."""

    subject: str | None = None
    doc_id: str | None = None
    topics: list[str] | None = None
    k: int = Field(default=8, ge=1, le=50)
    n_questions: int = Field(default=6, ge=2, le=10)
    seed: int | None = None


class TutorAnswerRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    answer: str = Field(default="")


class TutorTestAnswerItem(BaseModel):
    question_id: str | None = None
    answer: str = ""


class TutorTestRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    answers: list[TutorTestAnswerItem] = Field(..., min_length=1)
    # Kept for API compat; ignored — wrong-answer coaching is deferred to chapter N+2.
    explain: bool = False


class TutorAdvanceRequest(BaseModel):
    session_id: str = Field(..., min_length=1)


class TutorAdvancePairRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    n_questions: int = Field(default=6, ge=2, le=10)
    seed: int | None = None


class TutorExportRequest(BaseModel):
    with_qdrant_snapshot: bool = False
    session_ids: list[str] | None = None


class TutorImportRequest(BaseModel):
    """Import from a path already on the server, or paste a base64 zip (small)."""

    path: str | None = None
    merge: bool = False


class UxEventRequest(BaseModel):
    event: str = Field(..., min_length=1)
    surface: str | None = None
    backend_path: str | None = None
    session_id: str | None = None
    value: float | int | None = None
    props: dict[str, Any] | None = None


class UxImproveRequest(BaseModel):
    dry_run: bool = False
    force: bool = False
    skip_pr: bool = False
    seed_if_empty: bool = False
    use_graph: bool = True


class UxPrGateCheckRequest(BaseModel):
    decision_record_path: str | None = None


# --- helpers -----------------------------------------------------------------


def _to_hit(raw: dict[str, Any]) -> RetrieveHit:
    payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else {}
    text = None
    if isinstance(payload, dict) and isinstance(payload.get("text"), str):
        text = payload["text"]
    elif isinstance(raw.get("text"), str):
        text = raw["text"]
    elif isinstance(raw.get("text_preview"), str):
        text = raw["text_preview"]
    return RetrieveHit(
        chunk_id=raw.get("chunk_id") or (payload.get("chunk_id") if payload else None),
        doc_id=raw.get("doc_id") or (payload.get("doc_id") if payload else None),
        score=raw.get("score"),
        text=text,
        payload=dict(payload) if payload else {},
    )


def _langfuse_ok(host: str, timeout: float = 2.0) -> HealthServiceStatus:
    url = f"{host.rstrip('/')}/api/public/health"
    try:
        with urlopen(url, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 300:
                return HealthServiceStatus(ok=True, detail=f"HTTP {code}")
            return HealthServiceStatus(ok=False, detail=f"HTTP {code}")
    except (URLError, OSError, TimeoutError) as exc:
        return HealthServiceStatus(ok=False, detail=str(exc) or exc.__class__.__name__)


def _qdrant_ok(collection: str) -> tuple[HealthServiceStatus, int | None]:
    try:
        client = get_qdrant_client()
        _ = client.get_collections()
        points = collection_point_count(collection=collection)
        return HealthServiceStatus(ok=True, detail="reachable"), points
    except Exception as exc:  # noqa: BLE001 — surface any client/network error
        return HealthServiceStatus(ok=False, detail=str(exc) or exc.__class__.__name__), None


def check_health() -> HealthResponse:
    settings = get_settings()
    collection = settings.qdrant_collection
    qdrant, points = _qdrant_ok(collection)
    langfuse = _langfuse_ok(settings.langfuse_host)

    if qdrant.ok and langfuse.ok:
        status: Literal["ok", "degraded", "down"] = "ok"
    elif qdrant.ok or langfuse.ok:
        status = "degraded"
    else:
        status = "down"

    return HealthResponse(
        status=status,
        qdrant=qdrant,
        langfuse=langfuse,
        collection=collection,
        collection_points=points,
    )


# --- app ---------------------------------------------------------------------

app = FastAPI(
    title="project-rag-atlas API",
    description="Retrieval + LangGraph RAG + adaptive tutor over research_chunks_v1",
    version="0.2.0",
)


@app.get("/health")
def health():
    return check_health()


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve_endpoint(body: RetrieveRequest) -> RetrieveResponse:
    settings = get_settings()
    mode = body.mode or settings.retrieve_mode
    with traced_span(
        "api.retrieve",
        trace_name="api-retrieve",
        metadata={"k": body.k, "doc_id": body.doc_id, "mode": mode},
        tags=["api", "retrieve"],
        input={"query": body.query, "k": body.k},
    ) as span:
        try:
            hits = retrieve(
                body.query,
                k=body.k,
                doc_id=body.doc_id,
                topics=body.topics,
                paper_type=body.paper_type,
                chunk_strategy_id=body.chunk_strategy_id,
                mode=mode,
                rerank=body.rerank,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"retrieve failed: {exc}") from exc
        span.update(output={"hit_count": len(hits)})
    return RetrieveResponse(
        query=body.query,
        k=body.k,
        mode=str(mode),
        hits=[_to_hit(h) for h in hits],
    )


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest) -> ChatResponse:
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    mode = body.mode or settings.retrieve_mode
    try:
        state = run_rag(
            body.query,
            k=body.k,
            doc_id=body.doc_id,
            topics=body.topics,
            paper_type=body.paper_type,
            chunk_strategy_id=body.chunk_strategy_id,
            mode=mode,
            rerank=body.rerank,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"graph invoke failed: {exc}") from exc

    hits = [_to_hit(h) for h in (state.get("hits") or [])]
    return ChatResponse(
        query=body.query,
        answer=str(state.get("answer") or ""),
        hits=hits,
        mode=str(state.get("retrieve_mode") or mode),
        model=str(state.get("model") or settings.openai_chat_model),
    )


# --- adaptive tutor ----------------------------------------------------------


def _tutor_http(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, RuntimeError) and "OPENAI_API_KEY" in str(exc):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc) or exc.__class__.__name__)


@app.post("/tutor/start")
def tutor_start(body: TutorStartRequest):
    """Inventory research_chunks_v1 → pick 2 papers → mental model → diagnostic."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return tutor_svc.start_tutor(
            k=body.k,
            n_questions=body.n_questions,
            seed=body.seed,
        )
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/diagnostic/start")
def tutor_diagnostic_start(body: TutorDiagnosticStartRequest):
    """Deprecated alias for ``POST /tutor/start`` (subject/doc_id ignored)."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return tutor_svc.start_diagnostic(
            subject=body.subject,
            doc_id=body.doc_id,
            topics=body.topics,
            k=body.k,
            n_questions=body.n_questions,
            seed=body.seed,
        )
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/diagnostic/answer")
def tutor_diagnostic_answer(body: TutorAnswerRequest):
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return tutor_svc.answer_diagnostic(
            session_id=body.session_id,
            answer=body.answer,
        )
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.get("/tutor/chapter")
def tutor_chapter(session_id: str = Query(..., min_length=1)):
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return tutor_svc.get_chapter(session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/test")
def tutor_test(body: TutorTestRequest):
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return tutor_svc.submit_test(
            session_id=body.session_id,
            answers=[a.model_dump() for a in body.answers],
            explain=False,
        )
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/advance")
def tutor_advance(body: TutorAdvanceRequest):
    try:
        return tutor_svc.advance_chapter(session_id=body.session_id)
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/advance-pair")
def tutor_advance_pair(body: TutorAdvancePairRequest):
    """After both papers clear the gate: pick 2 new papers + restart diagnostic."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return tutor_svc.advance_pair(
            session_id=body.session_id,
            n_questions=body.n_questions,
            seed=body.seed,
        )
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.get("/tutor/next-chapter")
def tutor_next_chapter(session_id: str = Query(..., min_length=1)):
    try:
        return tutor_svc.get_next_chapter(session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.get("/tutor/mind-map")
def tutor_mind_map(session_id: str = Query(..., min_length=1)):
    try:
        return tutor_svc.get_mind_map(session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.get("/tutor/papers")
def tutor_papers(session_id: str | None = Query(default=None)):
    try:
        return tutor_svc.get_papers(session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.get("/tutor/session")
def tutor_session(session_id: str = Query(..., min_length=1)):
    try:
        return tutor_svc.get_session(session_id=session_id)
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.get("/tutor/memory/stats")
def tutor_memory_stats():
    from backend import tutor_memory

    try:
        tutor_memory.ensure_schema()
        return tutor_memory.stats()
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/export")
def tutor_export(body: TutorExportRequest | None = None):
    """Write a portable zip under ``data/exports/`` (requires ``TUTOR_HTTP_CONTROL=1``)."""
    from datetime import datetime, timezone

    from backend import tutor_bundle
    from rag.config.paths import DATA_DIR

    _require_tutor_control_plane()
    body = body or TutorExportRequest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = DATA_DIR / "exports" / f"atlas-tutor-bundle-{stamp}.zip"
    try:
        manifest = tutor_bundle.export_bundle(
            out,
            with_qdrant_snapshot=body.with_qdrant_snapshot,
            session_ids=body.session_ids,
        )
        return {"ok": True, "path": str(out), **manifest}
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/tutor/import")
def tutor_import(body: TutorImportRequest):
    """Import a zip/dir under ``DATA_DIR`` (requires ``TUTOR_HTTP_CONTROL=1``)."""
    from backend import tutor_bundle
    from rag.config.paths import DATA_DIR

    _require_tutor_control_plane()
    if not body.path:
        raise HTTPException(
            status_code=400,
            detail="path is required (place the zip under data/, then pass its path)",
        )
    raw = Path(body.path)
    base = DATA_DIR.resolve()
    candidate = raw if raw.is_absolute() else (base / raw)
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"invalid path: {exc}") from exc
    if base != resolved and base not in resolved.parents:
        raise HTTPException(
            status_code=400,
            detail="import path must resolve under the app data directory",
        )
    try:
        return tutor_bundle.import_bundle(resolved, replace_memory=not body.merge)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


# --- UX self-improvement (parallel to tutor learning loop) -------------------


@app.post("/ux/events")
def ux_record_event(body: UxEventRequest):
    try:
        return ux_metrics_svc.record_event(
            event=body.event,
            surface=body.surface,
            backend_path=body.backend_path,
            session_id=body.session_id,
            value=body.value,
            props=body.props,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/ux/metrics")
def ux_metrics_snapshot(limit: int | None = Query(default=None, ge=1, le=100000)):
    events = ux_metrics_svc.load_events(limit=limit)
    agg = ux_metrics_svc.aggregate_metrics(events)
    return {"baseline": ux_metrics_svc.load_baseline(), "metrics": agg}


@app.post("/ux/improve")
def ux_improve_cycle(body: UxImproveRequest):
    settings = get_settings()
    if not body.dry_run and not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        return ux_improve_svc.run_improve_cycle(
            dry_run=body.dry_run,
            force=body.force,
            skip_pr=body.skip_pr,
            use_graph=body.use_graph and not body.dry_run,
            seed_if_empty=body.seed_if_empty,
        )
    except Exception as exc:  # noqa: BLE001
        raise _tutor_http(exc) from exc


@app.post("/ux/pr-gate/check")
def ux_pr_gate_check(body: UxPrGateCheckRequest):
    """Return whether merge automation may proceed (decision record required)."""
    payload = None
    if body.decision_record_path:
        from pathlib import Path

        path = Path(body.decision_record_path)
        # Only allow reads under the metrics decisions dir.
        allowed = ux_metrics_svc.decisions_dir().resolve()
        try:
            resolved = path.resolve()
            if allowed not in resolved.parents and resolved.parent != allowed:
                raise HTTPException(status_code=400, detail="decision path outside store")
            if not resolved.is_file():
                raise HTTPException(status_code=404, detail="decision record not found")
            import json

            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    allowed_merge = ux_pr_gate_svc.assert_merge_allowed(payload)
    latest = payload or ux_pr_gate_svc.load_latest_decision()
    return {
        "merge_allowed": allowed_merge,
        "silent_merge_forbidden": True,
        "gate_required": True,
        "latest": latest,
    }


# --- tutor UI (static) -------------------------------------------------------

if _FRONTEND_DIR.is_dir():
    # Served at /ui/ (index.html) with sibling CSS/JS.
    app.mount(
        "/ui",
        StaticFiles(directory=str(_FRONTEND_DIR), html=True),
        name="tutor-ui",
    )
