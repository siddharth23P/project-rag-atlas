"""EvalCase schema — Phase 1 gold evaluation questions (Step 3)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class QuestionType(str, Enum):
    factual = "factual"
    definition = "definition"
    method = "method"
    multi_hop_within_doc = "multi_hop_within_doc"


class Difficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class RelevantAnchor(BaseModel):
    """Stable gold location before/while chunk ids change across ablations.

    Prefer page + section (+ short quote). When a chunk strategy is frozen or
    provisional (e.g. recursive_v1), also list matching ``chunk_ids``.
    """

    page: int | None = Field(default=None, ge=1, description="1-indexed PDF page.")
    section: str | None = Field(
        default=None,
        description="Paper section heading, e.g. '3.2.1 Scaled Dot-Product Attention'.",
    )
    quote: str | None = Field(
        default=None,
        description="Short verbatim span used to re-map chunk ids after re-chunking.",
    )
    chunk_ids: list[str] = Field(
        default_factory=list,
        description="Optional chunk_id list for a named chunk_strategy_id.",
    )

    @model_validator(mode="after")
    def _has_location(self) -> RelevantAnchor:
        if self.page is None and not self.section and not self.quote and not self.chunk_ids:
            raise ValueError("RelevantAnchor needs page, section, quote, and/or chunk_ids")
        return self


class EvalCase(BaseModel):
    """One gold question for a single document."""

    question_id: str
    doc_id: str
    question: str
    answer_reference: str = Field(description="Short gold answer / claims for faithfulness.")
    relevant_anchors: list[RelevantAnchor] = Field(min_length=1)
    question_type: QuestionType
    difficulty: Difficulty = Difficulty.medium
    # Convenience mirror of chunk ids across anchors (for @k harness in Step 4).
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    human_approved: bool = False
    approved_by: str | None = None
    approved_at: datetime | None = None
    notes: str | None = None

    @field_validator("approved_at")
    @classmethod
    def _utc(cls, v: datetime | None) -> datetime | None:
        if v is None:
            return None
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _approval_consistency(self) -> EvalCase:
        if self.human_approved and (not self.approved_by or self.approved_at is None):
            raise ValueError("human_approved=True requires approved_by and approved_at")
        if not self.human_approved and (self.approved_by or self.approved_at is not None):
            raise ValueError("approved_by/approved_at only valid when human_approved=True")
        # Fill relevant_chunk_ids from anchors when omitted.
        if not self.relevant_chunk_ids:
            seen: list[str] = []
            for anchor in self.relevant_anchors:
                for cid in anchor.chunk_ids:
                    if cid not in seen:
                        seen.append(cid)
            object.__setattr__(self, "relevant_chunk_ids", seen)
        # Reject empty / self-inconsistent gold (anti-cheat: no silent empty @k).
        anchor_ids: list[str] = []
        for anchor in self.relevant_anchors:
            for cid in anchor.chunk_ids:
                if cid not in anchor_ids:
                    anchor_ids.append(cid)
        if not self.relevant_chunk_ids:
            raise ValueError(
                f"{self.question_id}: empty relevant_chunk_ids "
                "(anchors must list real chunk_ids)"
            )
        if set(self.relevant_chunk_ids) != set(anchor_ids):
            raise ValueError(
                f"{self.question_id}: relevant_chunk_ids must equal union of "
                f"anchor chunk_ids ({self.relevant_chunk_ids} vs {anchor_ids})"
            )
        if self.question_type == QuestionType.multi_hop_within_doc:
            if len(set(self.relevant_chunk_ids)) < 2:
                raise ValueError(
                    f"{self.question_id}: multi_hop_within_doc needs ≥2 distinct "
                    "gold chunk_ids"
                )
        if self.human_approved:
            for i, anchor in enumerate(self.relevant_anchors):
                if anchor.page is None or not (anchor.quote and anchor.quote.strip()):
                    raise ValueError(
                        f"{self.question_id}: approved anchors require page + quote "
                        f"(anchor[{i}])"
                    )
                if not anchor.chunk_ids:
                    raise ValueError(
                        f"{self.question_id}: approved anchors require chunk_ids "
                        f"(anchor[{i}])"
                    )
        return self


class EvalSet(BaseModel):
    """Per-document gold file under data/eval/."""

    schema_version: Literal["eval_v1"] = "eval_v1"
    doc_id: str
    title: str
    chunk_strategy_id: str = Field(
        description="Chunk strategy whose chunk_ids were mapped (provisional until Step 5 freeze).",
    )
    human_approved: bool = False
    notes: str | None = None
    questions: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _doc_consistency(self) -> EvalSet:
        for q in self.questions:
            if q.doc_id != self.doc_id:
                raise ValueError(f"question {q.question_id} doc_id mismatch")
        if self.human_approved and not all(q.human_approved for q in self.questions):
            raise ValueError("EvalSet.human_approved requires every question approved")
        return self

    def to_json_dict(self) -> dict:
        return self.model_dump(mode="json")
