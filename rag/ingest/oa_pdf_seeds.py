"""Bounded OA PDF seeds (allowlisted HTTPS; no crawl). Non-arXiv papers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from rag.models.document_meta import PaperType


@dataclass(frozen=True)
class OaPdfSeedSpec:
    slug: str
    title: str
    pdf_url: str
    source_url: str
    authors: tuple[str, ...]
    abstract: str
    topics: tuple[str, ...]
    paper_type: PaperType
    published_date: date | None = None


# OSDI 2022 — continuous / iteration-level batching for Transformer serving.
# Not on arXiv; USENIX OA PDF only.
ORCA_OSDI22 = OaPdfSeedSpec(
    slug="orca-osdi22",
    title="Orca: A Distributed Serving System for Transformer-Based Generative Models",
    pdf_url="https://www.usenix.org/system/files/osdi22-yu.pdf",
    source_url="https://www.usenix.org/conference/osdi22/presentation/yu",
    authors=(
        "Gyeong-In Yu",
        "Joo Seong Jeong",
        "Geon-Woo Kim",
        "Soojeong Kim",
        "Byung-Gon Chun",
    ),
    abstract=(
        "Large-scale Transformer-based models trained for generation tasks (e.g., GPT-3) "
        "have recently attracted huge interest, emphasizing the need for system support "
        "for serving models in this family. Since these models generate a next token in "
        "an autoregressive manner, one has to run the model multiple times to process an "
        "inference request where each iteration of the model generates a single output "
        "token for the request. Existing systems for inference serving do not perform "
        "well on this multi-iteration workload due to inflexible request-level scheduling. "
        "We propose iteration-level scheduling and selective batching, and implement a "
        "distributed serving system called ORCA that significantly outperforms NVIDIA "
        "FasterTransformer on GPT-3 175B (36.9× throughput at the same latency)."
    ),
    topics=("llm",),
    paper_type=PaperType.systems,
    published_date=date(2022, 7, 11),
)


# ACM SIGACT News 2001 — Lamport's accessible Paxos exposition (OA author PDF).
PAXOS_SIMPLE = OaPdfSeedSpec(
    slug="paxos-simple",
    title="Paxos Made Simple",
    pdf_url="https://lamport.azurewebsites.net/pubs/paxos-simple.pdf",
    source_url="https://lamport.azurewebsites.net/pubs/paxos-simple.pdf",
    authors=("Leslie Lamport",),
    abstract=(
        "The Paxos algorithm, when presented in plain English, is very simple. "
        "This note explains the consensus algorithm and the distributed state-machine "
        "replication approach built on it, including proposers, acceptors, learners, "
        "prepare/accept phases, and how safety and progress interact."
    ),
    topics=("distributed",),
    paper_type=PaperType.systems,
    published_date=date(2001, 11, 1),
)




# USENIX ATC 2014 extended version — Raft consensus (author PDF at raft.github.io).
RAFT_CONSENSUS = OaPdfSeedSpec(
    slug="raft-consensus",
    title="In Search of an Understandable Consensus Algorithm (Extended Version)",
    pdf_url="https://raft.github.io/raft.pdf",
    source_url="https://raft.github.io/raft.pdf",
    authors=("Diego Ongaro", "John Ousterhout"),
    abstract=(
        "Raft is a consensus algorithm for managing a replicated log. It is designed to be "
        "easy to understand, decomposing consensus into leader election, log replication, "
        "and safety, with strong leader leadership and membership changes."
    ),
    topics=("distributed",),
    paper_type=PaperType.systems,
    published_date=date(2014, 5, 20),
)

OA_PDF_SEEDS: dict[str, OaPdfSeedSpec] = {
    ORCA_OSDI22.slug: ORCA_OSDI22,
    PAXOS_SIMPLE.slug: PAXOS_SIMPLE,
    RAFT_CONSENSUS.slug: RAFT_CONSENSUS,
}


def doc_id_for_oa_pdf_slug(slug: str) -> str:
    s = slug.strip()
    if s.startswith("url:"):
        return s
    return f"url:{s}"
