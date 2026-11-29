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

DYNAMO_SOSP07 = OaPdfSeedSpec(
    slug="dynamo-sosp07",
    title="Dynamo: Amazon's Highly Available Key-value Store",
    pdf_url="https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf",
    source_url="https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf",
    authors=(
        "Giuseppe DeCandia", "Deniz Hastorun", "Madan Jampani", "Gunavardhan Kakulapati",
        "Avinash Lakshman", "Alex Pilchin", "Swaminathan Sivasubramanian",
        "Peter Vosshall", "Werner Vogels",
    ),
    abstract=(
        "Dynamo is a highly available key-value storage system that sacrifices consistency "
        "under certain failure scenarios for availability, using consistent hashing, "
        "vector clocks, hinted handoff, and anti-entropy Merkle trees."
    ),
    topics=("distributed", "databases", "memory"),
    paper_type=PaperType.systems,
    published_date=date(2007, 10, 14),
)

SPANNER_OSDI12 = OaPdfSeedSpec(
    slug="spanner-osdi12",
    title="Spanner: Google's Globally-Distributed Database",
    pdf_url="https://static.googleusercontent.com/media/research.google.com/en//archive/spanner-osdi2012.pdf",
    source_url="https://research.google.com/archive/spanner-osdi2012.pdf",
    authors=(
        "James C. Corbett", "Jeffrey Dean", "Michael Epstein", "Andrew Fikes",
        "Christopher Frost", "JJ Furman", "Sanjay Ghemawat", "Andrey Gubarev",
        "Christopher Heiser", "Peter Hochschild", "Wilson Hsieh", "Sebastian Kanthak",
        "Eugene Kogan", "Hongyi Li", "Alexander Lloyd", "Sergey Melnik",
        "David Mwaura", "David Nagle", "Sean Quinlan", "Rajiv Rao", "Lindsay Rolig",
        "Yasushi Saito", "Michal Szymaniak", "Christopher Taylor", "Ruth Wang", "Dale Woodford",
    ),
    abstract=(
        "Spanner is Google's scalable, multi-version, globally-distributed, and "
        "synchronously-replicated database. It provides external consistency via TrueTime."
    ),
    topics=("distributed", "databases"),
    paper_type=PaperType.systems,
    published_date=date(2012, 10, 1),
)

MAPREDUCE_OSDI04 = OaPdfSeedSpec(
    slug="mapreduce-osdi04",
    title="MapReduce: Simplified Data Processing on Large Clusters",
    pdf_url="https://static.googleusercontent.com/media/research.google.com/en//archive/mapreduce-osdi04.pdf",
    source_url="https://research.google.com/archive/mapreduce-osdi04.pdf",
    authors=(
        "Jeffrey Dean",
        "Sanjay Ghemawat",
    ),
    abstract=(
        "MapReduce is a programming model and an associated implementation for processing "
        "and generating large data sets. Users specify a map function that processes a "
        "key/value pair to generate a set of intermediate key/value pairs, and a reduce "
        "function that merges all intermediate values associated with the same intermediate key."
    ),
    topics=("distributed",),
    paper_type=PaperType.systems,
    published_date=date(2004, 12, 1),
)

CAP_GILBERT_LYNCH = OaPdfSeedSpec(
    slug="cap-gilbert-lynch",
    title="Perspectives on the CAP Theorem",
    pdf_url="https://groups.csail.mit.edu/tds/papers/Gilbert/Brewer2.pdf",
    source_url="https://groups.csail.mit.edu/tds/papers/Gilbert/Brewer2.pdf",
    authors=("Seth Gilbert", "Nancy A. Lynch"),
    abstract=(
        "Almost twelve years ago, in 2000, Eric Brewer introduced the idea that there is a "
        "fundamental trade-off between consistency, availability, and partition tolerance. "
        "This trade-off, which has become known as the CAP Theorem, has been widely discussed "
        "ever since. In this paper, we review the CAP Theorem and situate it within the broader "
        "context of distributed computing theory."
    ),
    topics=("distributed",),
    paper_type=PaperType.systems,
    published_date=date(2012, 2, 1),
)

PACELC_ABADI = OaPdfSeedSpec(
    slug="pacelc-abadi",
    title="Consistency Tradeoffs in Modern Distributed Database System Design: CAP is Only Part of the Story",
    pdf_url="https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf",
    source_url="https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf",
    authors=("Daniel J. Abadi",),
    abstract=(
        "The CAP theorem's impact on modern distributed database system design is more limited "
        "than is often perceived. CAP should be extended to PACELC: if there is a partition (P), "
        "how does the system trade off availability and consistency (A and C); else (EL), when the "
        "system is running normally in the absence of partitions, how does the system trade off "
        "latency (L) and consistency (C)?"
    ),
    topics=("distributed", "databases"),
    paper_type=PaperType.systems,
    published_date=date(2012, 2, 1),
)

OA_PDF_SEEDS: dict[str, OaPdfSeedSpec] = {
    ORCA_OSDI22.slug: ORCA_OSDI22,
    PAXOS_SIMPLE.slug: PAXOS_SIMPLE,
    RAFT_CONSENSUS.slug: RAFT_CONSENSUS,
    DYNAMO_SOSP07.slug: DYNAMO_SOSP07,
    SPANNER_OSDI12.slug: SPANNER_OSDI12,
    MAPREDUCE_OSDI04.slug: MAPREDUCE_OSDI04,
    CAP_GILBERT_LYNCH.slug: CAP_GILBERT_LYNCH,
    PACELC_ABADI.slug: PACELC_ABADI,
}


def doc_id_for_oa_pdf_slug(slug: str) -> str:
    s = slug.strip()
    if s.startswith("url:"):
        return s
    return f"url:{s}"
