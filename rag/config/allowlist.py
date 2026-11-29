"""HTTPS host allowlist for PDF / URL downloads (no open crawl)."""

from __future__ import annotations

from urllib.parse import urlparse

# Primary: arXiv PDF hosts. Optional OA hosts may be added later.
ALLOWED_PDF_HOSTS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "export.arxiv.org",
        "www.arxiv.org",
        # CDN / mirrors commonly used by arXiv redirects
        "cfcdn.arxiv.org",
        "ar5iv.labs.arxiv.org",
        # Wave E Batch 7B — USENIX OA PDFs (e.g. OSDI Orca)
        "www.usenix.org",
        "usenix.org",
        "cs.umd.edu",
        "www.cs.umd.edu",
        "groups.csail.mit.edu",
        "users.ece.cmu.edu",
        "www.research.google.com",
        "research.google.com",
        "static.googleusercontent.com",
        # Wave E Batch 7D — Paxos Made Simple (Lamport)
        "lamport.azurewebsites.net",
        # Wave E Batch 7D — Raft (Ongaro/Ousterhout)
        "raft.github.io",
        # Wave E Batch 7D — Dynamo (Amazon SOSP OA)
        "www.allthingsdistributed.com",
        "allthingsdistributed.com",
    }
)

# Wave E Batch 3 — official library docs (seed URLs only; no open crawl).
# Include redirect targets (e.g. docs.pydantic.dev → pydantic.dev).
ALLOWED_URL_HOSTS: frozenset[str] = frozenset(
    {
        "docs.pydantic.dev",
        "pydantic.dev",
        "www.pydantic.dev",
        "python.langchain.com",
        "langchain-ai.github.io",
        "docs.langchain.com",
        "docs.smith.langchain.com",
        "ai.pydantic.dev",
        "platform.openai.com",
        # platform.openai.com/docs → developers.openai.com/api/docs
        "developers.openai.com",
        "qdrant.tech",
        "docs.ragas.io",
        "huggingface.co",
        "www.huggingface.co",
        "docs.vllm.ai",
        "fastapi.tiangolo.com",
        # Batch 3D — PyPI + GitHub README sources (httpx / tenacity)
        "pypi.org",
        "www.pypi.org",
        "raw.githubusercontent.com",
        "github.com",
        "www.github.com",
        # Wave E Batch 6A — Docker Engine + Compose
        "docs.docker.com",
        "www.docs.docker.com",
        # Wave E Batch 6A — Redis docs
        "redis.io",
        "www.redis.io",
        # Wave E Batch 6A — Kubernetes Concepts
        "kubernetes.io",
        "www.kubernetes.io",
        # Wave E Batch 6A — PostgreSQL docs
        "www.postgresql.org",
        "postgresql.org",
        # Wave E Batch 6B — gRPC official docs
        "grpc.io",
        "www.grpc.io",
        # Wave E Batch 6B — Google SRE Book
        "sre.google",
        "www.sre.google",
        # Wave E Batch 6B — Apache Kafka docs
        "kafka.apache.org",
        "www.kafka.apache.org",
        # Wave E Batch 6B — WebSocket RFC + MDN + nginx
        "rfc-editor.org",
        "www.rfc-editor.org",
        "developer.mozilla.org",
        "www.developer.mozilla.org",
        "nginx.org",
        "www.nginx.org",
        # Wave E Batch 6C — Use The Index, Luke (SQL indexing)
        "use-the-index-luke.com",
        "www.use-the-index-luke.com",
        # Wave E Batch 6C — Linux man-pages + kernel docs
        "man7.org",
        "www.man7.org",
        "docs.kernel.org",
        # Wave E Batch 6C — IETF RFC Editor
        "www.rfc-editor.org",
        "rfc-editor.org",
        # Wave E Batch 6D — OWASP Top Ten + Cheat Sheets
        "owasp.org",
        "www.owasp.org",
        "top10.owasp.org",
        "cheatsheetseries.owasp.org",
        # Wave E Batch 6D — Python stdlib concurrency docs
        "docs.python.org",
        # Wave E Batch 6D — Prometheus + OpenTelemetry
        "prometheus.io",
        "www.prometheus.io",
        "opentelemetry.io",
        "www.opentelemetry.io",
        # Wave E Batch 6D — GitHub Actions + pytest docs
        "docs.github.com",
        "docs.pytest.org",
    }
)


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def host_allowed(url: str) -> bool:
    """True when the URL host is on the PDF and/or URL docs allowlist."""
    host = _host(url)
    if not host:
        return False
    if host in ALLOWED_PDF_HOSTS or host in ALLOWED_URL_HOSTS:
        return True
    # Allow arxiv.org subdomains (e.g. regional CDN)
    if host.endswith(".arxiv.org"):
        return True
    if host.endswith(".usenix.org"):
        return True
    if host.endswith(".azurewebsites.net"):
        return True
    if host.endswith(".umd.edu"):
        return True
    if host.endswith(".cmu.edu"):
        return True
    if host.endswith(".mit.edu"):
        return True
    if host.endswith(".google.com"):
        return True
    if host.endswith(".googleusercontent.com"):
        return True
    if host.endswith(".github.io"):
        return True
    if host.endswith(".github.io"):
        return True
    if host.endswith(".allthingsdistributed.com"):
        return True
    # Allow pydantic.dev docs CDN / subdomains
    if host.endswith(".pydantic.dev"):
        return True
    # Allow langchain.com docs subdomains (Mintlify / product docs)
    if host.endswith(".langchain.com"):
        return True
    if host.endswith(".openai.com"):
        return True
    # Allow qdrant.tech docs CDN / subdomains (seed host remains qdrant.tech)
    if host.endswith(".qdrant.tech"):
        return True
    if host.endswith(".tiangolo.com"):
        return True
    if host.endswith(".huggingface.co"):
        return True
    if host.endswith(".vllm.ai"):
        return True
    if host.endswith(".pypi.org"):
        return True
    if host.endswith(".githubusercontent.com"):
        return True
    if host.endswith(".github.com"):
        return True
    if host.endswith(".docker.com"):
        return True
    if host.endswith(".redis.io"):
        return True
    if host.endswith(".kubernetes.io"):
        return True
    if host.endswith(".postgresql.org"):
        return True
    if host.endswith(".grpc.io"):
        return True
    if host.endswith(".sre.google") or host == "sre.google":
        return True
    if host == "kafka.apache.org" or host.endswith(".kafka.apache.org"):
        return True
    if host.endswith(".rfc-editor.org"):
        return True
    if host.endswith(".mozilla.org"):
        return True
    if host.endswith(".nginx.org"):
        return True
    if host.endswith(".use-the-index-luke.com") or host == "use-the-index-luke.com":
        return True
    if host.endswith(".man7.org"):
        return True
    if host.endswith(".kernel.org"):
        return True
    if host.endswith(".rfc-editor.org"):
        return True
    if host.endswith(".owasp.org"):
        return True
    return False


def url_host_allowed(url: str) -> bool:
    """Stricter check for HTML/Markdown doc fetches (Batch 3 URL seeds)."""
    host = _host(url)
    if not host:
        return False
    if host in ALLOWED_URL_HOSTS:
        return True
    if host.endswith(".pydantic.dev"):
        return True
    if host.endswith(".langchain.com"):
        return True
    if host.endswith(".openai.com"):
        return True
    if host.endswith(".qdrant.tech"):
        return True
    if host.endswith(".tiangolo.com"):
        return True
    if host.endswith(".huggingface.co"):
        return True
    if host.endswith(".vllm.ai"):
        return True
    if host.endswith(".pypi.org"):
        return True
    if host.endswith(".githubusercontent.com"):
        return True
    if host.endswith(".github.com"):
        return True
    if host.endswith(".docker.com"):
        return True
    if host.endswith(".redis.io"):
        return True
    if host.endswith(".kubernetes.io"):
        return True
    if host.endswith(".postgresql.org"):
        return True
    if host.endswith(".grpc.io"):
        return True
    if host.endswith(".sre.google") or host == "sre.google":
        return True
    if host == "kafka.apache.org" or host.endswith(".kafka.apache.org"):
        return True
    if host.endswith(".rfc-editor.org"):
        return True
    if host.endswith(".mozilla.org"):
        return True
    if host.endswith(".nginx.org"):
        return True
    if host.endswith(".use-the-index-luke.com") or host == "use-the-index-luke.com":
        return True
    if host.endswith(".rfc-editor.org"):
        return True
    if host.endswith(".man7.org"):
        return True
    if host.endswith(".kernel.org"):
        return True
    if host.endswith(".owasp.org"):
        return True
    if host.endswith(".prometheus.io"):
        return True
    if host.endswith(".opentelemetry.io"):
        return True
    if host.endswith(".python.org"):
        return True
    if host.endswith(".pytest.org"):
        return True
    return False
