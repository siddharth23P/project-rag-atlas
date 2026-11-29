"""URL allowlist + HTML→text helpers for Batch 3 source=url ingest."""

from __future__ import annotations

import pytest

from rag.config.allowlist import host_allowed, url_host_allowed
from rag.ingest.fetch_url import concatenate_seed_pages, doc_id_for_url_slug
from rag.ingest.parse import html_to_text


def test_pydantic_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.pydantic.dev/latest/")
    assert url_host_allowed("https://pydantic.dev/docs/validation/latest/")
    assert host_allowed("https://docs.pydantic.dev/latest/concepts/models/")
    assert not url_host_allowed("https://evil.example/docs/")
    # Host check is scheme-agnostic; fetch_seed_page enforces HTTPS separately.


def test_usenix_pdf_hosts_allowlisted() -> None:
    assert host_allowed("https://www.usenix.org/system/files/osdi22-yu.pdf")
    assert host_allowed("https://usenix.org/system/files/osdi22-yu.pdf")
    assert host_allowed("https://cdn.usenix.org/system/files/osdi22-yu.pdf")


def test_langgraph_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.langchain.com/oss/python/langgraph/overview.md")
    assert url_host_allowed("https://langchain-ai.github.io/langgraph/")
    assert host_allowed("https://docs.langchain.com/oss/python/langgraph/overview.md")


def test_langchain_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.langchain.com/oss/python/langchain/overview.md")
    assert url_host_allowed("https://python.langchain.com/docs/")
    assert host_allowed("https://docs.langchain.com/oss/python/langchain/agents.md")
    assert url_host_allowed("https://foo.langchain.com/docs/")


def test_ragas_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.ragas.io/")
    assert url_host_allowed("https://docs.ragas.io/en/stable/")
    assert url_host_allowed(
        "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/"
    )
    assert host_allowed("https://docs.ragas.io/en/stable/getstarted/rag_eval/")


def test_openai_hosts_allowlisted() -> None:
    assert url_host_allowed("https://platform.openai.com/docs/")
    assert url_host_allowed("https://developers.openai.com/api/docs/quickstart")
    assert host_allowed("https://developers.openai.com/api/docs/guides/embeddings")
    assert url_host_allowed("https://foo.openai.com/docs/")
    assert not url_host_allowed("https://evil.example/openai/")

def test_qdrant_hosts_allowlisted() -> None:
    assert url_host_allowed("https://qdrant.tech/documentation/")
    assert url_host_allowed(
        "https://qdrant.tech/documentation/overview/what-is-qdrant.md"
    )
    assert host_allowed("https://qdrant.tech/documentation/quickstart.md")
    assert url_host_allowed("https://docs.qdrant.tech/anything")


def test_fastapi_hosts_allowlisted() -> None:
    assert url_host_allowed("https://fastapi.tiangolo.com/")
    assert url_host_allowed("https://fastapi.tiangolo.com/tutorial/first-steps/")
    assert host_allowed("https://fastapi.tiangolo.com/features/")
    assert url_host_allowed("https://docs.tiangolo.com/fastapi/")
    assert not url_host_allowed("https://evil.example/fastapi/")


def test_hf_transformers_hosts_allowlisted() -> None:
    assert url_host_allowed("https://huggingface.co/docs/transformers/")
    assert url_host_allowed(
        "https://huggingface.co/docs/transformers/index.md"
    )
    assert host_allowed("https://huggingface.co/docs/transformers/quicktour.md")
    assert url_host_allowed("https://cdn.huggingface.co/docs/transformers/")


def test_vllm_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.vllm.ai/")
    assert url_host_allowed("https://docs.vllm.ai/en/stable/")
    assert url_host_allowed(
        "https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/"
    )
    assert host_allowed("https://docs.vllm.ai/en/stable/getting_started/quickstart/")
    assert url_host_allowed("https://cdn.vllm.ai/anything")


def test_httpx_tenacity_hosts_allowlisted() -> None:
    assert url_host_allowed("https://pypi.org/project/httpx/")
    assert url_host_allowed("https://pypi.org/pypi/httpx/json")
    assert url_host_allowed("https://pypi.org/pypi/tenacity/json")
    assert url_host_allowed(
        "https://raw.githubusercontent.com/encode/httpx/master/README.md"
    )
    assert url_host_allowed(
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/index.rst"
    )
    assert host_allowed("https://github.com/encode/httpx")
    assert url_host_allowed("https://github.com/jd/tenacity")
    assert not url_host_allowed("https://evil.example/httpx/")


def test_langsmith_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.smith.langchain.com/")
    assert url_host_allowed("https://docs.langchain.com/langsmith/observability.md")
    assert host_allowed("https://docs.langchain.com/langsmith/evaluation.md")
    assert url_host_allowed("https://foo.langchain.com/langsmith/")


def test_docker_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.docker.com/engine/")
    assert url_host_allowed("https://docs.docker.com/compose/")
    assert host_allowed("https://docs.docker.com/reference/compose-file/")
    assert url_host_allowed("https://cdn.docs.docker.com/anything")
    assert not url_host_allowed("https://evil.example/docker/")


def test_redis_hosts_allowlisted() -> None:
    assert url_host_allowed("https://redis.io/docs/")
    assert url_host_allowed(
        "https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/"
    )
    assert host_allowed("https://www.redis.io/docs/latest/get-started/")
    assert url_host_allowed("https://docs.redis.io/anything")
    assert not url_host_allowed("https://evil.example/redis/")


def test_kubernetes_hosts_allowlisted() -> None:
    assert url_host_allowed("https://kubernetes.io/docs/concepts/")
    assert url_host_allowed("https://www.kubernetes.io/docs/concepts/overview/")
    assert host_allowed("https://kubernetes.io/docs/concepts/workloads/pods/")
    assert url_host_allowed("https://docs.kubernetes.io/")
    assert not url_host_allowed("https://evil.kubernetes.io.evil.example/")


def test_postgresql_hosts_allowlisted() -> None:
    assert url_host_allowed("https://www.postgresql.org/docs/current/")
    assert url_host_allowed(
        "https://www.postgresql.org/docs/current/transaction-iso.html"
    )
    assert host_allowed("https://postgresql.org/docs/current/")
    assert url_host_allowed("https://docs.postgresql.org/anything")
    assert not url_host_allowed("https://evil.example/postgresql/")



<<<<<<< HEAD
def test_grpc_hosts_allowlisted() -> None:
    assert url_host_allowed("https://grpc.io/docs/")
    assert url_host_allowed("https://grpc.io/docs/what-is-grpc/core-concepts/")
    assert host_allowed("https://www.grpc.io/docs/guides/deadlines/")
    assert url_host_allowed("https://cdn.grpc.io/docs/")
    assert not url_host_allowed("https://evil.example/grpc/")
=======
def test_sre_google_hosts_allowlisted() -> None:
    assert url_host_allowed("https://sre.google/sre-book/introduction/")
    assert url_host_allowed("https://www.sre.google/sre-book/service-level-objectives/")
    assert host_allowed("https://sre.google/sre-book/eliminating-toil/")
    assert url_host_allowed("https://cdn.sre.google/anything")
    assert not url_host_allowed("https://evil.example/sre/")
>>>>>>> 79acfc9 (feat(wave-e): ingest Google SRE Book url:sre-book (Batch 6B))


def test_doc_id_for_url_slug() -> None:
    assert doc_id_for_url_slug("pydantic-docs") == "url:pydantic-docs"
    assert doc_id_for_url_slug("url:pydantic-docs") == "url:pydantic-docs"
    assert doc_id_for_url_slug("ragas-docs") == "url:ragas-docs"
    assert doc_id_for_url_slug("openai-api-docs") == "url:openai-api-docs"
    assert doc_id_for_url_slug("qdrant-docs") == "url:qdrant-docs"
    assert doc_id_for_url_slug("fastapi-docs") == "url:fastapi-docs"
    assert doc_id_for_url_slug("hf-transformers") == "url:hf-transformers"
    assert doc_id_for_url_slug("vllm-docs") == "url:vllm-docs"
    assert doc_id_for_url_slug("httpx-tenacity") == "url:httpx-tenacity"
    assert doc_id_for_url_slug("langsmith-docs") == "url:langsmith-docs"
    assert doc_id_for_url_slug("pydantic-ai-docs") == "url:pydantic-ai-docs"
    assert doc_id_for_url_slug("docker-docs") == "url:docker-docs"
    assert doc_id_for_url_slug("redis-docs") == "url:redis-docs"
    assert doc_id_for_url_slug("kubernetes-docs") == "url:kubernetes-docs"
    assert doc_id_for_url_slug("postgresql-docs") == "url:postgresql-docs"
<<<<<<< HEAD
    assert doc_id_for_url_slug("grpc-docs") == "url:grpc-docs"
=======
    assert doc_id_for_url_slug("sre-book") == "url:sre-book"



def test_html_to_text_sre_book_content_id() -> None:
    html = """
    <html><body><main>
      <div class="header"><h2 class="chapter-title">Chapter 1 - Introduction</h2></div>
      <ol id="drop-down" class="dropdown-content">
        <li><a href="/sre-book/table-of-contents/">Table of Contents</a></li>
        <li><a href="/sre-book/foreword/">Foreword</a></li>
      </ol>
      <div class="content" id="content">
        <section data-type="chapter" id="chapter_intro">
          <h2>Introduction</h2>
          <p>Hope is not a strategy.</p>
          <section data-type="sect1"><h3>The Sysadmin Approach</h3>
            <p>Historically, companies have employed systems administrators.</p>
          </section>
        </section>
      </div>
    </main></body></html>
    """
    text = html_to_text(html)
    assert "Hope is not a strategy." in text
    assert "systems administrators" in text
    assert "Table of Contents" not in text
    assert "Foreword" not in text
>>>>>>> 79acfc9 (feat(wave-e): ingest Google SRE Book url:sre-book (Batch 6B))


def test_html_to_text_starlight_snippet() -> None:
    html = """
    <html><body><main><div class="content-panel">
    <div class="sl-markdown-content">
      <h1>Models</h1>
      <p>Models inherit from <code>BaseModel</code>.</p>
      <h2>Basic usage</h2>
      <p>Define fields as annotated attributes.</p>
    </div>
    <footer>nav</footer>
    </div></main></body></html>
    """
    text = html_to_text(html)
    assert "# Models" in text
    assert "BaseModel" in text
    assert "## Basic usage" in text
    assert "footer" not in text.lower() or "nav" not in text


def test_html_to_text_mkdocs_material_snippet() -> None:
    html = """
    <html><body><main>
    <nav class="md-nav">Sidebar Faithfulness nav junk</nav>
    <article class="md-content__inner md-typeset">
      <h1>Faithfulness</h1>
      <p>The Faithfulness metric measures how factually consistent a response
      is with the retrieved context.</p>
      <h2>Example</h2>
      <p>A response is considered faithful if all its claims can be supported.</p>
    </article>
    </main></body></html>
    """
    text = html_to_text(html)
    assert "# Faithfulness" in text
    assert "factually consistent" in text
    assert "## Example" in text
    assert "Sidebar" not in text


def test_concatenate_seed_pages_numbers_headings() -> None:
    from rag.ingest.fetch_url import SeedPage

    pages = [
        SeedPage(
            url="https://docs.pydantic.dev/latest/",
            title="Get Started",
            final_url="https://pydantic.dev/docs/validation/latest/get-started/",
            html="<html/>",
            text="Welcome to Pydantic.",
            sha256="a" * 64,
        ),
        SeedPage(
            url="https://docs.pydantic.dev/latest/concepts/models/",
            title="Models",
            final_url="https://pydantic.dev/docs/validation/latest/concepts/models/",
            html="<html/>",
            text="Models inherit from BaseModel.",
            sha256="b" * 64,
        ),
    ]
    blob = concatenate_seed_pages(pages)
    assert "# 1 Get Started" in blob
    assert "# 2 Models" in blob
    assert "Welcome to Pydantic." in blob


def test_http_rejected_by_fetch_seed_page() -> None:
    from rag.ingest.fetch_url import fetch_seed_page

    with pytest.raises(PermissionError, match="HTTPS"):
        fetch_seed_page("http://docs.pydantic.dev/latest/")


def test_paxos_pdf_host_allowlisted() -> None:
    assert host_allowed("https://lamport.azurewebsites.net/pubs/paxos-simple.pdf")
    assert host_allowed("https://foo.azurewebsites.net/x.pdf")
    assert not host_allowed("https://evil.example/paxos.pdf")
