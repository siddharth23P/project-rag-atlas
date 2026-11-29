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
def test_websocket_hosts_allowlisted() -> None:
    assert url_host_allowed("https://www.rfc-editor.org/rfc/rfc6455.html")
    assert url_host_allowed("https://rfc-editor.org/rfc/rfc6455.html")
    assert url_host_allowed("https://developer.mozilla.org/en-US/docs/Web/API/WebSocket")
    assert url_host_allowed("https://nginx.org/en/docs/http/websocket.html")
    assert host_allowed("https://www.nginx.org/en/docs/http/websocket.html")
    assert url_host_allowed("https://cdn.rfc-editor.org/anything")
    assert url_host_allowed("https://foo.mozilla.org/docs/")
    assert not url_host_allowed("https://evil.example/websocket/")


def test_use_the_index_luke_hosts_allowlisted() -> None:
    assert url_host_allowed("https://use-the-index-luke.com/")
    assert url_host_allowed(
        "https://use-the-index-luke.com/sql/where-clause/the-equals-operator"
    )
    assert host_allowed("https://www.use-the-index-luke.com/sql/join/hash-join")
    assert url_host_allowed("https://cdn.use-the-index-luke.com/anything")
    assert not url_host_allowed("https://evil.example/use-the-index-luke/")
def test_ietf_rfc_hosts_allowlisted() -> None:
    assert url_host_allowed("https://www.rfc-editor.org/rfc/rfc9293.html")
    assert url_host_allowed("https://rfc-editor.org/rfc/rfc9110.html")
    assert host_allowed("https://www.rfc-editor.org/rfc/rfc8446.html")
    assert url_host_allowed("https://www.rfc-editor.org/rfc/rfc9113.html")
    assert not url_host_allowed("https://evil.example/rfc-editor/")


def test_owasp_hosts_allowlisted() -> None:
    assert url_host_allowed("https://owasp.org/www-project-top-ten/")
    assert url_host_allowed("https://www.owasp.org/Top10/2021/")
    assert url_host_allowed("https://top10.owasp.org/")
    assert url_host_allowed(
        "https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html"
    )
    assert host_allowed("https://docs.owasp.org/anything")
    assert not url_host_allowed("https://evil.example/owasp/")
    assert not url_host_allowed("https://evil.owasp.org.evil.example/")
def test_prometheus_otel_hosts_allowlisted() -> None:
    assert url_host_allowed("https://prometheus.io/docs/introduction/overview/")
    assert url_host_allowed("https://www.prometheus.io/docs/concepts/data_model/")
    assert host_allowed("https://opentelemetry.io/docs/")
    assert url_host_allowed("https://www.opentelemetry.io/docs/concepts/signals/traces/")
    assert url_host_allowed("https://docs.prometheus.io/anything")
    assert url_host_allowed("https://docs.opentelemetry.io/anything")
    assert not url_host_allowed("https://evil.example/prometheus/")
    assert not url_host_allowed("https://evil.prometheus.io.evil.example/")
def test_python_docs_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.python.org/3/library/asyncio.html")
    assert url_host_allowed("https://docs.python.org/3/library/threading.html")
    assert host_allowed("https://docs.python.org/3/library/multiprocessing.html")
    assert url_host_allowed("https://cdn.python.org/anything")
    assert not url_host_allowed("https://evil.example/python/")
def test_actions_pytest_hosts_allowlisted() -> None:
    assert url_host_allowed("https://docs.github.com/en/actions")
    assert url_host_allowed(
        "https://docs.github.com/en/actions/get-started/understand-github-actions"
    )
    assert host_allowed("https://docs.pytest.org/en/stable/")
    assert url_host_allowed("https://docs.pytest.org/en/stable/how-to/fixtures.html")
    assert url_host_allowed("https://cdn.pytest.org/anything")
    assert not url_host_allowed("https://evil.example/pytest/")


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
    assert doc_id_for_url_slug("websocket-docs") == "url:websocket-docs"
    assert doc_id_for_url_slug("use-the-index-luke") == "url:use-the-index-luke"
    assert doc_id_for_url_slug("ietf-tcp-http-tls") == "url:ietf-tcp-http-tls"
    assert doc_id_for_url_slug("owasp-top-ten") == "url:owasp-top-ten"
    assert doc_id_for_url_slug("prometheus-otel") == "url:prometheus-otel"
    assert doc_id_for_url_slug("python-concurrency") == "url:python-concurrency"
    assert doc_id_for_url_slug("actions-pytest") == "url:actions-pytest"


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
def test_raft_pdf_host_allowlisted() -> None:
    assert host_allowed("https://raft.github.io/raft.pdf")
    assert host_allowed("https://pages.github.io/x.pdf")
    assert not host_allowed("https://evil.example/raft.pdf")
def test_dynamo_pdf_host_allowlisted() -> None:
    assert host_allowed("https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf")
    assert host_allowed("https://cdn.allthingsdistributed.com/x.pdf")
    assert not host_allowed("https://evil.example/dynamo.pdf")
def test_spanner_pdf_host_allowlisted() -> None:
    assert host_allowed("https://static.googleusercontent.com/media/research.google.com/en//archive/spanner-osdi2012.pdf")
    assert host_allowed("https://research.google.com/archive/spanner-osdi2012.pdf")
    assert not host_allowed("https://evil.example/spanner.pdf")
def test_mapreduce_pdf_host_allowlisted() -> None:
    assert host_allowed("https://static.googleusercontent.com/media/research.google.com/en//archive/mapreduce-osdi04.pdf")
    assert host_allowed("https://research.google.com/archive/mapreduce-osdi04.pdf")
    assert not host_allowed("https://evil.example/mapreduce.pdf")
def test_cap_pdf_host_allowlisted() -> None:
    assert host_allowed("https://groups.csail.mit.edu/tds/papers/Gilbert/Brewer2.pdf")
    assert host_allowed("https://users.ece.cmu.edu/~adrian/731-sp04/readings/GL-cap.pdf")
    assert not host_allowed("https://evil.example/cap.pdf")
def test_pacelc_pdf_host_allowlisted() -> None:
    assert host_allowed("https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf")
    assert host_allowed("https://cs.umd.edu/~abadi/papers/abadi-pacelc.pdf")
    assert not host_allowed("https://evil.example/pacelc.pdf")





