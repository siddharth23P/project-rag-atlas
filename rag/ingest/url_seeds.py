"""Bounded seed URL lists for Wave E Batch 3 library docs (no open crawl)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.models.document_meta import PaperType


@dataclass(frozen=True)
class UrlSeedSpec:
    slug: str
    title: str
    source_url: str
    seed_urls: tuple[str, ...]
    topics: tuple[str, ...]
    paper_type: PaperType
    abstract: str
    authors: tuple[str, ...] = ()


# Primary entry: https://docs.pydantic.dev/ (redirects to pydantic.dev/docs/).
# Keep this list short and explicit — never expand via link crawl.
PYDANTIC_DOCS = UrlSeedSpec(
    slug="pydantic-docs",
    title="Pydantic Validation Documentation (v2)",
    source_url="https://docs.pydantic.dev/",
    seed_urls=(
        "https://docs.pydantic.dev/latest/",
        "https://docs.pydantic.dev/latest/why/",
        "https://docs.pydantic.dev/latest/concepts/models/",
        "https://docs.pydantic.dev/latest/concepts/validators/",
        "https://docs.pydantic.dev/latest/concepts/fields/",
        "https://docs.pydantic.dev/latest/concepts/serialization/",
        "https://docs.pydantic.dev/latest/concepts/config/",
        "https://docs.pydantic.dev/latest/migration/",
    ),
    topics=("validation", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Pydantic v2 validation documentation: models, validators, "
        "fields, serialization, configuration, and the v1→v2 migration guide."
    ),
    authors=("Samuel Colvin", "Pydantic team"),
)


# Primary catalog: https://langchain-ai.github.io/langgraph/ (meta-refresh stub).
# Content seeds are markdown endpoints on docs.langchain.com (bounded; no crawl).
LANGGRAPH_DOCS = UrlSeedSpec(
    slug="langgraph",
    title="LangGraph Documentation (official)",
    source_url="https://langchain-ai.github.io/langgraph/",
    seed_urls=(
        "https://docs.langchain.com/oss/python/langgraph/overview.md",
        "https://docs.langchain.com/oss/python/langgraph/quickstart.md",
        "https://docs.langchain.com/oss/python/langgraph/thinking-in-graph-api.md",
        "https://docs.langchain.com/oss/python/langgraph/graph-api.md",
        "https://docs.langchain.com/oss/python/langgraph/persistence.md",
        "https://docs.langchain.com/oss/python/langgraph/workflows-agents.md",
        "https://docs.langchain.com/oss/python/langgraph/interrupts.md",
    ),
    topics=("agents", "tool-use", "memory"),
    paper_type=PaperType.systems,
    abstract=(
        "LangGraph is a low-level orchestration framework and runtime for "
        "long-running, stateful agents. Official docs cover the Graph API, "
        "persistence, workflows vs agents, and human-in-the-loop interrupts."
    ),
    authors=("LangChain",),
)


# Primary entry: https://python.langchain.com/docs/ (redirects to docs.langchain.com).
# Coherent core + RAG cluster only — never expand via link crawl.
LANGCHAIN_PYTHON_DOCS = UrlSeedSpec(
    slug="langchain-python-docs",
    title="LangChain Python documentation (core + RAG seed)",
    source_url="https://python.langchain.com/docs/",
    seed_urls=(
        "https://docs.langchain.com/oss/python/langchain/overview.md",
        "https://docs.langchain.com/oss/python/langchain/install.md",
        "https://docs.langchain.com/oss/python/langchain/philosophy.md",
        "https://docs.langchain.com/oss/python/langchain/agents.md",
        "https://docs.langchain.com/oss/python/langchain/tools.md",
        "https://docs.langchain.com/oss/python/langchain/short-term-memory.md",
        "https://docs.langchain.com/oss/python/langchain/long-term-memory.md",
        "https://docs.langchain.com/oss/python/langchain/knowledge-base.md",
        "https://docs.langchain.com/oss/python/langchain/chunking.md",
        "https://docs.langchain.com/oss/python/langchain/retrieval-optimization.md",
    ),
    topics=("agents", "llm", "rag", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official LangChain Python docs seed: create_agent harness, tools, memory, "
        "and RAG tutorials (semantic search, chunking, retrieval optimization)."
    ),
    authors=("LangChain",),
)


# Primary entry: https://docs.ragas.io/ → /en/stable/
# Core intro + RAG eval metrics cluster only — never expand via link crawl.
RAGAS_DOCS = UrlSeedSpec(
    slug="ragas-docs",
    title="Ragas Documentation (official)",
    source_url="https://docs.ragas.io/",
    seed_urls=(
        "https://docs.ragas.io/en/stable/",
        "https://docs.ragas.io/en/stable/getstarted/",
        "https://docs.ragas.io/en/stable/getstarted/rag_eval/",
        "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/",
        "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/",
        "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/",
        "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/",
        "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/",
    ),
    topics=("eval", "rag", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Ragas documentation: evaluation framework for AI applications, "
        "getting started with RAG evaluation, and core metrics (faithfulness, "
        "context precision, context recall, answer relevancy)."
    ),
    authors=("Vibrant Labs", "Ragas contributors"),
)


# Primary: https://platform.openai.com/docs/ (redirects to developers.openai.com).
# Chat / embeddings / Decisions-adjacent guides only — never expand via link crawl.
OPENAI_API_DOCS = UrlSeedSpec(
    slug="openai-api-docs",
    title="OpenAI API Platform Documentation",
    source_url="https://platform.openai.com/docs/",
    seed_urls=(
        "https://platform.openai.com/docs/",
        "https://developers.openai.com/api/docs/quickstart",
        "https://developers.openai.com/api/docs/guides/text",
        "https://developers.openai.com/api/docs/guides/embeddings",
        "https://developers.openai.com/api/docs/guides/reasoning",
        "https://developers.openai.com/api/docs/guides/tools",
        "https://developers.openai.com/api/docs/guides/prompt-engineering",
        "https://developers.openai.com/api/docs/models",
        "https://developers.openai.com/api/reference/resources/chat",
        "https://developers.openai.com/api/reference/resources/embeddings",
    ),
    topics=("llm", "rag", "agents", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official OpenAI API platform docs: quickstart, text generation, embeddings, "
        "reasoning, tools, prompt engineering, models, and Chat/Embeddings API reference."
    ),
    authors=("OpenAI",),
)



# Primary entry: https://qdrant.tech/documentation/
# Markdown endpoints (bounded core + search cluster; never expand via link crawl).
QDRANT_DOCS = UrlSeedSpec(
    slug="qdrant-docs",
    title="Qdrant Documentation (official)",
    source_url="https://qdrant.tech/documentation/",
    seed_urls=(
        "https://qdrant.tech/documentation/overview/what-is-qdrant.md",
        "https://qdrant.tech/documentation/overview/vector-search.md",
        "https://qdrant.tech/documentation/quickstart.md",
        "https://qdrant.tech/documentation/manage-data/collections.md",
        "https://qdrant.tech/documentation/manage-data/points.md",
        "https://qdrant.tech/documentation/manage-data/vectors.md",
        "https://qdrant.tech/documentation/search/search.md",
        "https://qdrant.tech/documentation/search/filtering.md",
    ),
    topics=("rag", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Qdrant vector database documentation: what Qdrant is, vector "
        "search concepts, local quickstart, collections/points/vectors, and "
        "similarity search with payload filtering."
    ),
    authors=("Qdrant",),
)


# Primary: https://fastapi.tiangolo.com/
# Tutorial + features cluster only — never expand via link crawl.
FASTAPI_DOCS = UrlSeedSpec(
    slug="fastapi-docs",
    title="FastAPI Documentation (official)",
    source_url="https://fastapi.tiangolo.com/",
    seed_urls=(
        "https://fastapi.tiangolo.com/",
        "https://fastapi.tiangolo.com/features/",
        "https://fastapi.tiangolo.com/tutorial/",
        "https://fastapi.tiangolo.com/tutorial/first-steps/",
        "https://fastapi.tiangolo.com/tutorial/path-params/",
        "https://fastapi.tiangolo.com/tutorial/query-params/",
        "https://fastapi.tiangolo.com/tutorial/body/",
        "https://fastapi.tiangolo.com/tutorial/dependencies/",
        "https://fastapi.tiangolo.com/async/",
        "https://fastapi.tiangolo.com/tutorial/security/",
    ),
    topics=("validation", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official FastAPI documentation: high-performance Python web APIs, "
        "features overview, tutorial (first steps, path/query/body, dependencies), "
        "async concurrency, and security overview."
    ),
    authors=("Sebastián Ramírez", "FastAPI contributors"),
)


# Primary entry: https://huggingface.co/docs/transformers/
# Markdown endpoints (core inference/training cluster; never expand via link crawl).
HF_TRANSFORMERS_DOCS = UrlSeedSpec(
    slug="hf-transformers",
    title="Hugging Face Transformers Documentation (official)",
    source_url="https://huggingface.co/docs/transformers/",
    seed_urls=(
        "https://huggingface.co/docs/transformers/index.md",
        "https://huggingface.co/docs/transformers/installation.md",
        "https://huggingface.co/docs/transformers/quicktour.md",
        "https://huggingface.co/docs/transformers/philosophy.md",
        "https://huggingface.co/docs/transformers/pipeline_tutorial.md",
        "https://huggingface.co/docs/transformers/llm_tutorial.md",
        "https://huggingface.co/docs/transformers/training.md",
        "https://huggingface.co/docs/transformers/peft.md",
    ),
    topics=("transformers", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Hugging Face Transformers docs: library overview, installation, "
        "quickstart, philosophy, Pipeline inference, text generation, fine-tuning "
        "with Trainer, and PEFT integration."
    ),
    authors=("Hugging Face",),
)


# Primary entry: https://docs.vllm.ai/ → /en/stable/
# Core intro + serving/inference cluster only — never expand via link crawl.
VLLM_DOCS = UrlSeedSpec(
    slug="vllm-docs",
    title="vLLM Documentation (official)",
    source_url="https://docs.vllm.ai/",
    seed_urls=(
        "https://docs.vllm.ai/en/stable/",
        "https://docs.vllm.ai/en/stable/getting_started/quickstart/",
        "https://docs.vllm.ai/en/stable/getting_started/installation/",
        # openai_compatible_server/ is a meta-refresh stub → online_serving/
        "https://docs.vllm.ai/en/stable/serving/online_serving/",
        "https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/",
        "https://docs.vllm.ai/en/stable/serving/offline_inference/",
        "https://docs.vllm.ai/en/stable/models/supported_models/",
        "https://docs.vllm.ai/en/stable/configuration/engine_args/",
        "https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/",
        "https://docs.vllm.ai/en/stable/design/arch_overview/",
    ),
    topics=("llm", "quantization", "rag"),
    paper_type=PaperType.systems,
    abstract=(
        "Official vLLM documentation: high-throughput LLM serving engine, "
        "quickstart and installation, OpenAI-compatible server, offline "
        "inference, supported models, engine arguments, automatic prefix "
        "caching, and architecture overview."
    ),
    authors=("vLLM team",),
)

# Primary: PyPI + GitHub README/docs (Batch 3D extras).
# PyPI project HTML is JS-walled — use /pypi/<pkg>/json description + raw GitHub.
# Never expand via link crawl.
HTTPX_TENACITY_DOCS = UrlSeedSpec(
    slug="httpx-tenacity",
    title="httpx + tenacity (PyPI / GitHub README docs)",
    source_url="https://pypi.org/project/httpx/",
    seed_urls=(
        "https://pypi.org/pypi/httpx/json",
        "https://raw.githubusercontent.com/encode/httpx/master/README.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/index.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/quickstart.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/async.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/api.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/exceptions.md",
        "https://pypi.org/pypi/tenacity/json",
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/index.rst",
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/api.rst",
    ),
    topics=("llm", "agents", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Bounded PyPI + GitHub README seed for httpx (HTTP client) and tenacity "
        "(retry library): package metadata, READMEs, httpx quickstart/async/API/"
        "exceptions docs, and tenacity index + API reference."
    ),
    authors=("Encode OSS", "Julien Danjou", "tenacity contributors"),
)

# Primary entry: https://docs.smith.langchain.com/ (redirects to docs.langchain.com/langsmith/).
# Markdown endpoints only — observability / eval / prompts cluster; never expand via crawl.
LANGSMITH_DOCS = UrlSeedSpec(
    slug="langsmith-docs",
    title="LangSmith Documentation (official)",
    source_url="https://docs.smith.langchain.com/",
    seed_urls=(
        # home.md redirects to observability.md — keep one copy only
        "https://docs.langchain.com/langsmith/observability.md",
        "https://docs.langchain.com/langsmith/observability-concepts.md",
        "https://docs.langchain.com/langsmith/observability-quickstart.md",
        "https://docs.langchain.com/langsmith/trace-with-langchain.md",
        "https://docs.langchain.com/langsmith/log-llm-trace.md",
        "https://docs.langchain.com/langsmith/evaluation.md",
        "https://docs.langchain.com/langsmith/evaluation-concepts.md",
        "https://docs.langchain.com/langsmith/evaluate-llm-application.md",
        "https://docs.langchain.com/langsmith/manage-datasets.md",
        "https://docs.langchain.com/langsmith/prompt-engineering-concepts.md",
        "https://docs.langchain.com/langsmith/prompt-context-hub.md",
    ),
    topics=("eval", "llm", "agents"),
    paper_type=PaperType.systems,
    abstract=(
        "Official LangSmith documentation: observability and tracing concepts, "
        "LangChain tracing quickstart, evaluation concepts and how-to, datasets, "
        "and prompt engineering / Prompt & Context Hub."
    ),
    authors=("LangChain",),
)

# Primary entry: https://ai.pydantic.dev/ (redirects to pydantic.dev/docs/ai/).
# Core agent SDK cluster only — never expand via link crawl.
PYDANTIC_AI_DOCS = UrlSeedSpec(
    slug="pydantic-ai-docs",
    title="Pydantic AI Documentation (official)",
    source_url="https://ai.pydantic.dev/",
    seed_urls=(
        "https://pydantic.dev/docs/ai/overview/",
        "https://pydantic.dev/docs/ai/overview/install/",
        "https://pydantic.dev/docs/ai/core-concepts/agent/",
        "https://pydantic.dev/docs/ai/core-concepts/dependencies/",
        "https://pydantic.dev/docs/ai/core-concepts/output/",
        "https://pydantic.dev/docs/ai/core-concepts/message-history/",
        "https://pydantic.dev/docs/ai/tools-toolsets/tools/",
        "https://pydantic.dev/docs/ai/models/overview/",
    ),
    topics=("agents", "llm", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Pydantic AI documentation: Python AI SDK overview and install, "
        "Agent core concepts, dependencies, structured output, message history, "
        "function tools, and model providers."
    ),
    authors=("Samuel Colvin", "Pydantic team"),
)

# Primary: https://docs.docker.com/engine/ + https://docs.docker.com/compose/
# Wave E Batch 6A — Engine + Compose cluster only; never expand via link crawl.
DOCKER_DOCS = UrlSeedSpec(
    slug="docker-docs",
    title="Docker Engine + Compose Documentation (official)",
    source_url="https://docs.docker.com/engine/",
    seed_urls=(
        "https://docs.docker.com/engine/",
        "https://docs.docker.com/engine/install/",
        "https://docs.docker.com/engine/containers/run/",
        "https://docs.docker.com/engine/storage/",
        "https://docs.docker.com/engine/storage/volumes/",
        "https://docs.docker.com/engine/network/",
        "https://docs.docker.com/compose/",
        "https://docs.docker.com/compose/intro/compose-application-model/",
        "https://docs.docker.com/compose/gettingstarted/",
        "https://docs.docker.com/reference/compose-file/",
    ),
    topics=("containers",),
    paper_type=PaperType.systems,
    abstract=(
        "Official Docker documentation seed for Engine and Compose: Engine "
        "overview and install, running containers, storage and volumes, "
        "networking overview, Compose overview and application model, "
        "Compose quickstart, and Compose file reference."
    ),
    authors=("Docker Inc.",),
)

# Primary entry: https://redis.io/docs/
# Cache / data-types / persistence / replication cluster only — never expand via crawl.
# Prefer mid-size HTML pages with real body text; skip empty SPA shells and MB-scale
# per-type command dumps (hashes/lists/sets).
REDIS_DOCS = UrlSeedSpec(
    slug="redis-docs",
    title="Redis Documentation (official)",
    source_url="https://redis.io/docs/",
    seed_urls=(
        "https://redis.io/docs/latest/",
        "https://redis.io/docs/latest/get-started/",
        "https://redis.io/docs/latest/develop/data-types/",
        "https://redis.io/docs/latest/develop/using-commands/keyspace/",
        "https://redis.io/docs/latest/develop/using-commands/transactions/",
        "https://redis.io/docs/latest/develop/using-commands/pipelining/",
        "https://redis.io/docs/latest/develop/reference/eviction/",
        "https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/",
        "https://redis.io/docs/latest/operate/oss_and_stack/management/replication/",
        "https://redis.io/docs/latest/operate/oss_and_stack/management/optimization/memory-optimization/",
    ),
    topics=("memory", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Redis documentation seed: get started, core data types overview, "
        "keyspace/transactions/pipelining, eviction policies, RDB/AOF persistence, "
        "replication, and memory optimization."
    ),
    authors=("Redis Ltd.", "Redis docs contributors"),
)

# Primary: https://platform.openai.com/docs/ (redirects to developers.openai.com).
# Chat / embeddings / Decisions-adjacent guides only — never expand via link crawl.
OPENAI_API_DOCS = UrlSeedSpec(
    slug="openai-api-docs",
    title="OpenAI API Platform Documentation",
    source_url="https://platform.openai.com/docs/",
    seed_urls=(
        "https://platform.openai.com/docs/",
        "https://developers.openai.com/api/docs/quickstart",
        "https://developers.openai.com/api/docs/guides/text",
        "https://developers.openai.com/api/docs/guides/embeddings",
        "https://developers.openai.com/api/docs/guides/reasoning",
        "https://developers.openai.com/api/docs/guides/tools",
        "https://developers.openai.com/api/docs/guides/prompt-engineering",
        "https://developers.openai.com/api/docs/models",
        "https://developers.openai.com/api/reference/resources/chat",
        "https://developers.openai.com/api/reference/resources/embeddings",
    ),
    topics=("llm", "rag", "agents", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official OpenAI API platform docs: quickstart, text generation, embeddings, "
        "reasoning, tools, prompt engineering, models, and Chat/Embeddings API reference."
    ),
    authors=("OpenAI",),
)



# Primary entry: https://qdrant.tech/documentation/
# Markdown endpoints (bounded core + search cluster; never expand via link crawl).
QDRANT_DOCS = UrlSeedSpec(
    slug="qdrant-docs",
    title="Qdrant Documentation (official)",
    source_url="https://qdrant.tech/documentation/",
    seed_urls=(
        "https://qdrant.tech/documentation/overview/what-is-qdrant.md",
        "https://qdrant.tech/documentation/overview/vector-search.md",
        "https://qdrant.tech/documentation/quickstart.md",
        "https://qdrant.tech/documentation/manage-data/collections.md",
        "https://qdrant.tech/documentation/manage-data/points.md",
        "https://qdrant.tech/documentation/manage-data/vectors.md",
        "https://qdrant.tech/documentation/search/search.md",
        "https://qdrant.tech/documentation/search/filtering.md",
    ),
    topics=("rag", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Qdrant vector database documentation: what Qdrant is, vector "
        "search concepts, local quickstart, collections/points/vectors, and "
        "similarity search with payload filtering."
    ),
    authors=("Qdrant",),
)


# Primary: https://fastapi.tiangolo.com/
# Tutorial + features cluster only — never expand via link crawl.
FASTAPI_DOCS = UrlSeedSpec(
    slug="fastapi-docs",
    title="FastAPI Documentation (official)",
    source_url="https://fastapi.tiangolo.com/",
    seed_urls=(
        "https://fastapi.tiangolo.com/",
        "https://fastapi.tiangolo.com/features/",
        "https://fastapi.tiangolo.com/tutorial/",
        "https://fastapi.tiangolo.com/tutorial/first-steps/",
        "https://fastapi.tiangolo.com/tutorial/path-params/",
        "https://fastapi.tiangolo.com/tutorial/query-params/",
        "https://fastapi.tiangolo.com/tutorial/body/",
        "https://fastapi.tiangolo.com/tutorial/dependencies/",
        "https://fastapi.tiangolo.com/async/",
        "https://fastapi.tiangolo.com/tutorial/security/",
    ),
    topics=("validation", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official FastAPI documentation: high-performance Python web APIs, "
        "features overview, tutorial (first steps, path/query/body, dependencies), "
        "async concurrency, and security overview."
    ),
    authors=("Sebastián Ramírez", "FastAPI contributors"),
)


# Primary entry: https://huggingface.co/docs/transformers/
# Markdown endpoints (core inference/training cluster; never expand via link crawl).
HF_TRANSFORMERS_DOCS = UrlSeedSpec(
    slug="hf-transformers",
    title="Hugging Face Transformers Documentation (official)",
    source_url="https://huggingface.co/docs/transformers/",
    seed_urls=(
        "https://huggingface.co/docs/transformers/index.md",
        "https://huggingface.co/docs/transformers/installation.md",
        "https://huggingface.co/docs/transformers/quicktour.md",
        "https://huggingface.co/docs/transformers/philosophy.md",
        "https://huggingface.co/docs/transformers/pipeline_tutorial.md",
        "https://huggingface.co/docs/transformers/llm_tutorial.md",
        "https://huggingface.co/docs/transformers/training.md",
        "https://huggingface.co/docs/transformers/peft.md",
    ),
    topics=("transformers", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Hugging Face Transformers docs: library overview, installation, "
        "quickstart, philosophy, Pipeline inference, text generation, fine-tuning "
        "with Trainer, and PEFT integration."
    ),
    authors=("Hugging Face",),
)


# Primary entry: https://docs.vllm.ai/ → /en/stable/
# Core intro + serving/inference cluster only — never expand via link crawl.
VLLM_DOCS = UrlSeedSpec(
    slug="vllm-docs",
    title="vLLM Documentation (official)",
    source_url="https://docs.vllm.ai/",
    seed_urls=(
        "https://docs.vllm.ai/en/stable/",
        "https://docs.vllm.ai/en/stable/getting_started/quickstart/",
        "https://docs.vllm.ai/en/stable/getting_started/installation/",
        # openai_compatible_server/ is a meta-refresh stub → online_serving/
        "https://docs.vllm.ai/en/stable/serving/online_serving/",
        "https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/",
        "https://docs.vllm.ai/en/stable/serving/offline_inference/",
        "https://docs.vllm.ai/en/stable/models/supported_models/",
        "https://docs.vllm.ai/en/stable/configuration/engine_args/",
        "https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/",
        "https://docs.vllm.ai/en/stable/design/arch_overview/",
    ),
    topics=("llm", "quantization", "rag"),
    paper_type=PaperType.systems,
    abstract=(
        "Official vLLM documentation: high-throughput LLM serving engine, "
        "quickstart and installation, OpenAI-compatible server, offline "
        "inference, supported models, engine arguments, automatic prefix "
        "caching, and architecture overview."
    ),
    authors=("vLLM team",),
)

# Primary: PyPI + GitHub README/docs (Batch 3D extras).
# PyPI project HTML is JS-walled — use /pypi/<pkg>/json description + raw GitHub.
# Never expand via link crawl.
HTTPX_TENACITY_DOCS = UrlSeedSpec(
    slug="httpx-tenacity",
    title="httpx + tenacity (PyPI / GitHub README docs)",
    source_url="https://pypi.org/project/httpx/",
    seed_urls=(
        "https://pypi.org/pypi/httpx/json",
        "https://raw.githubusercontent.com/encode/httpx/master/README.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/index.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/quickstart.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/async.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/api.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/exceptions.md",
        "https://pypi.org/pypi/tenacity/json",
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/index.rst",
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/api.rst",
    ),
    topics=("llm", "agents", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Bounded PyPI + GitHub README seed for httpx (HTTP client) and tenacity "
        "(retry library): package metadata, READMEs, httpx quickstart/async/API/"
        "exceptions docs, and tenacity index + API reference."
    ),
    authors=("Encode OSS", "Julien Danjou", "tenacity contributors"),
)

# Primary entry: https://docs.smith.langchain.com/ (redirects to docs.langchain.com/langsmith/).
# Markdown endpoints only — observability / eval / prompts cluster; never expand via crawl.
LANGSMITH_DOCS = UrlSeedSpec(
    slug="langsmith-docs",
    title="LangSmith Documentation (official)",
    source_url="https://docs.smith.langchain.com/",
    seed_urls=(
        # home.md redirects to observability.md — keep one copy only
        "https://docs.langchain.com/langsmith/observability.md",
        "https://docs.langchain.com/langsmith/observability-concepts.md",
        "https://docs.langchain.com/langsmith/observability-quickstart.md",
        "https://docs.langchain.com/langsmith/trace-with-langchain.md",
        "https://docs.langchain.com/langsmith/log-llm-trace.md",
        "https://docs.langchain.com/langsmith/evaluation.md",
        "https://docs.langchain.com/langsmith/evaluation-concepts.md",
        "https://docs.langchain.com/langsmith/evaluate-llm-application.md",
        "https://docs.langchain.com/langsmith/manage-datasets.md",
        "https://docs.langchain.com/langsmith/prompt-engineering-concepts.md",
        "https://docs.langchain.com/langsmith/prompt-context-hub.md",
    ),
    topics=("eval", "llm", "agents"),
    paper_type=PaperType.systems,
    abstract=(
        "Official LangSmith documentation: observability and tracing concepts, "
        "LangChain tracing quickstart, evaluation concepts and how-to, datasets, "
        "and prompt engineering / Prompt & Context Hub."
    ),
    authors=("LangChain",),
)

# Primary entry: https://ai.pydantic.dev/ (redirects to pydantic.dev/docs/ai/).
# Core agent SDK cluster only — never expand via link crawl.
PYDANTIC_AI_DOCS = UrlSeedSpec(
    slug="pydantic-ai-docs",
    title="Pydantic AI Documentation (official)",
    source_url="https://ai.pydantic.dev/",
    seed_urls=(
        "https://pydantic.dev/docs/ai/overview/",
        "https://pydantic.dev/docs/ai/overview/install/",
        "https://pydantic.dev/docs/ai/core-concepts/agent/",
        "https://pydantic.dev/docs/ai/core-concepts/dependencies/",
        "https://pydantic.dev/docs/ai/core-concepts/output/",
        "https://pydantic.dev/docs/ai/core-concepts/message-history/",
        "https://pydantic.dev/docs/ai/tools-toolsets/tools/",
        "https://pydantic.dev/docs/ai/models/overview/",
    ),
    topics=("agents", "llm", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Pydantic AI documentation: Python AI SDK overview and install, "
        "Agent core concepts, dependencies, structured output, message history, "
        "function tools, and model providers."
    ),
    authors=("Samuel Colvin", "Pydantic team"),
)

# Primary entry: https://kubernetes.io/docs/concepts/
# Bounded concepts cluster only — never expand via link crawl.
KUBERNETES_DOCS = UrlSeedSpec(
    slug="kubernetes-docs",
    title="Kubernetes Concepts Documentation (official)",
    source_url="https://kubernetes.io/docs/concepts/",
    seed_urls=(
        "https://kubernetes.io/docs/concepts/overview/",
        "https://kubernetes.io/docs/concepts/architecture/",
        "https://kubernetes.io/docs/concepts/overview/working-with-objects/",
        "https://kubernetes.io/docs/concepts/overview/working-with-objects/namespaces/",
        "https://kubernetes.io/docs/concepts/workloads/pods/",
        "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
        "https://kubernetes.io/docs/concepts/services-networking/service/",
        "https://kubernetes.io/docs/concepts/services-networking/ingress/",
        "https://kubernetes.io/docs/concepts/storage/volumes/",
        "https://kubernetes.io/docs/concepts/configuration/configmap/",
        "https://kubernetes.io/docs/concepts/security/overview/",
    ),
    topics=("kubernetes", "containers"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Kubernetes Concepts documentation: platform overview and architecture, "
        "API objects and namespaces, Pods and Deployments, Services and Ingress, "
        "Volumes, ConfigMaps, and cluster security overview."
    ),
    authors=("Kubernetes Authors", "CNCF"),
)

# Primary: https://platform.openai.com/docs/ (redirects to developers.openai.com).
# Chat / embeddings / Decisions-adjacent guides only — never expand via link crawl.
OPENAI_API_DOCS = UrlSeedSpec(
    slug="openai-api-docs",
    title="OpenAI API Platform Documentation",
    source_url="https://platform.openai.com/docs/",
    seed_urls=(
        "https://platform.openai.com/docs/",
        "https://developers.openai.com/api/docs/quickstart",
        "https://developers.openai.com/api/docs/guides/text",
        "https://developers.openai.com/api/docs/guides/embeddings",
        "https://developers.openai.com/api/docs/guides/reasoning",
        "https://developers.openai.com/api/docs/guides/tools",
        "https://developers.openai.com/api/docs/guides/prompt-engineering",
        "https://developers.openai.com/api/docs/models",
        "https://developers.openai.com/api/reference/resources/chat",
        "https://developers.openai.com/api/reference/resources/embeddings",
    ),
    topics=("llm", "rag", "agents", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official OpenAI API platform docs: quickstart, text generation, embeddings, "
        "reasoning, tools, prompt engineering, models, and Chat/Embeddings API reference."
    ),
    authors=("OpenAI",),
)



# Primary entry: https://qdrant.tech/documentation/
# Markdown endpoints (bounded core + search cluster; never expand via link crawl).
QDRANT_DOCS = UrlSeedSpec(
    slug="qdrant-docs",
    title="Qdrant Documentation (official)",
    source_url="https://qdrant.tech/documentation/",
    seed_urls=(
        "https://qdrant.tech/documentation/overview/what-is-qdrant.md",
        "https://qdrant.tech/documentation/overview/vector-search.md",
        "https://qdrant.tech/documentation/quickstart.md",
        "https://qdrant.tech/documentation/manage-data/collections.md",
        "https://qdrant.tech/documentation/manage-data/points.md",
        "https://qdrant.tech/documentation/manage-data/vectors.md",
        "https://qdrant.tech/documentation/search/search.md",
        "https://qdrant.tech/documentation/search/filtering.md",
    ),
    topics=("rag", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Qdrant vector database documentation: what Qdrant is, vector "
        "search concepts, local quickstart, collections/points/vectors, and "
        "similarity search with payload filtering."
    ),
    authors=("Qdrant",),
)


# Primary: https://fastapi.tiangolo.com/
# Tutorial + features cluster only — never expand via link crawl.
FASTAPI_DOCS = UrlSeedSpec(
    slug="fastapi-docs",
    title="FastAPI Documentation (official)",
    source_url="https://fastapi.tiangolo.com/",
    seed_urls=(
        "https://fastapi.tiangolo.com/",
        "https://fastapi.tiangolo.com/features/",
        "https://fastapi.tiangolo.com/tutorial/",
        "https://fastapi.tiangolo.com/tutorial/first-steps/",
        "https://fastapi.tiangolo.com/tutorial/path-params/",
        "https://fastapi.tiangolo.com/tutorial/query-params/",
        "https://fastapi.tiangolo.com/tutorial/body/",
        "https://fastapi.tiangolo.com/tutorial/dependencies/",
        "https://fastapi.tiangolo.com/async/",
        "https://fastapi.tiangolo.com/tutorial/security/",
    ),
    topics=("validation", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official FastAPI documentation: high-performance Python web APIs, "
        "features overview, tutorial (first steps, path/query/body, dependencies), "
        "async concurrency, and security overview."
    ),
    authors=("Sebastián Ramírez", "FastAPI contributors"),
)


# Primary entry: https://huggingface.co/docs/transformers/
# Markdown endpoints (core inference/training cluster; never expand via link crawl).
HF_TRANSFORMERS_DOCS = UrlSeedSpec(
    slug="hf-transformers",
    title="Hugging Face Transformers Documentation (official)",
    source_url="https://huggingface.co/docs/transformers/",
    seed_urls=(
        "https://huggingface.co/docs/transformers/index.md",
        "https://huggingface.co/docs/transformers/installation.md",
        "https://huggingface.co/docs/transformers/quicktour.md",
        "https://huggingface.co/docs/transformers/philosophy.md",
        "https://huggingface.co/docs/transformers/pipeline_tutorial.md",
        "https://huggingface.co/docs/transformers/llm_tutorial.md",
        "https://huggingface.co/docs/transformers/training.md",
        "https://huggingface.co/docs/transformers/peft.md",
    ),
    topics=("transformers", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Hugging Face Transformers docs: library overview, installation, "
        "quickstart, philosophy, Pipeline inference, text generation, fine-tuning "
        "with Trainer, and PEFT integration."
    ),
    authors=("Hugging Face",),
)


# Primary entry: https://docs.vllm.ai/ → /en/stable/
# Core intro + serving/inference cluster only — never expand via link crawl.
VLLM_DOCS = UrlSeedSpec(
    slug="vllm-docs",
    title="vLLM Documentation (official)",
    source_url="https://docs.vllm.ai/",
    seed_urls=(
        "https://docs.vllm.ai/en/stable/",
        "https://docs.vllm.ai/en/stable/getting_started/quickstart/",
        "https://docs.vllm.ai/en/stable/getting_started/installation/",
        # openai_compatible_server/ is a meta-refresh stub → online_serving/
        "https://docs.vllm.ai/en/stable/serving/online_serving/",
        "https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/",
        "https://docs.vllm.ai/en/stable/serving/offline_inference/",
        "https://docs.vllm.ai/en/stable/models/supported_models/",
        "https://docs.vllm.ai/en/stable/configuration/engine_args/",
        "https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/",
        "https://docs.vllm.ai/en/stable/design/arch_overview/",
    ),
    topics=("llm", "quantization", "rag"),
    paper_type=PaperType.systems,
    abstract=(
        "Official vLLM documentation: high-throughput LLM serving engine, "
        "quickstart and installation, OpenAI-compatible server, offline "
        "inference, supported models, engine arguments, automatic prefix "
        "caching, and architecture overview."
    ),
    authors=("vLLM team",),
)

# Primary: PyPI + GitHub README/docs (Batch 3D extras).
# PyPI project HTML is JS-walled — use /pypi/<pkg>/json description + raw GitHub.
# Never expand via link crawl.
HTTPX_TENACITY_DOCS = UrlSeedSpec(
    slug="httpx-tenacity",
    title="httpx + tenacity (PyPI / GitHub README docs)",
    source_url="https://pypi.org/project/httpx/",
    seed_urls=(
        "https://pypi.org/pypi/httpx/json",
        "https://raw.githubusercontent.com/encode/httpx/master/README.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/index.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/quickstart.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/async.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/api.md",
        "https://raw.githubusercontent.com/encode/httpx/master/docs/exceptions.md",
        "https://pypi.org/pypi/tenacity/json",
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/index.rst",
        "https://raw.githubusercontent.com/jd/tenacity/main/doc/source/api.rst",
    ),
    topics=("llm", "agents", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Bounded PyPI + GitHub README seed for httpx (HTTP client) and tenacity "
        "(retry library): package metadata, READMEs, httpx quickstart/async/API/"
        "exceptions docs, and tenacity index + API reference."
    ),
    authors=("Encode OSS", "Julien Danjou", "tenacity contributors"),
)

# Primary entry: https://docs.smith.langchain.com/ (redirects to docs.langchain.com/langsmith/).
# Markdown endpoints only — observability / eval / prompts cluster; never expand via crawl.
LANGSMITH_DOCS = UrlSeedSpec(
    slug="langsmith-docs",
    title="LangSmith Documentation (official)",
    source_url="https://docs.smith.langchain.com/",
    seed_urls=(
        # home.md redirects to observability.md — keep one copy only
        "https://docs.langchain.com/langsmith/observability.md",
        "https://docs.langchain.com/langsmith/observability-concepts.md",
        "https://docs.langchain.com/langsmith/observability-quickstart.md",
        "https://docs.langchain.com/langsmith/trace-with-langchain.md",
        "https://docs.langchain.com/langsmith/log-llm-trace.md",
        "https://docs.langchain.com/langsmith/evaluation.md",
        "https://docs.langchain.com/langsmith/evaluation-concepts.md",
        "https://docs.langchain.com/langsmith/evaluate-llm-application.md",
        "https://docs.langchain.com/langsmith/manage-datasets.md",
        "https://docs.langchain.com/langsmith/prompt-engineering-concepts.md",
        "https://docs.langchain.com/langsmith/prompt-context-hub.md",
    ),
    topics=("eval", "llm", "agents"),
    paper_type=PaperType.systems,
    abstract=(
        "Official LangSmith documentation: observability and tracing concepts, "
        "LangChain tracing quickstart, evaluation concepts and how-to, datasets, "
        "and prompt engineering / Prompt & Context Hub."
    ),
    authors=("LangChain",),
)

# Primary entry: https://ai.pydantic.dev/ (redirects to pydantic.dev/docs/ai/).
# Core agent SDK cluster only — never expand via link crawl.
PYDANTIC_AI_DOCS = UrlSeedSpec(
    slug="pydantic-ai-docs",
    title="Pydantic AI Documentation (official)",
    source_url="https://ai.pydantic.dev/",
    seed_urls=(
        "https://pydantic.dev/docs/ai/overview/",
        "https://pydantic.dev/docs/ai/overview/install/",
        "https://pydantic.dev/docs/ai/core-concepts/agent/",
        "https://pydantic.dev/docs/ai/core-concepts/dependencies/",
        "https://pydantic.dev/docs/ai/core-concepts/output/",
        "https://pydantic.dev/docs/ai/core-concepts/message-history/",
        "https://pydantic.dev/docs/ai/tools-toolsets/tools/",
        "https://pydantic.dev/docs/ai/models/overview/",
    ),
    topics=("agents", "llm", "tool-use"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Pydantic AI documentation: Python AI SDK overview and install, "
        "Agent core concepts, dependencies, structured output, message history, "
        "function tools, and model providers."
    ),
    authors=("Samuel Colvin", "Pydantic team"),
)

# Primary entry: https://www.postgresql.org/docs/current/
# Isolation / indexes / EXPLAIN / WAL / performance cluster — never expand via crawl.
POSTGRESQL_DOCS = UrlSeedSpec(
    slug="postgresql-docs",
    title="PostgreSQL Documentation (current)",
    source_url="https://www.postgresql.org/docs/current/",
    seed_urls=(
        "https://www.postgresql.org/docs/current/",
        "https://www.postgresql.org/docs/current/tutorial-transactions.html",
        "https://www.postgresql.org/docs/current/transaction-iso.html",
        "https://www.postgresql.org/docs/current/mvcc.html",
        "https://www.postgresql.org/docs/current/explicit-locking.html",
        "https://www.postgresql.org/docs/current/indexes.html",
        "https://www.postgresql.org/docs/current/indexes-types.html",
        "https://www.postgresql.org/docs/current/using-explain.html",
        "https://www.postgresql.org/docs/current/wal-intro.html",
        "https://www.postgresql.org/docs/current/performance-tips.html",
    ),
    topics=("databases", "memory"),
    paper_type=PaperType.systems,
    abstract=(
        "Official PostgreSQL documentation (current): transaction isolation and MVCC, "
        "explicit locking, indexes and index types, EXPLAIN, write-ahead logging "
        "introduction, and performance tips."
    ),
    authors=("The PostgreSQL Global Development Group",),
)

# Primary: https://grpc.io/docs/
# Wave E Batch 6B — concept + core guides only; never expand via link crawl.
GRPC_DOCS = UrlSeedSpec(
    slug="grpc-docs",
    title="gRPC Documentation (official)",
    source_url="https://grpc.io/docs/",
    seed_urls=(
        "https://grpc.io/docs/",
        "https://grpc.io/docs/what-is-grpc/introduction/",
        "https://grpc.io/docs/what-is-grpc/core-concepts/",
        "https://grpc.io/docs/guides/deadlines/",
        "https://grpc.io/docs/guides/metadata/",
        "https://grpc.io/docs/guides/performance/",
        "https://grpc.io/docs/guides/error/",
        "https://grpc.io/docs/guides/auth/",
        "https://grpc.io/docs/guides/cancellation/",
        "https://grpc.io/docs/guides/keepalive/",

# Primary: https://www.rfc-editor.org/rfc/rfc6455.html
# Wave E Batch 6B — RFC 6455 + MDN WebSocket API + nginx proxy; no crawl.
WEBSOCKET_DOCS = UrlSeedSpec(
    slug="websocket-docs",
    title="WebSocket Protocol (RFC 6455) + nginx proxy (+ MDN API)",
    source_url="https://www.rfc-editor.org/rfc/rfc6455.html",
        "https://www.rfc-editor.org/rfc/rfc6455.html",
        "https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API",
        "https://developer.mozilla.org/en-US/docs/Web/API/WebSocket",
        "https://nginx.org/en/docs/http/websocket.html",
        "https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API/Writing_WebSocket_servers",
        "https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API/Writing_WebSocket_client_applications",
        "https://developer.mozilla.org/en-US/docs/Web/API/CloseEvent",
        "https://developer.mozilla.org/en-US/docs/Web/API/MessageEvent",
    ),
    topics=("networking",),
    paper_type=PaperType.systems,
    abstract=(
        "Official gRPC documentation seed: docs hub, introduction and core "
        "concepts (RPC types / streaming), deadlines, metadata, performance, "
        "error handling, authentication, cancellation, and keepalive."
    ),
    authors=("gRPC Authors", "CNCF"),
        "WebSocket protocol RFC 6455, MDN WebSockets API and WebSocket "
        "interface, writing WebSocket servers and clients, CloseEvent and "
        "MessageEvent, plus nginx HTTP WebSocket proxying."
    authors=("IETF", "MDN Web Docs", "nginx"),
)

URL_SEEDS: dict[str, UrlSeedSpec] = {
PYDANTIC_DOCS.slug: PYDANTIC_DOCS,
    LANGGRAPH_DOCS.slug: LANGGRAPH_DOCS,
    LANGCHAIN_PYTHON_DOCS.slug: LANGCHAIN_PYTHON_DOCS,
    RAGAS_DOCS.slug: RAGAS_DOCS,
    OPENAI_API_DOCS.slug: OPENAI_API_DOCS,
    QDRANT_DOCS.slug: QDRANT_DOCS,
    FASTAPI_DOCS.slug: FASTAPI_DOCS,
    HF_TRANSFORMERS_DOCS.slug: HF_TRANSFORMERS_DOCS,
    VLLM_DOCS.slug: VLLM_DOCS,
    HTTPX_TENACITY_DOCS.slug: HTTPX_TENACITY_DOCS,
    LANGSMITH_DOCS.slug: LANGSMITH_DOCS,
    PYDANTIC_AI_DOCS.slug: PYDANTIC_AI_DOCS,
    DOCKER_DOCS.slug: DOCKER_DOCS,
    REDIS_DOCS.slug: REDIS_DOCS,
    KUBERNETES_DOCS.slug: KUBERNETES_DOCS,
    POSTGRESQL_DOCS.slug: POSTGRESQL_DOCS,
    GRPC_DOCS.slug: GRPC_DOCS,
<<<<<<< HEAD
    SRE_BOOK.slug: SRE_BOOK,
=======
    WEBSOCKET_DOCS.slug: WEBSOCKET_DOCS,
}

>>>>>>> 2a1f16e (feat(wave-e): ingest WebSocket RFC+MDN+nginx url:websocket-docs (Batch 6B))
SRE_BOOK = UrlSeedSpec(
    slug="sre-book",
    title="Google SRE Book (selected chapters)",
    source_url="https://sre.google/sre-book/table-of-contents/",
    seed_urls=(
        "https://sre.google/sre-book/introduction/",
        "https://sre.google/sre-book/embracing-risk/",
        "https://sre.google/sre-book/service-level-objectives/",
        "https://sre.google/sre-book/eliminating-toil/",
        "https://sre.google/sre-book/monitoring-distributed-systems/",
        "https://sre.google/sre-book/practical-alerting/",
        "https://sre.google/sre-book/postmortem-culture/",
        "https://sre.google/sre-book/managing-incidents/",
        "https://sre.google/sre-book/emergency-response/",
    ),
    topics=("systems",),
    paper_type=PaperType.systems,
    abstract=(
        "Selected free chapters from Site Reliability Engineering (O'Reilly / Google): "
        "introduction, embracing risk, SLOs, eliminating toil, monitoring distributed "
        "systems, practical alerting, postmortem culture, managing incidents, and "
        "emergency response."
    ),
    authors=("Betsy Beyer", "Chris Jones", "Jennifer Petoff", "Niall Richard Murphy", "Google SRE"),
)

KAFKA_DOCS = UrlSeedSpec(
    slug="kafka-docs",
    title="Apache Kafka Documentation (official)",
    source_url="https://kafka.apache.org/documentation/",
    seed_urls=(
        "https://kafka.apache.org/44/getting-started/introduction/",
        "https://kafka.apache.org/44/getting-started/uses/",
        "https://kafka.apache.org/44/getting-started/quickstart/",
        "https://kafka.apache.org/44/design/design/",
        "https://kafka.apache.org/44/implementation/log/",
        "https://kafka.apache.org/44/implementation/messages/",
        "https://kafka.apache.org/44/implementation/message-format/",
        "https://kafka.apache.org/44/implementation/distribution/",
        "https://kafka.apache.org/44/operations/basic-kafka-operations/",
        "https://kafka.apache.org/44/configuration/topic-configs/",
    ),
    topics=("memory",),
    paper_type=PaperType.systems,
    abstract=(
        "Official Apache Kafka documentation seed: introduction and use cases, "
        "quickstart, design (topics/partitions/producers/consumers/replication/"
        "log compaction), log and message implementation, basic operations, and "
        "topic configuration."
    ),
    authors=("Apache Software Foundation", "Apache Kafka"),
)


URL_SEEDS: dict[str, UrlSeedSpec] = {
    PYDANTIC_DOCS.slug: PYDANTIC_DOCS,
    LANGGRAPH_DOCS.slug: LANGGRAPH_DOCS,
    LANGCHAIN_PYTHON_DOCS.slug: LANGCHAIN_PYTHON_DOCS,
    RAGAS_DOCS.slug: RAGAS_DOCS,
    OPENAI_API_DOCS.slug: OPENAI_API_DOCS,
    QDRANT_DOCS.slug: QDRANT_DOCS,
    FASTAPI_DOCS.slug: FASTAPI_DOCS,
    HF_TRANSFORMERS_DOCS.slug: HF_TRANSFORMERS_DOCS,
    VLLM_DOCS.slug: VLLM_DOCS,
    HTTPX_TENACITY_DOCS.slug: HTTPX_TENACITY_DOCS,
    LANGSMITH_DOCS.slug: LANGSMITH_DOCS,
    PYDANTIC_AI_DOCS.slug: PYDANTIC_AI_DOCS,
    DOCKER_DOCS.slug: DOCKER_DOCS,
    REDIS_DOCS.slug: REDIS_DOCS,
    OPENAI_API_DOCS.slug: OPENAI_API_DOCS,
    QDRANT_DOCS.slug: QDRANT_DOCS,
    FASTAPI_DOCS.slug: FASTAPI_DOCS,
    HF_TRANSFORMERS_DOCS.slug: HF_TRANSFORMERS_DOCS,
    VLLM_DOCS.slug: VLLM_DOCS,
    HTTPX_TENACITY_DOCS.slug: HTTPX_TENACITY_DOCS,
    LANGSMITH_DOCS.slug: LANGSMITH_DOCS,
    PYDANTIC_AI_DOCS.slug: PYDANTIC_AI_DOCS,
    KUBERNETES_DOCS.slug: KUBERNETES_DOCS,
    OPENAI_API_DOCS.slug: OPENAI_API_DOCS,
    QDRANT_DOCS.slug: QDRANT_DOCS,
    FASTAPI_DOCS.slug: FASTAPI_DOCS,
    HF_TRANSFORMERS_DOCS.slug: HF_TRANSFORMERS_DOCS,
    VLLM_DOCS.slug: VLLM_DOCS,
    HTTPX_TENACITY_DOCS.slug: HTTPX_TENACITY_DOCS,
    LANGSMITH_DOCS.slug: LANGSMITH_DOCS,
    PYDANTIC_AI_DOCS.slug: PYDANTIC_AI_DOCS,
    POSTGRESQL_DOCS.slug: POSTGRESQL_DOCS,
    GRPC_DOCS.slug: GRPC_DOCS,
    SRE_BOOK.slug: SRE_BOOK,
    KAFKA_DOCS.slug: KAFKA_DOCS,
}
