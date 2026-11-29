# Gold evaluation sets (Step 3)

Per-document gold questions for retrieval / chunk ablation. **LLM drafts are not gold until `human_approved: true` after PDF verification.**

## File layout

One JSON file per doc, slug matching metadata:

```
data/eval/arxiv_1706.03762.json   # Attention (locked)
data/eval/arxiv_1810.04805.json   # BERT (Wave E)
data/eval/arxiv_2106.09685.json   # LoRA (Wave E)
data/eval/arxiv_2005.11401.json   # RAG Lewis et al. (Wave E)
data/eval/arxiv_2210.17323.json   # GPTQ (Wave E)
data/eval/arxiv_2210.03629.json   # ReAct (Wave E)
data/eval/arxiv_2312.00752.json   # Mamba (Wave E Batch 2)
data/eval/arxiv_2305.14314.json   # QLoRA (Wave E)
data/eval/arxiv_2005.14165.json   # GPT-3 (Wave E)
data/eval/arxiv_2211.17192.json   # Speculative Decoding (Wave E Batch 7B)
data/eval/arxiv_2309.17453.json   # StreamingLLM (Wave E Batch 7B)
data/eval/arxiv_2307.15043.json   # Universal Adversarial Attacks (Wave E Batch 7A)
data/eval/arxiv_2302.12173.json   # Indirect Prompt Injection (Wave E Batch 7A)
data/eval/arxiv_2211.10438.json   # SmoothQuant (Wave E Batch 5B)
data/eval/arxiv_2310.10383.json   # LLM Privacy survey (Wave E Batch 7A)
data/eval/arxiv_2205.14135.json   # FlashAttention (Wave E Batch 7B)
data/eval/arxiv_2401.10774.json   # Medusa (Wave E Batch 5B)
data/eval/arxiv_2307.02483.json   # Jailbroken (Wave E Batch 7A)
data/eval/arxiv_2303.18223.json   # LLM survey Zhao et al. (Wave E Batch 4D)

data/eval/arxiv_2309.06180.json   # vLLM / PagedAttention (Wave E Batch 5A)
data/eval/arxiv_2306.00978.json   # AWQ (Wave E Batch 7C)
data/eval/arxiv_1910.02054.json   # ZeRO (Wave E Batch 7C)
data/eval/arxiv_2203.15556.json   # Chinchilla (Wave E Batch 7C)
data/eval/arxiv_2001.08361.json   # Scaling Laws (Kaplan; Wave E Batch 7C)
data/eval/arxiv_2212.10496.json   # HyDE (Wave E Batch 4B)
data/eval/arxiv_2212.08073.json   # Constitutional AI (Wave E Batch 4C)
data/eval/arxiv_2310.16944.json   # Zephyr (Wave E Batch 4C)
data/eval/arxiv_2212.10560.json   # Self-Instruct (Batch 4C)
data/eval/arxiv_2203.02155.json   # InstructGPT (Wave E Batch 4C)
data/eval/arxiv_2310.03714.json   # DSPy (Wave E Batch 4C)
data/eval/arxiv_2305.18290.json   # DPO (Wave E Batch 4C)
data/eval/url_pydantic-docs.json  # Pydantic v2 docs (Batch 3, source=url)
data/eval/url_langgraph.json      # LangGraph docs (Batch 3, source=url)
data/eval/url_langchain-python-docs.json  # LangChain Python docs (Batch 3, source=url)
data/eval/url_ragas-docs.json     # Ragas docs (Batch 3, source=url)
data/eval/url_openai-api-docs.json  # OpenAI API docs (Batch 3, source=url)
data/eval/url_qdrant-docs.json      # Qdrant docs (Batch 3, source=url)
data/eval/url_fastapi-docs.json     # FastAPI docs (Batch 3C, source=url)
data/eval/url_hf-transformers.json  # HF Transformers docs (Batch 3C, source=url)
data/eval/url_vllm-docs.json        # vLLM docs (Batch 3C, source=url)
data/eval/url_httpx-tenacity.json   # httpx + tenacity (Batch 3D, source=url)
data/eval/url_langsmith-docs.json   # LangSmith docs (Batch 3D, source=url)
data/eval/url_pydantic-ai-docs.json # Pydantic AI docs (Batch 3D, source=url)
data/eval/url_orca-osdi22.json      # Orca OSDI22 OA PDF (Batch 7B, source=url)
data/eval/url_paxos-simple.json     # Paxos Made Simple OA PDF (Batch 7D, source=url)
data/eval/url_docker-docs.json      # Docker Engine+Compose docs (Batch 6A, source=url)
data/eval/url_redis-docs.json       # Redis docs (Batch 6A, source=url)
data/eval/arxiv_2302.13971.json   # LLaMA (Wave E Batch 4D)
data/eval/url_kubernetes-docs.json # Kubernetes Concepts (Batch 6A, source=url)
data/eval/url_postgresql-docs.json  # PostgreSQL docs (Batch 6A, source=url)
data/eval/url_grpc-docs.json        # gRPC docs (Batch 6B, source=url)
data/eval/url_sre-book.json         # Google SRE Book (Batch 6B, source=url)
data/eval/url_kubernetes-docs.json  # Kubernetes Concepts (Batch 6A, source=url)
data/eval/url_kafka-docs.json       # Apache Kafka docs (Batch 6B, source=url)
data/eval/url_websocket-docs.json  # WebSocket RFC+MDN+nginx (Batch 6B, source=url)
data/eval/url_use-the-index-luke.json  # Use The Index, Luke (Batch 6C, source=url)
data/eval/url_owasp-top-ten.json    # OWASP Top Ten + Cheat Sheets (Batch 6D, source=url)
data/eval/url_prometheus-otel.json  # Prometheus+OpenTelemetry docs (Batch 6D, source=url)
data/eval/url_python-concurrency.json  # Python asyncio+threading docs (Batch 6D, source=url)
data/eval/url_actions-pytest.json    # GitHub Actions + pytest docs (Batch 6D, source=url)
```

Validated by Pydantic models in `rag/models/eval_case.py` (`EvalSet` / `EvalCase` / `RelevantAnchor`).

Load + anti-cheat integrity (rebuilds PDF / URL-text chunks, checks gold ids/quotes):

```bash
python -m scripts.validate_eval --doc-id arxiv:1706.03762
python -m scripts.validate_eval --doc-id arxiv:1810.04805
python -m scripts.validate_eval --doc-id arxiv:2106.09685
python -m scripts.validate_eval --doc-id arxiv:2005.11401
python -m scripts.validate_eval --doc-id arxiv:2210.17323
python -m scripts.validate_eval --doc-id arxiv:2210.03629
python -m scripts.validate_eval --doc-id arxiv:2312.00752
python -m scripts.validate_eval --doc-id arxiv:2305.14314
python -m scripts.validate_eval --doc-id arxiv:2005.14165
python -m scripts.validate_eval --doc-id arxiv:2211.17192
python -m scripts.validate_eval --doc-id arxiv:2309.17453
python -m scripts.validate_eval --doc-id arxiv:2307.15043
python -m scripts.validate_eval --doc-id arxiv:2302.12173
python -m scripts.validate_eval --doc-id arxiv:2211.10438
python -m scripts.validate_eval --doc-id arxiv:2310.10383
python -m scripts.validate_eval --doc-id arxiv:2205.14135
python -m scripts.validate_eval --doc-id arxiv:2401.10774
python -m scripts.validate_eval --doc-id arxiv:2307.02483

python -m scripts.validate_eval --doc-id arxiv:2309.06180
python -m scripts.validate_eval --doc-id arxiv:2306.00978
python -m scripts.validate_eval --doc-id arxiv:2211.09110
python -m scripts.validate_eval --doc-id arxiv:1910.02054
python -m scripts.validate_eval --doc-id arxiv:2203.15556
python -m scripts.validate_eval --doc-id arxiv:2309.15217
python -m scripts.validate_eval --doc-id arxiv:2306.05685
python -m scripts.validate_eval --doc-id arxiv:2001.08361
python -m scripts.validate_eval --doc-id arxiv:2212.10496
python -m scripts.validate_eval --doc-id arxiv:2212.08073
python -m scripts.validate_eval --doc-id arxiv:2310.16944
python -m scripts.validate_eval --doc-id arxiv:2212.10560
python -m scripts.validate_eval --doc-id arxiv:2203.02155
python -m scripts.validate_eval --doc-id arxiv:2310.03714
python -m scripts.validate_eval --doc-id arxiv:2305.18290
python -m scripts.validate_eval --doc-id arxiv:2009.03300
python -m scripts.validate_eval --doc-id arxiv:2302.04761
python -m scripts.validate_eval --doc-id url:pydantic-docs
python -m scripts.validate_eval --doc-id url:langgraph
python -m scripts.validate_eval --doc-id url:langchain-python-docs
python -m scripts.validate_eval --doc-id url:ragas-docs
python -m scripts.validate_eval --doc-id url:openai-api-docs
python -m scripts.validate_eval --doc-id url:qdrant-docs
python -m scripts.validate_eval --doc-id url:fastapi-docs
python -m scripts.validate_eval --doc-id url:hf-transformers
python -m scripts.validate_eval --doc-id url:vllm-docs
python -m scripts.validate_eval --doc-id url:httpx-tenacity
python -m scripts.validate_eval --doc-id url:langsmith-docs
python -m scripts.validate_eval --doc-id url:pydantic-ai-docs
python -m scripts.validate_eval --doc-id url:orca-osdi22
python -m scripts.validate_eval --doc-id url:docker-docs
python -m scripts.validate_eval --doc-id url:redis-docs
python -m scripts.validate_eval --doc-id arxiv:2302.13971
python -m scripts.validate_eval --doc-id arxiv:2303.11366
python -m scripts.validate_eval --doc-id arxiv:2303.17580
python -m scripts.validate_eval --doc-id url:postgresql-docs
python -m scripts.validate_eval --doc-id arxiv:2303.18223
python -m scripts.validate_eval --doc-id arxiv:2304.03442
python -m scripts.validate_eval --doc-id arxiv:2305.16291
python -m scripts.validate_eval --doc-id arxiv:2310.06770
python -m scripts.validate_eval --doc-id arxiv:2310.08560
python -m scripts.validate_eval --doc-id url:use-the-index-luke
python -m scripts.validate_eval --doc-id url:paxos-simple
python -m scripts.validate_eval --doc-id url:dynamo-sosp07
python -m scripts.validate_eval --doc-id url:raft-consensus
python -m scripts.validate_eval --doc-id url:pacelc-abadi
python -m scripts.validate_eval --doc-id url:cap-gilbert-lynch
python -m scripts.validate_eval --doc-id url:mapreduce-osdi04
python -m scripts.validate_eval --doc-id url:spanner-osdi12
python -m scripts.validate_eval --doc-id url:grpc-docs
python -m scripts.validate_eval --doc-id url:sre-book
python -m scripts.validate_eval --doc-id url:kubernetes-docs
python -m scripts.validate_eval --doc-id url:kafka-docs
python -m scripts.validate_eval --doc-id url:websocket-docs
python -m scripts.validate_eval --doc-id url:owasp-top-ten
python -m scripts.validate_eval --doc-id url:prometheus-otel
python -m scripts.validate_eval --doc-id url:python-concurrency
python -m scripts.validate_eval --doc-id url:actions-pytest
```

Schema-only:

```bash
python -m scripts.validate_eval --doc-id arxiv:1706.03762 --skip-integrity
```

## Schema (eval_v1)

| Field | Notes |
|-------|--------|
| `schema_version` | Always `eval_v1` |
| `doc_id` / `title` | Must match `DocumentMeta` |
| `chunk_strategy_id` | Locked strategy for mapped `chunk_ids` (`agentic_v1_c1000_o0_std`) |
| `human_approved` | File-level gate; true only when every question is approved |
| `questions[]` | 8–15 cases |

### Chunk strategy lock / remap (Step 5)

Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Zephyr (`arxiv:2310.16944`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Self-Instruct (`arxiv:2212.10560`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), InstructGPT (`arxiv:2203.02155`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) / InstructGPT (0 carves) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), DSPy (`arxiv:2310.03714`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), AWQ (`arxiv:2306.00978`), ZeRO (`arxiv:1910.02054`), Chinchilla (`arxiv:2203.15556`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), DPO (`arxiv:2305.18290`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI/DPO) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), Redis docs (`url:redis-docs`), and Prometheus+OpenTelemetry docs (`url:prometheus-otel`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Chinchilla (`arxiv:2203.15556`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), DPO (`arxiv:2305.18290`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI/DPO) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and Python asyncio+threading (`url:python-concurrency`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Zephyr (`arxiv:2310.16944`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and Python asyncio+threading (`url:python-concurrency`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Self-Instruct (`arxiv:2212.10560`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and Python asyncio+threading (`url:python-concurrency`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), InstructGPT (`arxiv:2203.02155`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and Python asyncio+threading (`url:python-concurrency`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) / InstructGPT (0 carves) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), DSPy (`arxiv:2310.03714`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and Python asyncio+threading (`url:python-concurrency`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), DPO (`arxiv:2305.18290`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and Python asyncio+threading (`url:python-concurrency`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI/DPO) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and GitHub Actions + pytest (`url:actions-pytest`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Zephyr (`arxiv:2310.16944`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and GitHub Actions + pytest (`url:actions-pytest`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Self-Instruct (`arxiv:2212.10560`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and GitHub Actions + pytest (`url:actions-pytest`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), InstructGPT (`arxiv:2203.02155`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and GitHub Actions + pytest (`url:actions-pytest`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) / InstructGPT (0 carves) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), DSPy (`arxiv:2310.03714`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and GitHub Actions + pytest (`url:actions-pytest`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.
Project preference locks **`agentic_v1_c1000_o0_std`** (cheap alt `recursive_v1_c1000_o150_std`). Approved gold for Attention, BERT, LoRA, RAG (Lewis), GPTQ, ReAct, Mamba, QLoRA, GPT-3, Speculative Decoding, StreamingLLM, Universal Adversarial Attacks, Indirect Prompt Injection, SmoothQuant, LLM Privacy survey (`arxiv:2310.10383`), FlashAttention (`arxiv:2205.14135`), Medusa (`arxiv:2401.10774`), Jailbroken (`arxiv:2307.02483`), vLLM/PagedAttention (`arxiv:2309.06180`), ZeRO (`arxiv:1910.02054`), Scaling Laws (`arxiv:2001.08361`), HyDE (`arxiv:2212.10496`), Constitutional AI (`arxiv:2212.08073`), DPO (`arxiv:2305.18290`), Batch 3 URL docs (Pydantic / LangGraph / LangChain / Ragas / OpenAI API / Qdrant / FastAPI / HF Transformers / vLLM / httpx+tenacity / LangSmith), Orca OSDI22 (`url:orca-osdi22`), and Redis docs (`url:redis-docs`), and GitHub Actions + pytest (`url:actions-pytest`) is remapped onto that lock under `data/eval/locks/`. Rematch with `python -m scripts.remap_agentic_gold --doc-id …` after re-chunking (minimal quote rematch drops coverage ids when a natural chunk already full-matches); formal @k must upsert via `python -m scripts.index_doc --doc-id … --from-lock`. Coverage-heavier gold (BERT/LoRA/RAG/GPTQ/ReAct/QLoRA/Speculative Decoding/StreamingLLM/Universal Adversarial Attacks/Indirect Prompt Injection/SmoothQuant/FlashAttention/Medusa/PagedAttention/HyDE/Constitutional AI/DPO) depresses R@k/MRR vs Attention; GPT-3 / Jailbroken / LangChain / Ragas / OpenAI API / FastAPI / httpx+tenacity / LangSmith / Privacy survey / ZeRO (1 carve) needed little or no coverage carve — still compare within-doc, not 1:1 to the Attention ablation table.

Per question:

| Field | Notes |
|-------|--------|
| `question_id` | Stable id, e.g. `attn_q01` |
| `question` | Natural-language query |
| `answer_reference` | Short gold claims (for faithfulness / context recall later) |
| `relevant_anchors` | Prefer **page + section + quote**; also `chunk_ids` when mapped |
| `relevant_chunk_ids` | Flattened ids for @k harness (must equal union of anchor `chunk_ids`) |
| `question_type` | `factual` \| `definition` \| `method` \| `multi_hop_within_doc` |
| `difficulty` | `easy` \| `medium` \| `hard` |
| `human_approved` | `true` only after PDF verification |
| `approved_by` / `approved_at` | Required when approved |

Coverage target (from Phase 1 research): ~40% factual, ~20% definition, ~30% method, ≥1 multi-hop within the same paper.

## Anti-cheat / integrity (required for metrics)

`rag/eval/integrity.py` + `scripts/validate_eval.py` reject gold that would let retrieval metrics look good without real evidence:

1. **Non-empty gold** — every question must have ≥1 `chunk_id`; empty gold → undefined @k (blocked).
2. **Self-consistent ids** — `relevant_chunk_ids` must equal the union of anchor `chunk_ids` (no orphan / shadow ids).
3. **Index membership** — rebuild chunks from the PDF with `chunk_strategy_id`; every gold id must exist in that rebuilt index (invented `::c9999` fails).
4. **Quote ⊃ claimed chunks** — each anchor quote must appear **in full** (normalized) in at least one claimed chunk. Half-quote overlap is not enough (stops partially fabricated long quotes).
5. **Approved anchors** — `human_approved` questions require `page` + non-empty `quote` + `chunk_ids`.
6. **Multi-hop** — `multi_hop_within_doc` needs ≥2 distinct gold chunk ids (single-chunk “multi-hop” fails).

For the agentic lock, integrity prefers the tracked snapshot under `data/eval/locks/` so quote checks stay deterministic without re-calling the chat model. Remap with `python -m scripts.remap_agentic_gold` after re-chunking. Formal approved-gold @k must index that snapshot (`python -m scripts.index_doc --from-lock`) so coverage chunk ids exist in Qdrant.

Unit coverage: `tests/eval/test_integrity.py` (invented id, empty gold, bad quote, single-chunk multi-hop, strategy_id parse).

Step 4 harness should also refuse empty gold and unapproved drafts (unless `--allow-draft`). Integrity here is the Step 3 gate so bad gold never becomes a metrics baseline. Do not default to `--skip-integrity`.

## Approval workflow

1. Draft JSON with `human_approved: false`.
2. Manually verify each answer + quote against the PDF; fix wrong pages / chunks.
3. Run `python -m scripts.validate_eval --doc-id …` (integrity must pass).
4. Set each question (and the file) to `human_approved: true` with `approved_by` + `approved_at`.
5. Step 4 metrics gate uses approved questions only.

## Step 4 harness

```bash
# Approved-only (default metrics gate)
python -m scripts.run_eval --doc-id arxiv:1706.03762

# Dry-run on drafts
python -m scripts.run_eval --doc-id arxiv:1706.03762 --allow-draft
```

Requires `OPENAI_API_KEY`, indexed Qdrant points, and `pip install -e ".[eval]"` for RAGAS. Run JSON → `data/runs/<slug>/`.
