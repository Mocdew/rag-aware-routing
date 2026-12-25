# Cost-Aware LLM Routing for RAG

A retrieve-first LLM gateway that routes each RAG query to the **cheapest model tier capable of answering it accurately**, combining query signals with **retrieval-quality features** (top-$k$ cosine similarity, score margins, softmax score entropy, and multi-document dispersion).

## Architecture Overview

```mermaid
flowchart LR
    Q["User Query"] --> R["RAG Retriever (FAISS + Embeddings)"]
    R --> F["Retrieval Feature Extractor\n(top1_score, gap_1_2, score_entropy, doc_dispersion)"]
    Q --> RT["Tier Router\n(Fixed / Rules / ML / RAG-Aware)"]
    F --> RT
    RT -->|Easy / High-Confidence Single-Doc| C["CHEAP Tier\nQwen3.5-9B (or local Qwen3-4B)"]
    RT -->|Moderate Lookup| M["MID Tier\nClaude Haiku 5.5"]
    RT -->|Low Sim / Multi-Doc Synthesis| T["TOP Tier\nClaude Sonnet 5.6"]
    C & M & T --> L["JSONL Cost & Latency Logger\n(logs/cost_log.jsonl)"]
```

## Model Tiers (via LiteLLM + OpenRouter)

All three tiers sit behind a single `TieredGateway.generate(prompt, tier=...)` interface powered by [LiteLLM](https://docs.litellm.ai/) and a single `OPENROUTER_API_KEY`:

| Tier | Default Model Slug | Input ($ / 1M) | Output ($ / 1M) | Target Workload |
| :--- | :--- | ---: | ---: | :--- |
| **CHEAP** | `openrouter/qwen/qwen3.5-9b` *(or `ollama/qwen3:4b`)* | `$0.085` | `$0.125` | Greetings, FAQs, sharp single-chunk lookups |
| **MID** | `openrouter/anthropic/claude-haiku-5.5` | `$0.100` | `$0.500` | Standard single-document synthesis |
| **TOP** | `openrouter/anthropic/claude-sonnet-5.6` | `$2.000` | `$10.000` | Multi-document reasoning & weak/ambiguous retrieval |

## RAG-Aware Routing Signals (`RetrievalFeatures`)

Unlike query-only routers, `RAGPipeline.retrieve()` extracts 13 pre-generation features before choosing an LLM:
- **Grounding confidence:** `top1_score`, `min_topk_score`, `mean_topk_score`, `std_topk_score`
- **Peak sharpness:** `score_gap_1_2` ($s_1 - s_2$), `score_gap_1_k` ($s_1 - s_k$), temperature-scaled `score_entropy`
- **Multi-document dispersion:** `unique_doc_count`, `doc_dispersion` ($\text{unique\_docs} / k$), normalized `doc_entropy`
- **Scale signals:** `query_char_len`, `query_word_count`, `context_token_estimate`

## Quickstart (Week 1 Foundation)

### 1. Install & configure
```bash
uv sync --extra dev
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-v1-...
```

### 2. Inspect configured tiers & ingest the corpus
```bash
uv run rag-router tiers
uv run rag-router ingest
```
*(By default `ingest` uses local ONNX `BAAI/bge-small-en-v1.5` embeddings via FastEmbed; pass `--backend tfidf` for zero-download offline runs or `--backend openrouter` for hosted embeddings.)*

### 3. Send any query to any tier & inspect cost logs
```bash
# Offline dry-run across all 3 tiers (no API key required)
uv run rag-router compare-tiers "What is the Pro plan rate limit and burst cap?" --dry-run

# Live OpenRouter call to a specific tier
uv run rag-router query "What is the Pro plan rate limit and burst cap?" --tier cheap

# Preview RAG-aware heuristic routing on a multi-document question
uv run rag-router query "During a regional outage on a strict-residency Enterprise workspace, how do webhook retry timers interact with SLA credit claims?" --router heuristic --dry-run

# View aggregated spend & counterfactual savings vs Always-TOP
uv run rag-router stats
```

### 4. Run tests & linter
```bash
uv run pytest
uv run ruff check .
```

## 4-Week Roadmap
- [x] **Week 1 — Foundation:** Repo structure, FAISS RAG pipeline, retrieval-quality feature extraction, 3-tier LiteLLM/OpenRouter gateway, JSONL cost logger, CLI, and unit tests.
- [ ] **Week 2 — Dataset & Learned Routers:** 300–500 query benchmark (easy / single-doc / multi-hop HotpotQA + synthetic corpus queries), oracle tier labeling via LLM judge, Router v1 (rules), Router v2 (TF-IDF/embeddings + Logistic Regression), Router v3 (RAG-aware classifier).
- [ ] **Week 3 — 3-Tier Cascade & Cost-Quality Frontier:** Confidence/faithfulness checker for `cheap -> mid -> top` escalation, threshold sweep across 5 strategies, and Pareto cost-vs-quality frontier chart.
- [ ] **Week 4 — Ship:** FastAPI gateway endpoint, Dockerfile, deployment, and benchmark write-up.
