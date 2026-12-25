# Cost-Aware LLM Routing for RAG

A retrieve-first LLM gateway that routes each RAG query to the **cheapest model tier capable of answering it accurately**, combining query signals with **retrieval-quality features** (top-$k$ cosine similarity, score margins, softmax score entropy, and multi-document dispersion).

## Architecture Overview

```mermaid
flowchart LR
    Q["User Query"] --> R["RAG Retriever (FAISS + Local FastEmbed)"]
    R --> F["Retrieval Feature Extractor\n(top1_score, gap_1_2, score_entropy, doc_dispersion)"]
    Q --> RT["Tier Router\n(Fixed / Rules / ML / RAG-Aware)"]
    F --> RT
    RT -->|Easy / High-Confidence Single-Doc| C["CHEAP Tier\nGroq GPT-OSS-20B"]
    RT -->|Moderate Lookup| M["MID Tier\nGroq Qwen3.8-27B"]
    RT -->|Low Sim / Multi-Doc Synthesis| T["TOP Tier\nGroq GPT-OSS-120B"]
    C & M & T --> L["JSONL Cost & Latency Logger\n(logs/cost_log.jsonl)"]
```

## Model Tiers (via LiteLLM + Groq Free Tier)

All three tiers sit behind a single `TieredGateway.generate(prompt, tier=...)` interface powered by [LiteLLM](https://docs.litellm.ai/) and a free `GROQ_API_KEY` from [console.groq.com](https://console.groq.com/keys) (reference token prices are still tracked to quantify routing cost savings vs. `Always-TOP`):

| Tier | Default Model Slug | Ref Input ($ / 1M) | Ref Output ($ / 1M) | Target Workload |
| :--- | :--- | ---: | ---: | :--- |
| **CHEAP** | `groq/openai/gpt-oss-20b` | `$0.080` | `$0.300` | Greetings, FAQs, sharp single-chunk lookups |
| **MID** | `groq/qwen/qwen3.8-27b` | `$0.300` | `$1.000` | Standard single-document synthesis |
| **TOP** | `groq/openai/gpt-oss-120b` | `$1.000` | `$4.000` | Multi-document reasoning & weak/ambiguous retrieval |

## RAG-Aware Routing Signals (`RetrievalFeatures`)

Unlike query-only routers, `RAGPipeline.retrieve()` extracts 13 pre-generation features before choosing an LLM:
- **Grounding confidence:** `top1_score`, `min_topk_score`, `mean_topk_score`, `std_topk_score`
- **Peak sharpness:** `score_gap_1_2` ($s_1 - s_2$), `score_gap_1_k` ($s_1 - s_k$), temperature-scaled `score_entropy`
- **Multi-document dispersion:** `unique_doc_count`, `doc_dispersion` ($\text{unique\_docs} / k$), normalized `doc_entropy`
- **Scale signals:** `query_char_len`, `query_word_count`, `context_token_estimate`

## Quickstart

### 1. Install & configure Groq free API key
```bash
uv sync --extra dev
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_... (free from https://console.groq.com/keys)
```

### 2. Inspect configured tiers, verify live Groq models & ingest corpus
```bash
uv run rag-router tiers
uv run rag-router groq-models
uv run rag-router ingest
```
*(By default `ingest` uses 100% free local ONNX `BAAI/bge-small-en-v1.5` embeddings via FastEmbed; pass `--backend tfidf` for zero-download offline runs.)*

### 3. Send any query to any tier & inspect cost logs
```bash
# Offline dry-run across all 3 tiers (no API key required)
uv run rag-router compare-tiers "What is the Pro plan rate limit and burst cap?" --dry-run

# Live Groq call to a specific tier
uv run rag-router query "What is the Pro plan rate limit and burst cap?" --tier cheap

# Preview RAG-aware heuristic routing on a multi-document question
uv run rag-router query "During a regional outage on a strict-residency Enterprise workspace, how do webhook retry timers interact with SLA credit claims?" --router heuristic --dry-run

# View aggregated reference spend & counterfactual savings vs Always-TOP
uv run rag-router stats
```

### 4. Launch the Benchmark UI & Live Gateway Playground
```bash
# Terminal 1 — Start the local FastAPI gateway (http://127.0.0.1:8000)
uv run rag-router serve

# Terminal 2 — Start the Next.js UI (http://localhost:3000)
cd web
npm install
npm run dev
```
Benchmark results on the site come only from `data/benchmark/results/report.json`, written by `rag-router evaluate` (Week 2). Until that file exists the site says there are no results; simulated reports are rejected.

### 5. Run tests & linter
```bash
uv run pytest
uv run ruff check .
```

## 4-Week Roadmap
- [x] **Week 1 — Foundation:** Repo structure, FAISS RAG pipeline, retrieval-quality feature extraction, 3-tier LiteLLM/Groq gateway, JSONL cost logger, CLI, and unit tests.
- [ ] **Week 2 — Dataset & Learned Routers:** 300–500 query benchmark (easy / single-doc / multi-hop HotpotQA + synthetic corpus queries), oracle tier labeling via LLM judge, Router v1 (rules), Router v2 (TF-IDF/embeddings + Logistic Regression), Router v3 (RAG-aware classifier).
- [ ] **Week 3 — 3-Tier Cascade & Cost-Quality Frontier:** Confidence/faithfulness checker for `cheap -> mid -> top` escalation, threshold sweep across 5 strategies, and Pareto cost-vs-quality frontier chart.
- [ ] **Week 4 — Ship:** FastAPI gateway endpoint, Dockerfile, deployment, and benchmark write-up.

## License

Released under the [MIT License](LICENSE).
