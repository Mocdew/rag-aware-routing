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
    Q -->|"--router cascade"| CC["CHEAP answer"]
    R --> CC
    CC --> K{"Answer check\n(no LLM call)"}
    K -->|"Below threshold: next tier up"| CC2["MID, then TOP"]
    CC2 --> K
    K -->|Confident, or TOP reached| L
    C & M & T --> L["JSONL Cost & Latency Logger\n(logs/cost_log.jsonl)"]
```

The routers pick one tier before generation. The cascade picks after it: it answers with `CHEAP`, checks the answer against the retrieved text, and moves up a tier while confidence is below the threshold.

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

### 4. Benchmark and learned routers (Week 2)
```bash
uv run rag-router build-dataset        # compile corpus + 467 queries (offline)
uv run rag-router label --limit 30     # pilot: answer with all 3 tiers, score, assign oracle tiers
uv run rag-router label --wait         # label everything, waiting whenever the daily quota runs out
uv run rag-router train                # train routers v2 and v3 on the training split
uv run rag-router evaluate             # compare 7 policies on the held-out split (0 API calls)
uv run rag-router query "What is the Pro plan rate limit?" --router v3
```
**Faster labeling (optional).** The `TOP` model answers and judges, so its daily quota is the bottleneck. Set `CEREBRAS_API_KEY` in `.env` and `label` splits that work between Groq and Cerebras, which hosts the same `gpt-oss-120b`. If one runs out, the other carries on. Costs still use the reference prices, and `completions.jsonl` records which host wrote each answer. Hosts can differ slightly, and latencies aren't comparable between them.

Add `--dry-run` to `label`, `train` and `evaluate` to run the whole flow offline with simulated answers. Simulated outputs are stored separately and marked as such.

### 5. Cascade and cost-quality frontier (Week 3)
```bash
uv run rag-router query "What is the Pro plan rate limit?" --router cascade --threshold 0.7
uv run rag-router frontier --dry-run          # offline, simulated answers
uv run rag-router frontier --cost-weight 0.3  # replay cached answers (0 API calls)
```
The real `frontier` run needs labeled queries and trained routers from step 4. It writes `frontier.json`, `frontier.md` and `frontier.svg` to `data/benchmark/results/`. Dry runs write `frontier-dry-run.*`, which git ignores.

### 6. Launch the Benchmark UI & Live Gateway Playground
```bash
# Terminal 1 — Start the local FastAPI gateway (http://127.0.0.1:8000)
uv run rag-router serve

# Terminal 2 — Start the Next.js UI (http://localhost:3000)
cd web
npm install
npm run dev
```
Benchmark results on the site come only from `data/benchmark/results/report.json`, written by `rag-router evaluate`, and from `frontier.json` and `frontier.svg` in the same folder, written by `rag-router frontier`. Until those files exist the site says there are no results; simulated reports are rejected.

### 7. Use the gateway API
With the gateway from step 6 running:
```bash
curl -s http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the Pro plan rate limit?", "router": "v3", "top_k": 8, "dry_run": true}'
```

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/query` | Retrieve, route and answer one question |
| `POST /api/compare` | Answer with all three tiers |
| `POST /api/retrieve` | Retrieved text and signals only, no LLM call |
| `GET /api/routers` | Which routers work on this server, and why not if one doesn't |
| `GET /api/health`, `/api/tiers`, `/api/logs` | Status, model prices and recent costs |

- **Routers:** `rag-heuristic` (default), `query-only`, `fixed` (with `tier`), `v1`, `v2`, `v3` and `cascade` (with `cascade_threshold`).
- **Dry run:** without `dry_run`, the gateway makes live calls if it has a key and LiteLLM installed, and simulates answers otherwise.
- **`v3`:** it was trained on `fastembed` scores with `top_k` 8. With other settings the response includes a warning.
- **Errors:** invalid or misspelled fields return 422, a missing key 400, a used-up quota or rate limit 429, a failed model call 502, and an unavailable router 503.

Interactive docs are at `/docs`. The API has no login or rate limit, so read the [deployment guide](docs/deployment.md) before putting a key on a public server.

### 8. Run in Docker
```bash
docker build -t rag-router .
docker run --rm -p 8000:8000 rag-router
```
This should serve the API and the site at http://localhost:8000 with simulated answers. The image has not been run end to end yet. The [deployment guide](docs/deployment.md) covers live keys and hosting.

### 9. Run tests & linter
```bash
uv run pytest
uv run ruff check .
```

## Benchmark

| Bucket | Queries | Contents |
| :--- | ---: | :--- |
| Easy | 108 | 30 chitchat, 78 single-fact lookups |
| Medium | 126 | Single-document conditions, numbers and exceptions |
| Hard | 233 | 88 multi-document, 59 calculation, 56 HotpotQA, 30 unanswerable |

- **Corpus:** 34 fictional NexusCloud documents plus every gold and distractor passage from the 56 HotpotQA items (585 documents in total). The NexusCloud documents, questions and reference answers were written by an AI assistant.
- **Harder additions:** 80 of the hard questions (40 multi-document, 40 calculation) were added after the first 107 labels, where no question had needed `TOP`. They are reported separately as `nexus-hard`, so overall figures are not comparable with the original 387 questions.
- **Split:** 70/30, stratified by query kind. Single-document questions about the same passage, and multi-document questions about the same set of documents, stay on one side.
- **Scoring:** rules settle clear cases (required facts and figures, yes/no answers, clean abstentions). One blind `TOP`-tier judge call scores the remaining answers to a query together. Quality is the lower of correctness and faithfulness, minus 0.1 for a missing citation; 0.8 or more passes.
- **Oracle tier:** the cheapest passing tier. If none pass, the highest-scoring tier, with ties going to the cheaper one.
- **Resuming:** answers and judgments are cached in `data/benchmark/runs/live/` as they arrive, so rerunning `label` never pays twice for the same prompt.

### Prototype results

The [benchmark write-up](docs/benchmark.md) explains these results in full.

35 held-out test queries, from [report.md](data/benchmark/results/report.md):

| Policy | Pass rate (95% CI) | Cost / query | Savings vs `TOP` |
| :--- | ---: | ---: | ---: |
| Always `CHEAP` | 77.1% (63%-91%) | $0.000195 | 92.0% |
| Always `MID` | 82.9% (69%-94%) | $0.000603 | 75.4% |
| Always `TOP` | 77.1% (63%-91%) | $0.002457 | 0.0% |
| Router `v1` (rules) | 77.1% (63%-89%) | $0.000730 | 70.3% |
| Router `v2` (query only) | 80.0% (66%-91%) | $0.000474 | 80.7% |
| Router `v3` (RAG-aware) | 80.0% (66%-91%) | $0.000459 | 81.3% |
| Oracle (perfect routing) | 91.4% (80%-100%) | $0.000274 | 88.8% |

- `v2` and `v3` matched or beat `TOP`'s pass rate at about a fifth of its cost, but so did always using `CHEAP` or `MID`.
- Retrieval features showed no clear benefit: `v3` and `v2` passed equally often, and the cost gap is not statistically clear.
- No labeled query passed only on `TOP`.
- No router clearly beats always using `MID`: with 35 test queries, the gap could go either way.

A review of the failed answers found problems that affect these numbers. They are not fixed yet:
- **Retrieval misses needed text.** All three tiers failed 9 of the 111 queries, and in 7 of those the needed passage was not retrieved. Long paragraphs are cut by character count, sometimes mid-word (`X-RateLimit-Reset` became `Limit-Reset`).
- **Small talk is scored harshly.** The answer prompt allows only retrieved context, so greetings can get a stiff reply that counts as a failure. This hurts `TOP` most.
- **At least two queries are scored wrongly.** `single-doc-e4498347` expects an SLA credit without the volume discount, and `hotpot-34353827` rejects a correct answer because it opens with "Yes".

### Routers

| Router | Inputs | Method |
| :--- | :--- | :--- |
| `v1` | Query text | Hand-written complexity rules |
| `v2` | Query text | TF-IDF + length and syntax signals, logistic regression |
| `v3` | Query text + 13 retrieval features | v2's probabilities + lexical + retrieval signals; model family chosen by cross-validation |

`v2` and `v3` pick the cheapest tier whose estimated probability of being sufficient reaches a threshold tuned on the training split. `evaluate` writes `data/benchmark/results/report.md` with confidence intervals, per-source results, the feature ablation and permutation importance.

### Known limits
- **Results use a small prototype sample.** Labeling stopped on purpose at 111 of 467 queries (76 train, 35 test), including only 4 `nexus-hard` ones. Run `rag-router label --wait` to label more.
- The judge is the `TOP` model, so it also grades its own answers. Answers are anonymized and shuffled, but spot-check `judgments.jsonl` before citing results.
- Only 35 test queries are labeled, so small differences between routers may not be statistically clear. The report says when v3 vs v2 is inconclusive.
- Costs use the reference prices above and exclude judging.
- `v3` learns from retrieval scores on the benchmark index. Retrain it before relying on it with a different corpus or embedding backend.

## Cascade and Frontier (Week 3)

On the 111-query prototype sample, the tuned cascade never escalates: its best training threshold (0.15) sends everything to `CHEAP`, and higher thresholds cost more without passing more test queries.

**Cascade.** `CHEAP` answers first. A checker gives the answer a confidence from 0 to 1, and the next tier is tried while that is below the threshold. The `TOP` answer is always kept. The checker is deterministic and makes no LLM call. It looks at:
- whether the answer was cut off or abstained
- its citations
- whether its numbers and wording are supported by the retrieved text

**Frontier.** `rag-router frontier` replays cached answers through five strategies: fixed tiers, `v1`, `v2`, `v3` and the cascade. The Pareto frontier compares only fixed strategies and thresholds chosen on the training split: a point is on it when no other is at least as good and as cheap, and better on one of the two.

**Thresholds.** The cascade threshold is tuned on the training split, and `v2` and `v3` keep the thresholds they were trained with. The sweep curves on the test split only describe the trade-off; no threshold is chosen from them.

### Known limits
- **The checker is barely tested so far.** On 50 cached training answers it spotted cut-off answers, but told good complete answers from bad ones no better than chance (AUC 0.52, 41 answers). It did not help on the 35 labeled test queries either.
- The checker catches unsupported claims, not wrong reasoning from supported text.
- An abstention can be right or wrong, and the checker can't tell for certain without a reference answer.
- Cascade cost is the sum of all attempts, so it can exceed always using `TOP`. Savings can be negative.
- Latency adds up too: an escalated query waits for every attempt in turn.

## Dataset license

HotpotQA (Yang et al., 2018) is licensed under CC BY-SA 4.0; the subset in `data/benchmark/` remains under that license.

## 4-Week Roadmap
- [x] **Week 1 — Foundation:** Repo structure, FAISS RAG pipeline, retrieval-quality feature extraction, 3-tier LiteLLM/Groq gateway, JSONL cost logger, CLI, and unit tests.
- [x] **Week 2 — Dataset & Learned Routers (prototype, 111 of 467 queries labeled):** 300–500 query benchmark (easy / single-doc / multi-hop HotpotQA + synthetic corpus queries), oracle tier labeling via LLM judge, Router v1 (rules), Router v2 (TF-IDF/embeddings + Logistic Regression), Router v3 (RAG-aware classifier).
- [x] **Week 3 — 3-Tier Cascade & Cost-Quality Frontier (prototype results):** Confidence/faithfulness checker for `cheap -> mid -> top` escalation, threshold sweep across 5 strategies, and Pareto cost-vs-quality frontier chart.
- [ ] **Week 4 — Ship (container test and hosting left):** FastAPI gateway endpoint for every router and the cascade, Dockerfile, [deployment guide](docs/deployment.md), and [benchmark write-up](docs/benchmark.md). The site runs on Vercel. The container image has not been run or deployed yet.

## License

Released under the [MIT License](LICENSE).
