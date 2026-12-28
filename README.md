# RAG-Aware LLM Routing

A gateway for retrieval-augmented generation (RAG) that retrieves first, then decides which of three models should answer. The aim is to pay for an expensive model only when a question needs one.

It includes several routers, a FastAPI service, a web playground, and a benchmark that tests whether routing is worth it.

**Result so far: no router clearly beats sending every question to the mid-priced model.** That comes from a small prototype sample of 35 test questions. See [Results](#results).

## How it works

```mermaid
flowchart LR
    Q["Question"] --> R["Retrieve text<br/>(FAISS)"]
    R --> F["Measure retrieval quality<br/>(13 signals)"]
    F --> RT{"Router"}
    RT --> C["CHEAP"]
    RT --> M["MID"]
    RT --> T["TOP"]
    C & M & T --> A["Answer + cost log"]
```

A router picks one tier before any model is called. The **cascade** works differently: it answers with `CHEAP`, checks that answer against the retrieved text, and moves up a tier while its confidence is too low.

| Tier | Default model | Input, $ per 1M tokens | Output, $ per 1M tokens |
| :--- | :--- | ---: | ---: |
| `CHEAP` | `groq/openai/gpt-oss-20b` | $0.08 | $0.30 |
| `MID` | `groq/qwen/qwen3.8-27b` | $0.30 | $1.00 |
| `TOP` | `groq/openai/gpt-oss-120b` | $1.00 | $4.00 |

Models are called through [LiteLLM](https://docs.litellm.ai/). The prices are reference values used to compare strategies, not a bill. You can change models and prices in `.env`.

## Quickstart

You need Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). These commands run offline after the install, with simulated answers and no API key:

```bash
uv sync --extra dev
uv run rag-router ingest --backend tfidf
uv run rag-router query "What is the Pro plan rate limit?" --router heuristic --backend tfidf --dry-run
```

### Get live answers

1. Copy the settings file: `cp .env.example .env`
2. Create a free key in the [Groq console](https://console.groq.com/keys) and set `GROQ_API_KEY` in `.env`.
3. Build the default index and ask a question:

```bash
uv run rag-router ingest
uv run rag-router query "What is the Pro plan rate limit?" --router heuristic
```

The default index uses `BAAI/bge-small-en-v1.5` embeddings. They run locally through FastEmbed, which downloads the model on first use.

### Run the playground

Start the API in one terminal:

```bash
uv run rag-router serve
```

Start the site in another. This needs Node.js:

```bash
cd web && npm install && npm run dev
```

Open http://localhost:3000. The API runs at http://127.0.0.1:8000.

## Routers

| CLI `--router` | API `router` | How it chooses |
| :--- | :--- | :--- |
| `fixed` (CLI default) | `fixed` | Always the tier you name with `tier` |
| `query-only` | `query-only` | Simple rules that ignore retrieval |
| `heuristic` | `rag-heuristic` (API default) | Hand-written rules over the retrieval signals |
| `v1` | `v1` | Hand-written rules over the question text |
| `v2` | `v2` | Classifier trained on the question text |
| `v3` | `v3` | Classifier trained on v2's predictions, the question text and the retrieval signals |
| `cascade` | `cascade` | Starts with `CHEAP` and moves up when the answer check has low confidence |

`v2` and `v3` pick the cheapest tier whose estimated chance of being good enough reaches a threshold tuned on the training questions. Trained copies are in `data/models/`.

**Retrieval signals.** The 13 signals cover how well the best passages match (`top1_score`, `mean_topk_score`), how far the first stands out (`score_gap_1_2`, `score_entropy`), how many documents they come from (`unique_doc_count`, `doc_dispersion`), and the size of the question and context. The full list is `RetrievalFeatures` in [schemas.py](src/rag_router/schemas.py).

**Using your own documents.** `v3` learned from scores on the v1 benchmark index, with FastEmbed and 8 retrieved chunks. Text splitting and embedding have changed since, which shifts those scores. Retrain it before relying on it with other documents or embeddings.

**Cascade check.** The check makes no model call. It looks for cut-off answers, abstentions, missing or invented citations, and numbers or wording that the retrieved text does not support. It cannot catch wrong reasoning from supported text.

## CLI

Run `uv run rag-router <command> --help` for all options.

| Command | Purpose |
| :--- | :--- |
| `tiers` | Show the configured models and prices |
| `groq-models` | Check which models your Groq key can use |
| `ingest` | Build the search index |
| `query` | Answer one question with a tier or router |
| `compare-tiers` | Answer one question with all three tiers |
| `stats` | Summarize logged cost and savings against always using `TOP` |
| `serve` | Run the API |
| `build-dataset`, `retrieval`, `label`, `train`, `evaluate`, `frontier` | Run the [benchmark](#run-the-benchmark) |

## API

With `rag-router serve` running:

```bash
curl -s http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the Pro plan rate limit?", "router": "v3", "top_k": 8, "dry_run": true}'
```

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/query` | Retrieve, route and answer one question |
| `POST /api/compare` | Answer with all three tiers |
| `POST /api/retrieve` | Return the retrieved text and signals, with no model call |
| `GET /api/routers` | List the routers and whether each works on this server |
| `GET /api/health` | Server status |
| `GET /api/tiers` | Models and prices |
| `GET /api/logs` | Recent queries and costs |

- **Dry run:** if you leave out `dry_run`, the server makes live calls when it has a key for the models. Otherwise it simulates answers.
- **Errors:** 400 for a missing key, 422 for invalid or misspelled fields, 429 for a rate limit or used-up quota, 502 for a failed model call, and 503 for an unavailable router or missing live-call support.
- **Interactive docs:** http://127.0.0.1:8000/docs

> [!WARNING]
> The API has no login. By default it also has no rate limit, and `/api/logs` shows recorded queries to anyone. Read the [deployment guide](docs/deployment.md) before putting a key on a public server.

## Results

35 held-out test questions, scored on saved answers:

| Strategy | Pass rate (95% CI) | Cost per question | Savings vs `TOP` |
| :--- | ---: | ---: | ---: |
| Always `CHEAP` | 77.1% (63%–91%) | $0.000195 | 92.0% |
| Always `MID` | **82.9%** (69%–94%) | $0.000603 | 75.4% |
| Always `TOP` | 77.1% (63%–91%) | $0.002457 | 0.0% |
| Router `v1` | 77.1% (63%–89%) | $0.000730 | 70.3% |
| Router `v2` | 80.0% (66%–91%) | $0.000474 | 80.7% |
| Router `v3` | 80.0% (66%–91%) | $0.000459 | 81.3% |
| Cascade, tuned | 77.1% (63%–91%) | $0.000195 | 92.0% |
| Perfect routing, with hindsight | 91.4% (80%–100%) | $0.000274 | 88.8% |

- **The gaps may be noise.** One question is worth about 2.9 points, and the intervals overlap heavily.
- **Retrieval signals showed no clear benefit.** `v3` and `v2` passed equally often, and their small cost gap is not statistically clear.
- **The tuned cascade never moves up a tier,** so it matches always using `CHEAP`. Its answer check told good complete answers from bad ones no better than chance (AUC 0.52 on 41 training answers).
- **No labeled question passed only on `TOP`.**

Known retrieval and scoring problems also affect these numbers, and the `TOP` model judged its own answers. The [benchmark write-up](docs/benchmark.md) covers the method, the limits and what would make the result stronger.

## Run the benchmark

The saved answers, scores and trained routers are in the repository, so you can recompute the results without a key. Both commands **overwrite** the files in `data/benchmark/results/`:

```bash
uv run rag-router evaluate
uv run rag-router frontier
```

A second run, v2, fixes known problems in the first but has not been labeled yet. To label it, set `GROQ_API_KEY` and `JUDGE_MODEL`, then run the full sequence:

```bash
uv run rag-router build-dataset   # compile the documents and 467 questions
uv run rag-router label --wait    # answer and score, pausing when the daily quota runs out
uv run rag-router train --run v2     # train routers v2 and v3
uv run rag-router evaluate --run v2  # compare strategies on the test questions
uv run rag-router frontier --run v2  # tune the cascade and chart cost against quality
```

- **Try it first:** `label`, `train`, `evaluate` and `frontier` accept `--dry-run`, which simulates answers and stores them separately.
- **Resuming:** answers and scores are saved as they arrive, so rerunning `label` does not repeat finished calls.
- **Published run:** `label` writes only to `data/benchmark/runs/v2/`. Without `--run v2`, the other commands use the published v1 run.
- **Judge:** choose a `JUDGE_MODEL` that is not one of the three tiers, so that no model grades its own answers.
- **Verdict:** `frontier` compares each strategy with always `CHEAP` and always `MID`, using a [rule set before labeling](docs/benchmark.md#how-v2-will-be-judged).
- **Quota:** labeling everything takes about 5 days on Groq's free plan. See the [estimate](docs/benchmark.md#the-second-run-v2). Set `CEREBRAS_API_KEY` to share `TOP` work with Cerebras, which hosts the same model.

### Dataset

| Difficulty | Questions | Contents |
| :--- | ---: | :--- |
| Easy | 108 | 30 small talk, 78 single-fact lookups |
| Medium | 126 | Conditions, numbers and exceptions within one document |
| Hard | 233 | 88 multi-document, 59 calculation, 56 HotpotQA, 30 unanswerable |

So far 111 of the 467 questions are labeled: 76 for training and 35 for testing. Most questions are about NexusCloud, a fictional company. An AI assistant wrote its documents, questions and reference answers.

- **Split:** 70/30 by question type. Questions that share a source passage or set of documents stay on the same side.
- **Passing:** quality is the lower of correctness and faithfulness, minus 0.1 for a missing citation. An answer passes at 0.8 or more.
- **Target tier:** the cheapest tier that passes. If none do, the highest-scoring one, with ties going to the cheaper tier.

## Deployment

The site and API run on Vercel, where answers are simulated unless a Groq key is set. A [Dockerfile](Dockerfile) packages the site and the full API on one port:

```bash
docker build -t rag-router .
docker run --rm -p 8000:8000 rag-router
```

CI builds the container on `linux/amd64`, starts it, and checks the health endpoint, the Numbers page and one simulated answer. **It has not been deployed or tested with live model calls yet.** The [deployment guide](docs/deployment.md) covers live keys, environment variables, hosting and what was tested.

## Development

```bash
uv run pytest
uv run ruff check .
```

| Path | Contents |
| :--- | :--- |
| `src/rag_router/` | Gateway, API and CLI |
| `src/rag_router/rag/` | Chunking, embeddings, search and retrieval signals |
| `src/rag_router/routers/`, `cascade/` | Routers and the answer check |
| `src/rag_router/dataset/`, `labeling/`, `eval/` | Benchmark questions, scoring and reports |
| `data/` | Sample documents, trained routers, and benchmark data and results |
| `web/` | Next.js site and playground |
| `api/` | Vercel entry point |
| `docs/` | Benchmark write-up and deployment guide |

## License

The code is released under the [MIT License](LICENSE). The HotpotQA subset in `data/benchmark/` (Yang et al., 2018) stays under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
