# Benchmark: does routing RAG questions to cheaper models pay off?

## Short answer

**On this small sample, no router clearly beat sending every question to the mid-priced model.**

- The two learned routers cost about 81% less than always using the top model, and passed 80.0% of test questions against its 77.1%.
- Always using the mid model saved about 75% and passed 82.9%.
- Always using the cheap model saved about 92% and passed 77.1%, the same as the top model.

These gaps may be noise. The test set has 35 questions, so **one question is worth about 2.9 points**.

The project's main idea is that retrieval signals, such as how closely the retrieved text matches the question, help choose a model. This benchmark does not demonstrate that. It does not disprove it either.

## What was tested

In retrieval-augmented generation (RAG), a system finds relevant text and gives it to a language model to answer from. This project adds a router, which picks one of three models for each question:

| Tier | Model | Input, $ per 1M tokens | Output, $ per 1M tokens |
| :--- | :--- | ---: | ---: |
| Cheap | `gpt-oss-20b` | $0.08 | $0.30 |
| Mid | `qwen3.8-27b` | $0.30 | $1.00 |
| Top | `gpt-oss-120b` | $1.00 | $4.00 |

**Questions.** The full dataset has 467 questions, from small talk to calculations and questions that span several documents. Most are about a fictional company, NexusCloud. An AI assistant wrote those documents, questions and reference answers. Another 56 questions come from HotpotQA, a public dataset.

**Sample.** This is a prototype. Labeling was stopped on purpose at 111 questions: 76 for training and 35 for testing.

**Scoring.** All three models answered every labeled question from the same retrieved text. Fixed rules scored the clear cases. The top model judged the rest without being told which model wrote each answer. Quality is the lower of correctness and faithfulness to the retrieved text, with a small deduction for a missing citation. An answer passes at 0.8 or more.

**Strategies.** Each one was replayed over the same saved answers:

- **Always cheap, mid or top:** no routing.
- **Router v1:** hand-written rules based on the question text.
- **Router v2:** a model trained on the question text only.
- **Router v3:** v2's predictions plus 13 retrieval features.
- **Cascade:** starts with the cheap model and moves up a tier when an automatic check has low confidence in the answer.
- **Perfect routing (the oracle):** picks the cheapest passing model with hindsight. It is a ceiling, not something you can deploy.

## Results

| Strategy | Pass rate | 95% confidence interval | Cost per question | Savings vs always top |
| :--- | ---: | ---: | ---: | ---: |
| Always cheap | 77.1% | 63% to 91% | $0.000195 | 92.0% |
| Always mid | 82.9% | 69% to 94% | $0.000603 | 75.4% |
| Always top | 77.1% | 63% to 91% | $0.002457 | 0.0% |
| Router v1 | 77.1% | 63% to 89% | $0.000730 | 70.3% |
| Router v2 | 80.0% | 66% to 91% | $0.000474 | 80.7% |
| Router v3 | 80.0% | 66% to 91% | $0.000459 | 81.3% |
| Cascade (threshold 0.15) | 77.1% | 63% to 91% | $0.000195 | 92.0% |
| Perfect routing | 91.4% | 80% to 100% | $0.000274 | 88.8% |

The intervals overlap heavily. Always mid passed 29 of 35, v2 and v3 passed 28, and always cheap and always top passed 27.

Costs use the reference prices above. They are not a bill, and they exclude the cost of judging.

## What it means

**The expensive model did not earn its price here.** Of all 111 labeled questions, none passed only on the top model. That may reflect the questions, retrieval and scoring rather than the models.

**Beating "always top" is too easy a test.** Every other strategy in the table cost far less and passed at least as many questions. A router has to beat the best simple choice, not the most expensive one.

**The learned routers sit between two simple choices.** They cost about a fifth to a quarter less than always mid and passed one fewer question. This sample cannot tell you whether that trade is real.

**There may still be room for routing.** Perfect routing passed 32 of 35 questions for less than half the cost of always mid. But it knows the results in advance, so it also benefits from lucky answers and scoring mistakes. Do not expect a real router to reach it.

**If you are building something similar,** start with always mid or always cheap and measure it on your own questions. Add a router only if it beats that baseline by more than the noise in your test.

## The cascade and the cost-quality frontier

![Scatter chart of pass rate against cost per question for 35 test questions. Always cheap and the tuned cascade share the lowest-cost point at 77.1%. Routers v2 and v3 sit close together at 80.0% for slightly under $0.0005. Always mid is highest at 82.9% for about $0.0006. Router v1 passes 77.1% at about $0.0007. Always top is far to the right at 77.1% for about $0.0025. Thin lines show how v2, v3 and the cascade change with their thresholds.](../data/benchmark/results/frontier.svg)

The cascade result equals always cheap because it **is** always cheap. Its confidence threshold was tuned on the training questions, and the best value, 0.15, never sends a question to a second model.

Higher thresholds did not help on the test questions. They cost more, and none passed more than 77.1%. At the strictest setting the cascade cost 19.3% more than always top, because it pays for every attempt.

The frontier is the set of strategies that no other strategy beats on both cost and pass rate. Always cheap, the matching cascade, v3 and always mid are on it. Being on the frontier does not make a difference statistically clear: v3 edges out v2 only by costing about 3% less.

The thin lines in the chart show other thresholds on the test questions. Some points look better than the tuned routers. **They are not fair results**, because choosing a threshold after seeing the test answers rewards luck.

## Do retrieval features help?

There is no clear sign of it here. On the test questions, v3 and v2 had the same pass rate. v3 cost about 3% less, but the 95% interval runs from 8.6% less to no difference.

A second check retrained v3's type of model on different groups of features. It used cross-validation on the 76 training questions. Lower log loss is better. Accuracy is how often it chose the same tier as perfect routing.

| Features used | Log loss | Accuracy |
| :--- | ---: | ---: |
| Question only | 0.860 | 57.9% |
| Question + retrieval scores | 0.865 | 55.3% |
| Question + document spread | 0.860 | 60.5% |
| Retrieval only | 0.928 | 35.5% |
| All features | 0.866 | 56.6% |

Adding every retrieval feature did not improve on the question alone. Document spread, meaning how many different documents the results came from, had slightly higher accuracy but almost the same log loss. Retrieval features on their own did worst.

With 76 training questions, a modest real benefit could easily go unseen.

## What limits these numbers

- **The sample is small.** Only 35 of the 140 test questions are labeled. Just 4 of them come from HotpotQA, and 2 from a set of harder questions added later.
- **Retrieval often failed first.** Every model failed 9 of the 111 labeled questions. In 7 of those 9, the needed text was not retrieved, and no choice of model fixes that. Long paragraphs are cut by character count, sometimes in the middle of a word.
- **Small talk is scored harshly.** Models are told to answer only from retrieved text, so a greeting can get a stiff reply that counts as a failure. This hurts the top model most.
- **At least two questions are scored wrongly.** One has a faulty reference answer. In the other, a correct answer was rejected for opening with "Yes". Both are training questions, so they affect what the routers learned rather than the test scores directly.
- **The judge is not independent.** The top model also grades its own answers. Hiding the author may not remove that bias.
- **The data is partly artificial.** Questions written by an AI about a fictional company may not resemble your traffic.

The retrieval and scoring problems were left unfixed on purpose. Fixing them would change the answers or scores and invalidate the numbers published here. The fixes belong in a new, relabeled run.

## What would make the result stronger

1. Fix the text splitting, the small-talk prompt and the scoring errors.
2. Then label all 467 questions from scratch, which gives 140 test questions.
3. Use a judge that is not one of the models being tested, and have a person check a sample of its scores.
4. Add more questions that only a stronger model can answer.
5. Compare each router directly with always mid and always cheap, and decide in advance what size of gain would count.

## Reproduce it offline

You need Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). The saved answers, scores and trained routers are in the repository, so these commands make no API calls and need no API key. Run them from the repository root:

```bash
uv sync --extra dev
uv run rag-router evaluate
uv run rag-router frontier
```

Both commands **overwrite** the files in `data/benchmark/results/`. To leave those untouched, work on a copy:

```bash
cp -R data/benchmark /tmp/rag-benchmark
uv run rag-router evaluate --benchmark-dir /tmp/rag-benchmark
uv run rag-router frontier --benchmark-dir /tmp/rag-benchmark
```

This replays saved answers. It confirms the calculations, not how the models would answer today.

Full output:

- [report.md](../data/benchmark/results/report.md) and [report.json](../data/benchmark/results/report.json): all strategies, results by question source and feature tests.
- [frontier.md](../data/benchmark/results/frontier.md) and [frontier.json](../data/benchmark/results/frontier.json): tuned results and threshold sweeps.

See the [README](../README.md) for setup and router details.

## Data license

HotpotQA (Yang et al., 2018) is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The subset in `data/benchmark/` stays under that license.
