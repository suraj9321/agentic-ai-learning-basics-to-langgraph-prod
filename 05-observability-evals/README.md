# Phase 5: Observability & evals (Week 6a)

**Goal:** by the end of the week, "is it better?" is a number you measured, not a feeling. You can build an
eval set, write code checks and LLM judges (and check that the judges are trustworthy), evaluate agents
on their trajectory as well as their answers, trace a whole app with OpenTelemetry, and monitor production traffic.

## Why this phase matters
Every lesson so far ended with you *reading* the output and deciding if it looked right. That doesn't
scale, and it doesn't catch regressions: change a prompt to fix one question and you silently break three
others. Evals are the unit tests of AI apps, and "how do you evaluate it?" is the question that separates
AI engineers from prompt tinkerers in interviews.

```
            before you ship                      after you ship
   dataset ─► experiment ─► compare      traffic ─► logs/traces ─► dashboard + online evals ─► alerts
      ▲                                                                         │
      └──────────────────────── failures become new examples ◄──────────────────┘
```

## Lessons (run each with `uv run python 05-observability-evals/<file>`)

| # | File | You learn | Builds on |
|---|---|---|---|
| 01 | `01_evals_by_hand.py` | Dataset, target, evaluators, experiment; code checks vs LLM-as-judge; comparing two prompts | Phase 2 RAG bot |
| 02 | `02_llm_as_judge.py` | **Calibrating judges** against human labels, false pass vs false fail, cheap vs smart judges, consistency, pairwise + position bias, **groundedness** | lesson 01 |
| 03 | `03_agent_evals.py` | Agent evals: **final answer, trajectory, single step, efficiency** | Phase 4 lesson 02 agent |
| 04 | `04_langsmith_evals.py` | LangSmith datasets, `evaluate()`, summary evaluators, experiments in the UI (runs locally without an account) | Phase 3 lesson 05 |
| 05 | `05_tracing_with_opentelemetry.py` | **OpenTelemetry**: spans, the Anthropic SDK's built-in `gen_ai.*` spans, tracing RAG and an agent, content mode, exporters | Phase 1 tracing |
| 06 | `06_online_monitoring.py` | **Production monitoring**: logs, dashboard (p95, cost, "I don't know" rate), online evals on a sample, alerts, the data flywheel | lessons 02, 05 |

Shared helper: [`course_utils/evals.py`](../course_utils/evals.py) is lesson 01's harness (`run_experiment`,
`show`, `compare`, `save`) plus the two judges (`correctness_judge`, `groundedness_judge`). It's about 200 lines; read it.
Datasets: `data/support_eval.jsonl` (12 Nimbus questions with references) and `data/judge_calibration.jsonl`
(14 answers labelled by a human). Results go to `results/` (git-ignored).

Then the mini-project: **[`project/`](project/README.md), an eval suite for the Phase 4 startup analyst.**

Python you'll pick up: `concurrent.futures.ThreadPoolExecutor`, `statistics`, regular expressions, dict
merging with `|=`, `importlib` (loading a file as a module), context managers (`with tracer.start_as_current_span(...)`).

## Suggested week
| Day | Do |
|---|---|
| Mon | Lesson 01. Read every failure comment, not just the averages. Exercises 1–2. |
| Tue | Lesson 02 + exercise 3 (label your own calibration examples) |
| Wed | Lesson 03 + exercise 4. Then lesson 04 in the LangSmith UI: compare two experiments. |
| Thu | Lessons 05–06 |
| Fri–Sat | Project: run the baseline, change one thing, compare. `notes/interview-qa.md` for Phase 5. |

## Key concepts cheat sheet
- **Dataset**: examples = inputs + reference outputs (+ metadata). Start with 10–20 hand-written ones that cover known failure modes, and grow it from production failures.
- **Evaluator types**: code (exact, free: numbers, formats, sections, URLs), LLM-as-judge (meaning, tone, correctness), human (the ground truth you calibrate against).
- **Reference-based vs reference-free**: "matches the reference" (offline) vs "grounded in the retrieved docs", "follows the rubric" (works online too).
- **Judge design**: give it a reference, explicit rules, an explanation before the verdict, and a binary verdict. Calibrate against human labels, and report false passes and false fails.
- **Pairwise**: "is A better than B?" Run both orders to cancel position bias.
- **Agent evals**: final response, trajectory (superset/subset/order matching), single step (a unit test for one decision), efficiency (calls, tokens, cost, latency).
- **Experiment hygiene**: same dataset, one change at a time, record metadata (prompt, model, k), and expect noise (repeat runs).
- **Tracing**: a trace = a tree of spans. OpenTelemetry + GenAI semantic conventions (`gen_ai.usage.input_tokens`...) work with any backend.
- **Monitoring**: p50/p95 latency, cost per request, error rate, refusal/"I don't know" rate, sampled online-eval scores, user feedback, alerts with a minimum volume.
- **Flywheel**: production failure → labelled example → offline eval → fix → ship → monitor.

**Interview answer, "how do you evaluate an LLM app?"** "I start with a small dataset of real and
adversarial cases with reference answers, and score each version with code checks for crisp facts and an
LLM judge for correctness. I calibrate the judge against human labels first. For agents I also score the
trajectory and efficiency, and I write single-step tests for important decisions. In production I trace
every request, sample traffic for reference-free judges like groundedness, alert on p95 latency, cost and
quality rates, and feed failures back into the dataset."

## Things that will bite you (all found while writing these lessons)
- **The judge can be the bug.** Our first correctness judge marked good answers INCORRECT for including true
  details the reference didn't mention. Always read judge explanations for failures, and calibrate (lesson 02).
- **"Reasoning" can trigger refusals.** A judge schema with a `reasoning` field plus "think step by step" got
  `ModelRefusalError(category='reasoning_extraction')` on 20 of 28 Haiku calls. Calling the field `explanation` gave 0 of 28.
- **Disagreements are often label problems.** The fixed judge "failed" 2 answers a human passed, because the
  reference didn't say which facts were required. Mark required facts in references.
- **Keyword checks break both ways.** "validate first" vs "validate demand first" made a good report fail
  the project's structure check. Use flexible patterns, and read failures before trusting a score.
- **Easy datasets lie.** The agent scored 100% on everything in lesson 03. A set your app aces can't catch regressions.
- **An "I don't know" rate mixes different problems**: missing docs, retrieval misses and ambiguous docs, each
  with a different fix (lesson 06).

## 📺 Recommended videos & resources (by lesson)

| Lesson | Resource | Notes |
|---|---|---|
| All | ⭐ [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (Anthropic) | How Anthropic thinks about agent evals: graders, trajectories, what to measure |
| All | ⭐ [Introduction to Agent Observability & Evaluations](https://academy.langchain.com/courses/intro-to-langsmith) (LangChain Academy, free, video) | Tracing, datasets, experiments and online evals in LangSmith |
| 01 | ⭐ [Your AI product needs evals](https://hamel.dev/blog/posts/evals/) (Hamel Husain) | The classic practical guide: start with error analysis, not metrics |
| 01 | [Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) (Claude docs) | Writing test cases and grading methods |
| 02 | [Using LLM-as-a-judge](https://hamel.dev/blog/posts/llm-judge/) (Hamel Husain) · [Evaluating the effectiveness of LLM-evaluators](https://eugeneyan.com/writing/llm-evaluators/) (Eugene Yan) | Judge design and calibration; the research on what makes judges reliable |
| 03 | [agentevals](https://github.com/langchain-ai/agentevals) · [openevals](https://github.com/langchain-ai/openevals) (LangChain) | Ready-made trajectory matchers and LLM-judge evaluators, once you've built your own |
| 04 | [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation) · [Concepts](https://docs.langchain.com/langsmith/evaluation-concepts) · [pytest integration](https://docs.langchain.com/langsmith/pytest) · [Online evaluators](https://docs.langchain.com/langsmith/online-evaluations) | `evaluate()`, experiments, evals in CI, evaluators on live traffic |
| 05 | [OpenTelemetry for the Claude API](https://platform.claude.com/docs/en/manage-claude/opentelemetry) · [SDK tracing](https://platform.claude.com/docs/en/manage-claude/opentelemetry/sdk) | The SDK spans used in lesson 05, plus server-side API tracing |
| 05 | [OTel GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) · [OTel Python getting started](https://opentelemetry.io/docs/languages/python/getting-started/) | The standard attribute names, and exporters |
| 05–06 | [Langfuse + OpenTelemetry](https://langfuse.com/docs/opentelemetry/get-started) · [Arize Phoenix](https://arize.com/docs/phoenix) · [LangSmith + OpenTelemetry](https://docs.langchain.com/langsmith/trace-with-opentelemetry) | Three backends that take the same spans. Langfuse and Phoenix are open source and self-hostable |

## ✅ Done when
- You can explain the four pieces of an eval and build one from scratch without the helper
- You've calibrated a judge on your own labelled examples and can quote its false-pass and false-fail rates
- You've scored an agent on trajectory and efficiency, and written at least 2 single-step tests
- You've seen your own spans and the SDK's spans in one trace
- The project has a baseline run and at least one comparison, with a written conclusion
- `notes/interview-qa.md` has answers for the Phase 5 questions
