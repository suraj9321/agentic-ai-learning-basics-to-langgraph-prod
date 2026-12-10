# Phase 5 exercises

## Evals by hand (lessons 01–02)
1. **Error analysis first.** Run lesson 01's "basic" prompt, read all 12 answers yourself, and write down
   every failure *type* you see (no citation, outdated fact, too long, guessed...). Which of them do the
   evaluators catch? Write an evaluator for one they miss.
2. **Grow the dataset.** Add 6 harder examples to `data/support_eval.jsonl`: 2 multi-fact questions, 2 with
   misleading wording ("Since Teams isn't supported, what should I use?"), and 2 the docs can't answer.
   Get at least one to fail with the "strict" prompt, then fix the prompt without breaking the others.
3. **Calibrate on your own labels.** Label 10 answers from your own lesson-01 run as CORRECT/INCORRECT
   *before* running any judge. Then measure the judge's agreement, false passes and false fails. Fix the
   rubric (or your labels) until you trust it. Write down what you changed and why.

## Agents and LangSmith (lessons 03–04)
4. **Single-step suite.** Write 5 single-step tests for the Phase 4 refund workflow or support agent. Examples:
   "an order over $50 → the run pauses for review", "after a rejection → no refund tool call". Run each one 3 times.
5. **Two experiments in LangSmith.** Run lesson 04 with two different prompts (or Haiku vs Sonnet). Use the
   comparison view to find one regression, and paste a screenshot plus 3 sentences into `notes/`.
6. **Evals in CI (design only).** Write `05-observability-evals/ci_plan.md`: which evals run on every pull
   request (fast, cheap: code checks + single-step tests), which run nightly (full judges), what thresholds
   block a merge, and what happens on a flaky result.

## Tracing and monitoring (lessons 05–06)
7. **Trace the Phase 4 project.** Add a tracer provider to `04-langgraph/project/startup_analyst.py` and wrap
   each node in a span (or wrap `graph.invoke`). Which step takes the longest? Which costs the most tokens?
8. **Your own dashboard.** Extend lesson 06 with cost per topic and p95 per topic. Which topic is the most
   expensive, and why? (Hint: how much text do its documents add to the prompt?)
9. **Close the loop.** Take 3 candidates from `results/dataset_candidates.jsonl`, write references, add them to
   the dataset, fix the underlying problem (docs, retrieval or prompt), and show the before/after experiment.

## Stretch
10. **Use a library.** Rebuild lesson 03's trajectory checks with `agentevals` (`uv add agentevals`) and lesson
    01's judge with `openevals`. What do the libraries give you that the hand-written versions don't, and what's harder?
11. **Langfuse or Phoenix.** Run one locally (both have Docker images), send lesson 05's spans to it with the OTLP
    exporter, and compare its UI with LangSmith's.
