# 🛠 Mini-project: an eval suite for the startup research analyst

The Phase 4 analyst writes reports with web research, a writer and a critic. How do you know if a change
(a cheaper writer, more searches, a stricter rubric) makes it better or worse? This suite runs the analyst
on a set of startup ideas and scores every report:

| Evaluator | Type | Checks |
|---|---|---|
| `structure` | code | "Biggest risks" and "Next 3 steps" sections + a clear verdict |
| `length` | code | under 700 words (the analyst's own rubric) |
| `cites_sources` | code | at least 3 distinct source URLs |
| `sources_real` | code | every cited URL appears in the researchers' findings (catches **invented citations**) |
| `plan_ok` | trajectory | 3–4 research questions, each a different angle |
| `within_budget` | efficiency | under $0.50 per report |
| `faithful` | LLM judge | the report's claims are supported by the findings (groundedness, lesson 02) |
| `useful` | LLM judge | a founder could decide from it: evidence-based verdict, specifics, concrete next steps |

```bash
uv run python 05-observability-evals/project/eval_startup_analyst.py --limit 1           # one idea, ~$0.25
uv run python 05-observability-evals/project/eval_startup_analyst.py --name baseline     # all 3 ideas, ~$0.75
uv run python 05-observability-evals/project/eval_startup_analyst.py --compare 05-observability-evals/project/results/A.json 05-observability-evals/project/results/B.json
```
Set `TRACE=off` (or `brief`) in your `.env`: the suite prints its own table.

Our test run (1 idea, Sonnet 5.5 as `MODEL`): 9 model calls, $0.21, about 2 minutes. 6 of 8 checks passed.
The report was 712 words (over the limit, even after the critic loop), and `structure` failed. That
second one was a bug **in the eval**: the check wanted the exact phrase "validate first", and the report
said "validate demand first". It's fixed now (see the comment above `VERDICT_RE`).

## Read the code in this order
1. `load_analyst()` + `make_target()`: how to eval a graph that pauses for a human (auto-resume the interrupt).
2. `CostMeter`: a LangChain callback that adds up cost **per run**, so parallel runs don't mix their totals.
3. The code evaluators, especially `sources_real`: what it can and can't prove.
4. The two judges: why `faithful` compares with the findings, not with the web.

## Your tasks (do at least 1–4)
1. **Baseline.** Run all 3 ideas with `--name baseline`. Read every failing comment. Is each failure the
   analyst's fault or the evaluator's? Fix any evaluator bugs first (like we had to).
2. **One change, measured.** Change ONE thing in the analyst (`MAX_REVISIONS`, the writer's model, the
   researcher's `max_uses`, the rubric) and run `--name <change>`. Then `--compare`. Write the result as a
   table in this README: scores, cost, latency, and your conclusion. Run it twice: is the difference bigger than the noise?
3. **Add ideas.** Add 3 ideas from `notes/ideas.md` to `ideas.jsonl`, including one that should get a
   "don't build" verdict. Does it?
4. **Calibrate `useful`.** Read 3 reports yourself and label them USEFUL/NOT_USEFUL before looking at the judge.
   Do you agree with it? Adjust the rubric if not (lesson 02).
5. **Upload to LangSmith.** Rewrite the runner to use `langsmith.evaluate()` (lesson 04) so every report and
   its scores are in the UI, with the full trace of the multi-agent run one click away.
6. **Stretch: a CI gate.** Write `check_thresholds.py` that reads a results JSON and exits with code 1 if
   `sources_real` < 1.0 or `faithful` < 0.67 or the average cost > $0.40. That's how evals block a bad merge.

## Interview talking points
- How do you evaluate an open-ended output like a research report? (Code checks for structure and citations,
  judges for faithfulness and usefulness, and a human-calibrated rubric.)
- How do you catch hallucinated citations without browsing every URL? (Check cited URLs against what the
  researchers actually retrieved.)
- What did your evals show when you changed X, and how did you know it wasn't noise?
- What would you monitor in production for this product? (Cost per report, p95 latency, the critic's pass
  rate, faithfulness on a sample, user ratings.)
