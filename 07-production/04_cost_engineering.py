"""
Lesson 04: Cost engineering: measure, then cut, without losing quality.

LLM costs scale with traffic: a $0.005 request is nothing; at 100,000 requests a day it's $15,000 a month.
The levers, roughly in the order to try them:
  1. MEASURE where the tokens go (you can't cut what you can't see)
  2. PROMPT CACHING: reuse the processed prefix of long, stable prompts (~90% off those tokens)
  3. MODEL ROUTING: send easy requests to a cheaper model, and CHECK quality with an eval (Phase 5)
  4. TOKEN BUDGETS: less context in, shorter answers out, effort, call limits
  5. BATCH: 50% off for work that can wait
  6. PROJECT: turn per-request cost into a monthly bill before you launch

Run:  uv run python 07-production/04_cost_engineering.py      (≈ $0.20 of API calls)
"""

import os
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel
from typing import Literal

from course_utils import evals, trace
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
HAIKU = "claude-haiku-5-5"
ROOT = Path(__file__).parent.parent
NIMBUS = ROOT / "02-rag" / "data" / "nimbus"
client = anthropic.Anthropic()
smart = init_chat_model(f"anthropic:{MODEL}", max_tokens=1000)
cheap = init_chat_model(f"anthropic:{HAIKU}", max_tokens=1000)
retriever = HybridRetriever(chunk_documents(load_documents(NIMBUS)))
print(f"  prices per 1M tokens (input / output): {MODEL} ${trace.PRICES[MODEL][0]} / ${trace.PRICES[MODEL][1]}"
      f"   {HAIKU} ${trace.PRICES[HAIKU][0]} / ${trace.PRICES[HAIKU][1]}")


# ---------------------------------------------------------------------------
# 1. Measure: where do the input tokens of one agent request go?
# ---------------------------------------------------------------------------
trace.step("1. Where the tokens go")

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from app.agent import SYSTEM_PROMPT, lookup_order, request_refund, search_help_center  # noqa: E402

tool_defs = [{"name": t.name, "description": t.description,
              "input_schema": t.tool_call_schema.model_json_schema()} for t in [search_help_center, lookup_order, request_refund]]
question = "Does Nimbus work with Microsoft Teams?"
retrieved = format_context(retriever.search(question, k=4))


def count(**kwargs) -> int:   # the API's token counter: free, exact, no generation
    return client.messages.count_tokens(model=MODEL, **kwargs).input_tokens


base = count(messages=[{"role": "user", "content": "hi"}])
parts = {
    "system prompt": count(system=SYSTEM_PROMPT, messages=[{"role": "user", "content": "hi"}]) - base,
    "3 tool definitions": count(tools=tool_defs, messages=[{"role": "user", "content": "hi"}]) - base,
    "user question": count(messages=[{"role": "user", "content": question}]) - base + 1,
    "4 retrieved chunks": count(messages=[{"role": "user", "content": retrieved}]) - base,
}
total = sum(parts.values())
for name, n in parts.items():
    print(f"  {name:<20} {n:>5} tokens  {'█' * max(1, round(40 * n / total))}")
print("  (and in an agent the model sees all of it AGAIN on every step: 2-3 calls per question)")
# 💡 WHY measure first: the question is ~10 tokens; the scaffolding around it is hundreds or thousands,
# resent on every call and every turn. That's where savings are. Lesson 02's logs give you the real
# per-request numbers from production traffic.


# ---------------------------------------------------------------------------
# 2. Prompt caching: pay ~10% for the repeated prefix
# ---------------------------------------------------------------------------
trace.step("2. Prompt caching")

# A long, STABLE prefix: here, the whole help centre in the system prompt (~4k tokens). For a small
# knowledge base, "put everything in the prompt + cache it" can beat RAG on both quality and simplicity.
all_docs = "\n\n".join(p.read_text(encoding="utf-8") for p in sorted(NIMBUS.glob("*.md")))
uncached = SystemMessage("Answer from these help-centre pages, citing the file name. 1-2 sentences.\n\n" + all_docs)
cached = SystemMessage(content=[{"type": "text", "text": uncached.content,
                                 "cache_control": {"type": "ephemeral"}}])   # ← the cache breakpoint

for label, system in [("no caching", uncached), ("with caching", cached)]:
    total_cost = 0.0
    for q in ["What does Pro cost?", "Is Nimbus HIPAA compliant?", "How do I fix ERR-4012?"]:
        start = time.perf_counter()
        ai = cheap.invoke([system, HumanMessage(q)])
        d = ai.usage_metadata.get("input_token_details") or {}
        total_cost += evals.cost_of(ai)
        print(f"  {label:<13} in={ai.usage_metadata['input_tokens']:>5}  cache_write={d.get('ephemeral_5m_input_tokens', 0):>5}"
              f"  cache_read={d.get('cache_read', 0):>5}  ${evals.cost_of(ai):.5f}  {time.perf_counter() - start:.1f}s")
    print(f"  {label:<13} total for 3 questions: ${total_cost:.5f}")
# Our run: $0.00157 → $0.00096 for 3 questions (-39%). The first cached call costs MORE (the write is
# billed at 1.25x); every later call within 5 minutes pays ~10% for those 4,260 tokens. Over 100 questions
# that's ~85% off the prompt. (Latency didn't drop much here because the prompt is small; on 50k+ token
# prompts caching also cuts time-to-first-token a lot.)
# How it works: everything up to the cache_control breakpoint is processed once and kept for 5 minutes
# (refreshed on each hit). Later requests with the SAME prefix read it at ~10% of the input price
# (and faster). Writing the cache costs 25% extra once. Ordering matters: tools → system → messages,
# so put stable content first and anything that changes (the date, the user's name) AFTER the breakpoint.
# ⚠️ GOTCHA: below a minimum prefix length (it depends on the model, roughly 1-4k tokens), nothing is
# cached and no error is raised: check cache_read in the usage, don't assume. The API (app/agent.py)
# uses AnthropicPromptCachingMiddleware, and its logs show cache_read_tokens on every request.


# ---------------------------------------------------------------------------
# 3. Model routing, checked with an eval
# ---------------------------------------------------------------------------
trace.step("3. Model routing: cheap model for easy questions, with an eval to prove it's OK")


class Difficulty(BaseModel):
    level: Literal["simple", "complex"]


router = cheap.with_structured_output(Difficulty, method="json_schema")
STRICT = ("Answer ONLY from the documents. Cite chunk ids like [pricing.md#1]. If they don't say, answer "
          "\"I don't know based on our docs\". Trust the most recently updated document. Do maths step by step. 2-4 sentences.")


def make_target(choose_model):
    def target(example: dict) -> dict:
        chunks = retriever.search(example["question"], k=4)
        model, name = choose_model(example["question"])
        ai = model.invoke([SystemMessage(STRICT), HumanMessage(f"{format_context(chunks)}\n\nQuestion: {example['question']}")])
        return {"answer": ai.text, "cost": evals.cost_of(ai), "model": name}
    return target


def routed(q: str):
    # The router call itself costs money (one Haiku call); include it in the comparison honestly.
    level = router.invoke(f"Is this support question simple (one fact lookup) or complex (several facts, "
                          f"maths, or judgement)? {q}").level
    return (smart, MODEL) if level == "complex" else (cheap, HAIKU)


dataset = evals.load_jsonl(ROOT / "05-observability-evals" / "data" / "support_eval.jsonl")
judge = evals.correctness_judge(smart)
experiments = [evals.run_experiment(name, make_target(chooser), dataset, [judge])
               for name, chooser in [(f"all-{MODEL}", lambda q: (smart, MODEL)),
                                     (f"all-{HAIKU}", lambda q: (cheap, HAIKU)),
                                     ("routed", routed)]]
for exp in experiments:
    models = [r["output"].get("model") for r in exp["rows"]]
    print(f"  {exp['name']:<24} correct {exp['summary']['correct']:.0%}   answer cost ${exp['summary']['cost_total']:.4f}"
          f"   {'(' + str(models.count(HAIKU)) + '/12 to Haiku)' if exp['name'] == 'routed' else ''}")
# Our run: Sonnet 12/12 correct for $0.041, Haiku 12/12 for $0.0026 (16x cheaper), routed 12/12 for
# $0.015 (8 of 12 to Haiku). On THIS dataset the right call is "use Haiku, no router". That's the
# point of measuring: the fancy option (routing) lost to the simple one.
# The answer cost excludes the router's own call (~$0.0001 each here) and the judge (an eval cost, not
# a production cost). Read the result as a QUESTION, not an answer: if Haiku alone is as correct as the
# big model on YOUR eval, you don't need routing at all; if it isn't, routing buys back most of the
# savings. 12 examples can't separate small differences (Phase 5 lesson 01): grow the dataset first.
# ⚠️ GOTCHA: routing changes behaviour in ways averages hide (tone, citation style, edge cases).
# Look at the examples that changed, like in Phase 5.


# ---------------------------------------------------------------------------
# 4. Token budgets
# ---------------------------------------------------------------------------
trace.step("4. Budgets: less in, less out")

for k in (4, 2):
    n = count(messages=[{"role": "user", "content": format_context(retriever.search(question, k=k))}]) - base
    print(f"  retrieval k={k}: {n} context tokens per call")
hard = ("A 12-person team is on Pro monthly ($99 incl. 10 seats, $8 per extra seat). Annual billing is 15% off. "
        "They might grow to 25 people mid-year. Compare yearly cost monthly vs annual for both sizes. Brief table.")
for effort in ("low", "high"):
    m = init_chat_model(f"anthropic:{MODEL}", max_tokens=8000, output_config={"effort": effort})
    start = time.perf_counter()
    ai = m.invoke(hard)
    print(f"  effort={effort:<5} output tokens={ai.usage_metadata['output_tokens']:>5}  ${evals.cost_of(ai):.4f}"
          f"  {time.perf_counter() - start:.1f}s")
# - Input: retrieve fewer/shorter chunks, trim or summarise old history (Phase 3/4), cap tool output size.
# - Output: max_tokens is a hard cap (the answer gets cut off); asking for "2-4 sentences" in the prompt is
#   the polite version. `effort` (low → max) controls how much the model thinks and writes: use low for
#   simple routes and higher for hard ones, and measure on your own tasks (the difference depends a lot
#   on the task: on easy questions both levels may produce similar output).
# - Loops: an agent that calls tools 10 times costs 10x. Phase 3's ModelCallLimitMiddleware caps that
#   (the API sets max_model_calls_per_turn).


# ---------------------------------------------------------------------------
# 5. Batch: half price for work that can wait
# ---------------------------------------------------------------------------
trace.step("5. The Message Batches API (shown, not run)")
print("""  For offline work (nightly reports, eval runs, re-summarising old meetings, classifying a backlog):
      batch = client.messages.batches.create(requests=[
          {"custom_id": "ticket-1", "params": {"model": "...", "max_tokens": 500, "messages": [...]}},
          ...])                                   # up to thousands of requests in one call
      client.messages.batches.retrieve(batch.id).processing_status   # poll until "ended" (usually < 1 hour)
      for result in client.messages.batches.results(batch.id): ...   # results arrive in ANY order: use custom_id
  50% off input and output, and it stacks with prompt caching. Not for anything a user is waiting for.""")


# ---------------------------------------------------------------------------
# 6. Project the monthly bill
# ---------------------------------------------------------------------------
trace.step("6. From cost per request to a monthly bill")

# Measured with the project's load test: ~$0.0036 per chat turn with Sonnet, ~$0.0002 with Haiku
# (the API's default, AGENT_MODEL).
per_request = {"API chat turn on Sonnet 5.5 (cached)": 0.0036,
               "same, uncached, on a bigger model": 0.02,
               "API chat turn on Haiku 5.5 (default)": 0.0002}
print(f"  {'scenario':<42} {'1k req/day':>12} {'10k req/day':>12} {'100k req/day':>13}")
for name, cost in per_request.items():
    print(f"  {name:<42} {'$%.0f' % (cost * 1000 * 30):>12} {'$%.0f' % (cost * 10_000 * 30):>12} {'$%.0f' % (cost * 100_000 * 30):>13}")
# 💡 WHY do this before launch: it decides your pricing. If an active user makes 20 requests a day at
# $0.0036, they cost you ~$2.16 a month in model calls alone (~$0.12 on Haiku). That's the difference
# between a $5/month plan losing money and making it.
# Track cost per USER and per FEATURE in production (the API logs make that a GROUP BY), and set a budget
# alert (Phase 5 lesson 06).

# 🧪 TRY:
#   1. Move the date ("Today is ...") to the START of the cached system prompt in section 2. What happens
#      to cache_read? Then move it after the breakpoint.
#   2. Change the router to rules (questions with numbers or "and" → complex). Compare cost and accuracy
#      with the LLM router.
#   3. Run section 3 with the agent (app/agent.py) instead of single-call RAG. How much more does each
#      question cost, and is it more accurate?
#   4. Use your own numbers in section 6: expected users × requests per user × your measured cost.
