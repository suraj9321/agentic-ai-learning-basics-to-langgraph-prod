"""
Lesson 01: Evals by hand: datasets, targets, evaluators, experiments.

What you'll learn:
  - Why "it looked fine when I tried it" isn't testing, and what an eval is instead
  - The 4 pieces: a DATASET of examples, a TARGET (your app), EVALUATORS (score each output),
    and an EXPERIMENT (one run of the target over the dataset)
  - Code evaluators (free, exact) vs an LLM-as-judge (flexible, costs money, needs checking)
  - Comparing two versions of your app on the same dataset, and reading the failures

The app under test: the Nimbus help-centre RAG bot from Phase 2, with two system prompts.
No LangSmith needed: this is the whole idea in ~150 lines. Lesson 04 does the same in LangSmith.

Run:  uv run python 05-observability-evals/01_evals_by_hand.py
"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from course_utils import evals, trace
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=2000)   # the app (cheap, fast)
judge_model = init_chat_model(f"anthropic:{MODEL}", max_tokens=4000)    # the judge (smarter)
HERE = Path(__file__).parent
NIMBUS = HERE.parent / "02-rag" / "data" / "nimbus"
retriever = HybridRetriever(chunk_documents(load_documents(NIMBUS)))


# ---------------------------------------------------------------------------
# 1. The dataset
# ---------------------------------------------------------------------------
trace.step("1. A dataset: inputs + what a good output looks like")

dataset = evals.load_jsonl(HERE / "data" / "support_eval.jsonl")
for ex in dataset[:3]:
    print(f"  {ex['id']:<18} Q: {ex['question']}\n  {'':<18} reference: {ex['reference']}")
print(f"  ... {len(dataset)} examples in total, categories: {sorted({e['category'] for e in dataset})}")
# 💡 WHY these 12: each one tests something that went wrong (or could) in Phases 2-4: maths over
# two facts, the outdated faq_2024.md trap (refund window, Teams), "I don't know" (ceo), a
# policy edge case (4th seat). A good eval set is a list of the ways your app can fail.
# Start with 10-20 hand-written examples. Grow it from real failures (lesson 06).


# ---------------------------------------------------------------------------
# 2. The target: the app, as a function example -> output
# ---------------------------------------------------------------------------
trace.step("2. The target: the RAG bot, with two prompt versions")

PROMPTS = {
    "basic": "You are Nimbus's support assistant. Answer the question using the documents.",
    "strict": """You are Nimbus's support assistant. Answer ONLY from the documents in <documents>.
- Cite the document id in square brackets after each fact, e.g. [pricing.md#2].
- If the documents don't contain the answer, say "I don't know based on our docs". Never guess.
- If documents disagree, trust the one with the most recent `updated` date.
- Do any arithmetic step by step. Be concise: 2-4 sentences.""",
}


def make_target(prompt_name: str):
    def target(example: dict) -> dict:
        chunks = retriever.search(example["question"], k=4)
        messages = [SystemMessage(PROMPTS[prompt_name]),
                    HumanMessage(f"{format_context(chunks)}\n\nQuestion: {example['question']}")]
        ai = cheap.invoke(messages)
        return {"answer": ai.text, "retrieved": [c["id"] for c in chunks], "cost": evals.cost_of(ai)}
    return target


out = make_target("strict")(dataset[0])
print(f"  Q: {dataset[0]['question']}\n  A: {out['answer']}\n  retrieved: {out['retrieved']}  cost: ${out['cost']:.5f}")
# 💡 WHY a function: the eval harness doesn't care what's inside (a chain, a graph, an agent, a
# raw SDK call). Same input in, an output dict out. That's what makes versions comparable.


# ---------------------------------------------------------------------------
# 3. Code evaluators: free, fast, exact
# ---------------------------------------------------------------------------
trace.step("3. Code evaluators")


def must_include(example: dict, output: dict) -> dict:
    """Every group in example["must_include"] needs at least one of its phrases in the answer."""
    answer = output["answer"].lower().replace("’", "'")
    missing = [group for group in example["must_include"] if not any(p.lower() in answer for p in group)]
    return {"key": "must_include", "score": not missing,
            "comment": f"missing one of: {missing}" if missing else ""}


def has_citation(example: dict, output: dict) -> dict:
    found = re.findall(r"\[[\w-]+\.md#\d+\]", output["answer"])
    return {"key": "cites", "score": bool(found), "comment": "" if found else "no [doc.md#N] citation"}


print(must_include(dataset[0], out), has_citation(dataset[0], out))
# ⚠️ GOTCHA: keyword checks are brittle in BOTH directions. "1,009.80" vs "1009.8" (we allow both),
# and "not" appears in plenty of wrong answers too. Use them for crisp facts (numbers, codes,
# required sections) and as a cheap first filter. Use a judge for "is this actually right?".


# ---------------------------------------------------------------------------
# 4. An LLM-as-judge: is the answer correct, compared with the reference?
# ---------------------------------------------------------------------------
trace.step("4. LLM-as-judge (correctness vs the reference)")

correct = evals.correctness_judge(judge_model)   # read its prompt in course_utils/evals.py
print(correct(dataset[0], out))
# The judge reads question + reference + answer and returns CORRECT/INCORRECT with an explanation.
# Explanation FIRST, verdict second: the verdict is then based on it (Phase 1 lesson 03).
# Lesson 02 checks whether you can trust this judge, which is a step most teams skip.


# ---------------------------------------------------------------------------
# 5. An experiment by hand: run everything, look at the table
# ---------------------------------------------------------------------------
trace.step("5. An experiment, by hand")

target = make_target("basic")
results = []
for ex in dataset:   # the whole idea, in 6 lines
    output = target(ex)
    scores = {r["key"]: r["score"] for r in [must_include(ex, output), has_citation(ex, output)]}
    results.append((ex["id"], scores))
for ex_id, scores in results:
    print(f"  {ex_id:<18} {scores}")
for key in ["must_include", "cites"]:
    print(f"  {key}: {sum(s[key] for _, s in results) / len(results):.0%}")


# ---------------------------------------------------------------------------
# 6. Compare two versions with the harness
# ---------------------------------------------------------------------------
trace.step("6. basic vs strict prompt: which is better, and where?")

# course_utils.evals.run_experiment is section 5 plus: parallel runs, error capture, latency, cost,
# and averages. It's ~40 lines; read it.
evaluators = [must_include, has_citation, correct]
exp_basic = evals.run_experiment("basic", make_target("basic"), dataset, evaluators, metadata={"prompt": "basic"})
exp_strict = evals.run_experiment("strict", make_target("strict"), dataset, evaluators, metadata={"prompt": "strict"})
evals.show(exp_basic)
evals.show(exp_strict)
evals.compare(exp_basic, exp_strict)
path = evals.save(exp_strict, HERE / "results")
print(f"\n💾 saved {path.relative_to(HERE.parent)}")
# READ THE FAILURES (the dim lines under each table), not just the averages. Common finds:
#   - the "basic" prompt drops citations, repeats the outdated faq_2024 facts, or guesses a CEO's name
#   - must_include fails but the judge says correct (or the reverse): one of them is wrong. Which?
# A true story from writing this lesson: the first version of the judge marked 3 GOOD answers as
# INCORRECT. The answers added true details (a billing email, Pro's price) that weren't in the
# reference, and the judge called them "invented". Only reading its reasoning showed that the bug
# was in the JUDGE, not the app. The fixed prompt is in course_utils/evals.py, and lesson 02 shows
# how to catch judge bugs systematically.
# 💡 WHY compare on the SAME dataset: now "strict is better" is a measurement, not a feeling, and
# you can see exactly which examples it fixed and which it broke (📈 / 📉).
# ⚠️ GOTCHA: 12 examples is enough to catch big problems, not to separate 85% from 88%. One
# example = 8 percentage points here. Also, LLMs are random: run twice and the numbers move.

# 🧪 TRY:
#   1. Change k=4 to k=2 in the target. Which examples break? (Retrieval misses → wrong answers.)
#   2. Add 3 examples of your own to data/support_eval.jsonl, including one you expect to FAIL.
#   3. Run the strict experiment twice. Do any scores change? How would you report a noisy metric?
#   4. Write an evaluator `concise` that fails answers over 80 words. Does "strict" pass it?
