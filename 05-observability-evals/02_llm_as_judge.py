"""
Lesson 02: LLM-as-judge: can you trust the grader?

What you'll learn:
  - Calibration: compare a judge's verdicts with HUMAN labels before trusting its numbers
  - Agreement, false passes and false fails, and why they matter differently
  - What makes a judge good: a reference, explicit rules, an explanation before the verdict, binary output
  - Cheap vs smart judges, consistency (ask twice, same answer?), pairwise comparison and position bias
  - Reference-free judges for production: is the answer grounded in the retrieved documents?

Run:  uv run python 05-observability-evals/02_llm_as_judge.py
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from course_utils import evals, trace

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
smart = init_chat_model(f"anthropic:{MODEL}", max_tokens=4000)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=4000)
HERE = Path(__file__).parent

# 14 answers that a human (me, writing this course) labelled CORRECT or INCORRECT, with a reason.
# They're chosen to be tricky: true extra details, outdated facts, an answer that's technically
# true but misleading (c11), a right number in different words (c09)...
labelled = evals.load_jsonl(HERE / "data" / "judge_calibration.jsonl")


def calibrate(name: str, judge_fn) -> list[bool]:
    """Run a judge on every labelled example; print agreement with the human labels."""
    def safe(ex: dict) -> str:
        try:
            return judge_fn(ex)
        except Exception as e:   # e.g. a refusal (section 2's GOTCHA): count it, don't crash
            return f"ERROR ({type(e).__name__})"

    with ThreadPoolExecutor(max_workers=6) as pool:
        verdicts = list(pool.map(safe, labelled))
    agree = [v == ex["human"] for v, ex in zip(verdicts, labelled)]
    false_pass = [ex["id"] for v, ex in zip(verdicts, labelled) if v == "CORRECT" and ex["human"] == "INCORRECT"]
    false_fail = [ex["id"] for v, ex in zip(verdicts, labelled) if v == "INCORRECT" and ex["human"] == "CORRECT"]
    print(f"  {name:<28} agreement {sum(agree)}/{len(agree)} = {sum(agree) / len(agree):.0%}   "
          f"false PASS: {false_pass or '-'}   false FAIL: {false_fail or '-'}"
          + (f"   errors: {sum(v.startswith('ERROR') for v in verdicts)}" if any(v.startswith("ERROR") for v in verdicts) else ""))
    return verdicts


class Verdict(BaseModel):
    explanation: str
    verdict: Literal["CORRECT", "INCORRECT"]


# ---------------------------------------------------------------------------
# 1. Three judges, from bad to good
# ---------------------------------------------------------------------------
trace.step("1. Calibrate three judges against human labels")

# Judge A: no reference, vague question. The judge has to KNOW Nimbus's prices and policies, and it
# doesn't. It can only check whether an answer SOUNDS right.
vague = smart.with_structured_output(Verdict, method="json_schema")


def judge_vague(ex: dict) -> str:
    return vague.invoke(f"Is this a good answer to the customer's question?\nQuestion: {ex['question']}\n"
                        f"Answer: {ex['answer']}").verdict


# Judge B: has the reference, but with the rule we first wrote in lesson 01 ("INCORRECT if it
# invents facts"). It can't verify extra details, so it calls them invented.
NAIVE = """Grade the answer against the reference.
Question: {question}
Reference: {reference}
Answer: {answer}
CORRECT: agrees with every key fact in the reference. INCORRECT: contradicts the reference, misses a
key fact, or invents facts. Explain first, then give the verdict."""


def judge_naive(ex: dict) -> str:
    return vague.invoke(NAIVE.format(**ex)).verdict


# Judge C: the fixed judge from course_utils/evals.py: extra details are ignored unless they
# contradict the reference, and there's an explicit rule for "doesn't know" answers.
fixed = evals.correctness_judge(smart)


def judge_fixed(ex: dict) -> str:
    return "CORRECT" if fixed(ex, {"answer": ex["answer"]})["score"] else "INCORRECT"


calibrate("A: vague, no reference", judge_vague)
calibrate("B: reference, naive rules", judge_naive)
calibrate("C: reference, fixed rules", judge_fixed)
# What we got when writing this (your numbers will be close, not identical):
#     A: vague, no reference     86%   false PASS: c03            false FAIL: c09
#     B: reference, naive rules  79%   false PASS: -              false FAIL: c01, c12, c13
#     C: reference, fixed rules  86%   false PASS: -              false FAIL: c12, c13
#   - A PASSED c03 (the outdated $79 price): it sounds right, and only the reference says otherwise.
#     A judge without a reference can't check facts. Its 86% hides the most dangerous kind of error.
#   - B FAILED c01: a good answer with a true extra detail, called "invented" (lesson 01's bug).
#   - C fails c12 and c13 EVERY time. Both answers leave out a secondary fact from the reference
#     (the hard cap; "meetings scheduled while expired won't be recorded"). The judge treats every
#     fact in the reference as required; the human didn't. Who's right? It's a LABEL/REFERENCE
#     problem, not a model problem. Fix it by marking which facts are required (🧪 TRY 1).
# 💡 WHY false PASS vs false FAIL matter differently: a judge that passes wrong answers hides
# real bugs (dangerous). One that fails good answers wastes your time chasing non-bugs (annoying).
# Report both, not just "agreement".


# ---------------------------------------------------------------------------
# 2. A cheap judge? And is it consistent?
# ---------------------------------------------------------------------------
trace.step("2. Cheap vs smart judge, and consistency")

# ⚠️ GOTCHA found while writing this lesson: our first judge had a field called `reasoning` and the
# prompt said "think step by step in `reasoning`". Haiku REFUSED 20 of 28 calls with
# ModelRefusalError(category='reasoning_extraction'): newer models' safety classifiers can read
# "write out your reasoning" as an attempt to extract their hidden chain of thought. Renaming the
# field to `explanation` ("explain, then give the verdict") gave 0 refusals in 28 calls. Same idea,
# different words. Treat refusals as a judge failure in your harness, not a crash.
cheap_fixed = evals.correctness_judge(cheap)
calibrate("C with Haiku (cheap)", lambda ex: "CORRECT" if cheap_fixed(ex, ex)["score"] else "INCORRECT")
# The judge is the expensive part of an eval run: it reads the whole answer AND the reference,
# and reasons. Haiku costs ~1/20th of Sonnet. If it agrees with humans just as well on YOUR
# examples, use it. The only way to know is to measure, exactly like this. (In our run Haiku made
# exactly the same calls as Sonnet on all 14, for about 1/20th of the cost.)

# Consistency: the same judge, the same input, twice. LLMs are random, and judges too.
runs = [calibrate(f"C again (run {i + 1})", judge_fixed) for i in range(2)]
flips = [ex["id"] for ex, a, b in zip(labelled, runs[0], runs[1]) if a != b]
print(f"  examples where the verdict changed between runs: {flips or 'none'}")
# Flipping examples are borderline cases. Either the rubric is unclear for them (fix the rubric),
# or the example itself is ambiguous (fix the label or remove it).


# ---------------------------------------------------------------------------
# 3. Pairwise comparison and position bias
# ---------------------------------------------------------------------------
trace.step("3. Pairwise: which of two answers is better? (and position bias)")


class Preference(BaseModel):
    explanation: str
    better: Literal["A", "B", "TIE"]


pairwise = smart.with_structured_output(Preference, method="json_schema")
PAIRS = [   # (question, answer from version 1, answer from version 2)
    ("How long are transcripts kept on Pro?",
     "1 year [security.md#3].",
     "On the Pro plan, Nimbus keeps your recordings and transcripts for one year, after which they are "
     "deleted. Deleted data is also removed from backups within 35 days. Let me know if you need more help!"),
    ("Can I add a 4th seat to Starter?",
     "Starter includes 3 seats and you can't add more; move to Pro (10 seats) [pricing.md#1].",
     "Yes, extra seats are $8 per seat per month."),
]


def prefer(q: str, first: str, second: str) -> str:
    return pairwise.invoke(f"Question: {q}\n\nAnswer A:\n{first}\n\nAnswer B:\n{second}\n\nWhich answer is "
                           "better for a customer: correct, complete and concise? Explain first.").better


for q, v1, v2 in PAIRS:
    order1 = prefer(q, v1, v2)                      # v1 shown as A
    order2 = prefer(q, v2, v1)                      # v1 shown as B
    winner1 = {"A": "v1", "B": "v2", "TIE": "tie"}[order1]
    winner2 = {"A": "v2", "B": "v1", "TIE": "tie"}[order2]
    print(f"  {q:<40} v1 first → {winner1:<4} v2 first → {winner2:<4} "
          f"{'consistent ✔' if winner1 == winner2 else 'POSITION BIAS ✘'}")
# 💡 WHY pairwise: "is A better than B?" is easier and more reliable than scoring each on a 1-10
# scale, which is ideal for comparing two prompt versions. ALWAYS run both orders: LLM judges tend
# to prefer the first (or longer) answer. Count a win only if it wins in both orders.


# ---------------------------------------------------------------------------
# 4. Reference-free: is the answer grounded in the retrieved documents?
# ---------------------------------------------------------------------------
trace.step("4. Groundedness: a judge that needs no reference (for production)")

# In production there's no reference answer. But you DO have the documents the bot retrieved.
# A groundedness judge checks: is every claim in the answer supported by those documents?


class Grounded(BaseModel):
    unsupported_claims: list[str] = Field(description="Claims in the answer NOT supported by the documents")
    grounded: bool = Field(description="True if every factual claim is supported")


grounded_judge = smart.with_structured_output(Grounded, method="json_schema")
DOCS = "[pricing.md#1] Starter: $29 per month. Includes 3 seats. Extra seats are not available on Starter."
for answer in ["Starter is $29/month for 3 seats; you can't add extra seats.",
               "Starter is $29/month for 3 seats, and it includes a 30-day free trial."]:
    g = grounded_judge.invoke(f"Documents:\n{DOCS}\n\nAnswer:\n{answer}\n\nList the answer's claims that the "
                              "documents don't support.")
    print(f"  grounded={g.grounded!s:<5} unsupported={g.unsupported_claims}  ← {answer}")
# This catches hallucinations without knowing the right answer: the "30-day free trial" isn't in
# the documents. Lesson 06 runs this judge on (simulated) live traffic.
# ⚠️ GOTCHA: grounded ≠ correct. If retrieval brought back the OUTDATED faq_2024 doc, an answer
# can be perfectly grounded and still wrong. You need both kinds of judge.

# 🧪 TRY:
#   1. Mark required facts: add "required_facts": [...] to c12 and c13 and change the judge prompt to
#      grade only those. Does C reach 14/14? Then add 4 labelled examples of your own to
#      data/judge_calibration.jsonl, including one where you think the judge will be wrong. Was it?
#   2. Change judge C's verdict to a 1-10 score instead of CORRECT/INCORRECT. What threshold matches
#      the human labels best? Is the score stable across runs? (Usually: binary is more reliable.)
#   3. Put `verdict` BEFORE `explanation` in Verdict, so the judge decides before it explains.
#      Does agreement drop?
#   4. In section 3, make answer v2 twice as long but equally correct. Does the judge prefer length?
