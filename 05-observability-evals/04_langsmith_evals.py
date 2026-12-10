"""
Lesson 04: Evals in LangSmith: datasets, experiments, comparisons.

Lessons 01-03 built evals by hand. LangSmith gives you the same pieces as a service:
  - DATASETS stored in LangSmith (versioned, shareable, editable in the UI, growable from traces)
  - evaluate(target, data, evaluators): runs an EXPERIMENT and stores every run with its scores
  - a UI to compare experiments side by side, drill into any example's trace, and annotate

Works WITHOUT a LangSmith account too: then evaluate() runs locally (upload_runs=False) and
nothing is sent anywhere. With LANGSMITH_API_KEY in .env (Phase 3 lesson 05 setup), the dataset
and experiments appear in the LangSmith UI.

Run:  uv run python 05-observability-evals/04_langsmith_evals.py
"""

import os
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import Client, evaluate
from langsmith.schemas import Example

from course_utils import evals, trace
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=2000)
judge_model = init_chat_model(f"anthropic:{MODEL}", max_tokens=4000)
HERE = Path(__file__).parent
retriever = HybridRetriever(chunk_documents(load_documents(HERE.parent / "02-rag" / "data" / "nimbus")))
HAS_LANGSMITH = bool(os.getenv("LANGSMITH_API_KEY"))
DATASET_NAME = "nimbus-support-eval"


# ---------------------------------------------------------------------------
# 1. The dataset: inputs, reference outputs, metadata
# ---------------------------------------------------------------------------
trace.step("1. A LangSmith dataset")

rows = evals.load_jsonl(HERE / "data" / "support_eval.jsonl")
# LangSmith examples have three parts. Keep them separate: the target only ever sees `inputs`.
examples = [{"inputs": {"question": r["question"]},
             "outputs": {"reference": r["reference"], "must_include": r["must_include"]},
             "metadata": {"id": r["id"], "category": r["category"]}} for r in rows]

if HAS_LANGSMITH:
    client = Client()
    if not client.has_dataset(dataset_name=DATASET_NAME):
        ds = client.create_dataset(DATASET_NAME, description="Nimbus help-centre questions (Phase 5)")
        client.create_examples(dataset_id=ds.id, examples=examples)
        print(f"  ✅ created dataset '{DATASET_NAME}' with {len(examples)} examples")
    else:
        print(f"  dataset '{DATASET_NAME}' already exists: reusing it (edit it in the UI to add examples)")
    data = DATASET_NAME
else:
    print("  ℹ️  No LANGSMITH_API_KEY: running locally (nothing is uploaded). To see this in the UI, do the\n"
          "     LangSmith setup from 03-langchain/README.md and run again.")
    # Locally, evaluate() accepts a list of Example objects. They're what LangSmith would store.
    dataset_id = uuid.uuid4()
    data = [Example(id=uuid.uuid4(), dataset_id=dataset_id, created_at=datetime.now(), **e) for e in examples]
# 💡 WHY a hosted dataset: the whole team runs experiments on the SAME examples, versions are kept
# (you can re-run an old experiment on today's dataset), and you can add a failing production trace
# to the dataset in two clicks (lesson 06 does that flow by hand).


# ---------------------------------------------------------------------------
# 2. Target and evaluators, LangSmith style
# ---------------------------------------------------------------------------
trace.step("2. Target and evaluators")

STRICT = """You are Nimbus's support assistant. Answer ONLY from the documents in <documents>.
- Cite the document id in square brackets after each fact, e.g. [pricing.md#2].
- If the documents don't contain the answer, say "I don't know based on our docs". Never guess.
- If documents disagree, trust the one with the most recent `updated` date. Be concise.""" 


# The target takes the example's INPUTS dict and returns an OUTPUTS dict.
def target(inputs: dict) -> dict:
    chunks = retriever.search(inputs["question"], k=4)
    ai = cheap.invoke([SystemMessage(STRICT), HumanMessage(f"{format_context(chunks)}\n\nQuestion: {inputs['question']}")])
    return {"answer": ai.text}


# Evaluators declare the arguments they want BY NAME: inputs, outputs, reference_outputs (also
# run / example for the full objects). LangSmith passes the matching ones. Return a bool, a number,
# or {"key", "score", "comment"}.
def must_include(outputs: dict, reference_outputs: dict) -> dict:
    answer = outputs["answer"].lower()
    missing = [g for g in reference_outputs["must_include"] if not any(p.lower() in answer for p in g)]
    return {"key": "must_include", "score": not missing, "comment": f"missing {missing}" if missing else ""}


_judge = evals.correctness_judge(judge_model)


def correct(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    # Reuse lesson 01's judge: it wants one example dict and one output dict.
    return _judge({"question": inputs["question"], "reference": reference_outputs["reference"]}, outputs)


# A SUMMARY evaluator sees the whole experiment at once: for metrics that aren't averages of
# per-example scores, like "how many answers were over 100 words".
def long_answers(outputs: list[dict]) -> dict:
    n = sum(len(o.get("answer", "").split()) > 100 for o in outputs)
    return {"key": "answers_over_100_words", "score": n}


# ---------------------------------------------------------------------------
# 3. Run an experiment with evaluate()
# ---------------------------------------------------------------------------
trace.step("3. evaluate(): one experiment")

results = evaluate(
    target,
    data=data,
    evaluators=[must_include, correct],
    summary_evaluators=[long_answers],
    experiment_prefix="rag-strict",                     # experiments are named <prefix>-<random suffix>
    metadata={"prompt": "strict", "model": "claude-haiku-5-5", "k": 4},   # filter/compare by these in the UI
    max_concurrency=4,
    **({} if HAS_LANGSMITH else {"upload_runs": False}),
)

# The results object is iterable: one row per example, with the run, the example and the scores.
scores: dict[str, list[float]] = {}
for row in results:
    ex_id = row["example"].metadata["id"]
    line = []
    for r in row["evaluation_results"]["results"]:
        scores.setdefault(r.key, []).append(float(r.score))
        line.append(f"{r.key}={'✔' if r.score else '✘'}")
    print(f"  {ex_id:<18} {'  '.join(line)}")
print("  averages:", {k: f"{sum(v) / len(v):.0%}" for k, v in scores.items()})
if HAS_LANGSMITH:
    print(f"\n  🔗 open the experiment in LangSmith: {results.experiment_name} (Datasets & Experiments → {DATASET_NAME})")
# In the UI you can click any example to see its full TRACE (retrieval, prompt, model call) next to
# its scores, and the judge's explanation as the score comment. That link between "this score is
# bad" and "here's exactly what happened" is the main reason to use a tool instead of a script.


# ---------------------------------------------------------------------------
# 4. What the UI adds (read this, then try it if you have an account)
# ---------------------------------------------------------------------------
trace.step("4. Beyond one experiment")
print("""  • Compare experiments: run this file again with a different prompt or model and a new
    experiment_prefix. In the dataset's page, select both → side-by-side view with regressions in red.
  • Pairwise experiments: evaluate((exp_a, exp_b), evaluators=[pairwise_fn]) runs a judge that picks
    the better output of two experiments (lesson 02 section 3, as a feature).
  • Repetitions: evaluate(..., num_repetitions=3) runs every example 3 times to measure noise.
  • Annotation queues: send runs to a human reviewer in the UI. Their labels become dataset examples
    or judge calibration data (lesson 02).
  • Online evaluators: rules that run a judge automatically on a SAMPLE of production traces
    (e.g. 10% of runs tagged "prod") and attach the score as feedback (lesson 06 does this by hand).
  • Tests in CI: LangSmith has a pytest integration that logs test results as an experiment
    (see the README's resources).""")

# ⚠️ GOTCHA: evaluate() calls your target with ONLY the inputs dict. If the target needs a config
# (a prompt version, a model), close over it (lesson 01's make_target) or put it in `metadata`,
# never in the dataset inputs, or your dataset stops being reusable.

# 🧪 TRY:
#   1. Set up LangSmith (03-langchain/README.md) and run this twice: once with STRICT, once with a
#      one-line prompt. Compare the two experiments in the UI. Which examples regressed?
#   2. Add num_repetitions=3. Which examples have unstable scores?
#   3. Write an evaluator with the `run` argument that scores latency:
#      (run.end_time - run.start_time).total_seconds() < 5.
#   4. In the UI, add a new example to the dataset from one of the experiment's traces.
