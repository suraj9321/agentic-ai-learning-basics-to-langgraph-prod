"""
🛠 Phase 5 mini-project: an eval suite for the Phase 4 "startup research analyst".

The analyst is a multi-agent graph that writes researched reports. How do you know a change made it
better? This suite runs it on a set of startup ideas and scores every report on:

  CODE CHECKS (free, exact)
    structure        required sections + a clear verdict (build / don't build / validate first)
    length           under 700 words (the analyst's own rubric)
    cites_sources    at least 3 source URLs
    sources_real     every URL in the report appears in the researchers' findings
                     (a URL the writer made up = a hallucinated citation)
  LLM JUDGES (Phase 5 lessons 01-02)
    faithful         the report's claims are supported by the findings (groundedness)
    useful           a founder could make a decision from it (rubric judge)
  TRAJECTORY / EFFICIENCY (lesson 03)
    plan_ok          3-4 questions with different angles, one researcher per question
    within_budget    cost under $0.50 per report

Run:
    uv run python 05-observability-evals/project/eval_startup_analyst.py --limit 1          # ~$0.30
    uv run python 05-observability-evals/project/eval_startup_analyst.py --name baseline    # all ideas, ~$0.90
    uv run python 05-observability-evals/project/eval_startup_analyst.py --compare results/a.json results/b.json
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.types import Command
from pydantic import BaseModel, Field

from course_utils import evals

load_dotenv(override=True)
HERE = Path(__file__).parent
ROOT = HERE.parent.parent
MODEL = os.getenv("MODEL", "claude-opus-5-5")
judge_model = init_chat_model(f"anthropic:{MODEL}", max_tokens=4000)
COST_BUDGET = 0.50


# ---------------------------------------------------------------------------
# Load the Phase 4 project as a module (its folder name has a hyphen, so no normal import)
# ---------------------------------------------------------------------------
def load_analyst():
    path = ROOT / "04-langgraph" / "project" / "startup_analyst.py"
    spec = importlib.util.spec_from_file_location("startup_analyst", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)   # 🐍 runs the file; its `if __name__ == "__main__"` part is skipped
    return module


class CostMeter(BaseCallbackHandler):
    """Adds up the cost of every model call in one run (one meter per run, so parallel runs don't mix)."""

    def __init__(self):
        self.cost, self.calls = 0.0, 0

    def on_llm_end(self, response, **kwargs):
        msg = getattr(response.generations[0][0], "message", None)
        if msg is not None:
            self.cost += evals.cost_of(msg)
            self.calls += 1


def make_target(analyst):
    def target(example: dict) -> dict:
        graph = analyst.build_graph()
        meter = CostMeter()
        config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [meter], "max_concurrency": 4}
        state = graph.invoke({"idea": example["idea"]}, config)
        while "__interrupt__" in state:          # the plan-approval interrupt: auto-approve in evals
            state = graph.invoke(Command(resume="ok"), config)
        findings = "\n\n".join(f"## {f['angle']}: {f['question']}\n{f['notes']}" for f in state["findings"])
        print(f"   ✔ {example['id']}: {meter.calls} model calls, ${meter.cost:.3f}", flush=True)
        return {"answer": state["report"], "plan": state["plan"], "findings": findings, "documents": findings,
                "revisions": state.get("revisions", 0), "critique_passed": state["critique"]["passed"],
                "model_calls": meter.calls, "cost": meter.cost}
    return target


# ---------------------------------------------------------------------------
# Code evaluators
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _urls(text: str) -> set[str]:
    return {u.rstrip(".,;:").rstrip("/") for u in URL_RE.findall(text)}


# A flexible pattern for the verdict. Our first version looked for the exact phrase "validate first"
# and failed a report that said "The verdict is to validate demand first": a false FAIL, found only
# by reading the report (lesson 01's warning about brittle keyword checks, in real life).
VERDICT_RE = re.compile(r"(don'?t|do not) build|validat\w*[^.\n]{0,40}\bfirst\b|verdict[^.\n]{0,40}\bbuild\b")


def structure(example: dict, output: dict) -> dict:
    report = output["answer"].lower()
    missing = [s for s in ["biggest risks", "next 3 steps"] if s not in report]
    verdict = bool(VERDICT_RE.search(report[:1500]))   # the verdict belongs in the executive summary
    if not verdict:
        missing.append("a clear verdict")
    return {"key": "structure", "score": not missing, "comment": f"missing: {missing}" if missing else ""}


def length(example: dict, output: dict) -> dict:
    words = len(output["answer"].split())
    return {"key": "length", "score": words <= 700, "comment": f"{words} words"}


def cites_sources(example: dict, output: dict) -> dict:
    n = len(_urls(output["answer"]))
    return {"key": "cites_sources", "score": n >= 3, "comment": f"{n} distinct URLs"}


def sources_real(example: dict, output: dict) -> dict:
    """Every URL the writer cites must come from a researcher's findings."""
    cited, found = _urls(output["answer"]), _urls(output["findings"])
    invented = sorted(u for u in cited if u not in found)
    score = 1 - len(invented) / len(cited) if cited else 0.0
    return {"key": "sources_real", "score": score, "comment": f"not in findings: {invented}" if invented else ""}


def plan_ok(example: dict, output: dict) -> dict:
    angles = [q["angle"] for q in output["plan"]]
    ok = 3 <= len(angles) <= 4 and len(set(angles)) == len(angles)
    return {"key": "plan_ok", "score": ok, "comment": f"angles: {angles}"}


def within_budget(example: dict, output: dict) -> dict:
    return {"key": "within_budget", "score": output["cost"] <= COST_BUDGET,
            "comment": f"${output['cost']:.3f}, {output['model_calls']} calls, {output['revisions']} revisions"}


# ---------------------------------------------------------------------------
# LLM judges
# ---------------------------------------------------------------------------
faithful = evals.groundedness_judge(judge_model, key="faithful")   # report vs findings


class Usefulness(BaseModel):
    explanation: str = Field(description="What a founder could and couldn't decide from this report")
    verdict: Literal["USEFUL", "NOT_USEFUL"]


_useful_judge = judge_model.with_structured_output(Usefulness, method="json_schema")


def useful(example: dict, output: dict) -> dict:
    u = _useful_judge.invoke(
        f"A founder is deciding whether to build: {example['idea']}\n\nResearch report:\n{output['answer']}\n\n"
        "USEFUL only if ALL are true: (1) the verdict follows from the evidence, (2) it names specific "
        "competitors or market numbers, not generic statements, (3) the next steps are concrete enough to "
        "start this week. Explain first, then give the verdict.")
    return {"key": "useful", "score": u.verdict == "USEFUL", "comment": u.explanation}


EVALUATORS = [structure, length, cites_sources, sources_real, plan_ok, within_budget, faithful, useful]


def main():
    parser = argparse.ArgumentParser(description="Eval suite for the Phase 4 startup analyst")
    parser.add_argument("--limit", type=int, help="only the first N ideas")
    parser.add_argument("--name", default="analyst", help="experiment name (e.g. baseline, sonnet-writer)")
    parser.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="compare two saved runs")
    args = parser.parse_args()

    if args.compare:
        a, b = (json.loads(Path(p).read_text()) for p in args.compare)
        evals.compare(a, b)
        return

    ideas = evals.load_jsonl(HERE / "ideas.jsonl")[: args.limit]
    analyst = load_analyst()
    print(f"🧪 running the analyst on {len(ideas)} idea(s) (in parallel), then {len(EVALUATORS)} evaluators...")
    exp = evals.run_experiment(args.name, make_target(analyst), ideas, EVALUATORS, max_workers=3,
                               metadata={"model": MODEL, "researcher": "claude-haiku-5-5"})
    evals.show(exp)
    path = evals.save(exp, HERE / "results")
    print(f"💾 {path.relative_to(ROOT)}   compare later with --compare {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path} <other.json>")


if __name__ == "__main__":
    sys.exit(main())
