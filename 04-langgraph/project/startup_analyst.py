"""
🛠 Phase 4 mini-project: a multi-agent "startup research analyst".

Give it a startup idea. It:
  1. PLANS      a lead analyst (smart model) splits the idea into 3-4 research questions
  2. ASKS YOU   to approve or edit the plan (interrupt: the run pauses until you answer)
  3. RESEARCHES one researcher agent per question, IN PARALLEL (Send), each with web search
  4. WRITES     a report with sources (smart model)
  5. CRITIQUES  against a rubric, and rewrites (max 2 rounds) (reflection, lesson 06)
  6. SAVES      the report as markdown in ./workspace

Uses: StateGraph, reducers, Send (map-reduce), interrupt + Command(resume), a checkpointer,
custom streaming for progress, create_agent researchers as workers, structured output.

Run:
    uv run python 04-langgraph/project/startup_analyst.py "AI meeting notes for law firms"
    uv run python 04-langgraph/project/startup_analyst.py --yes "..."     # auto-approve the plan
Tip: set TRACE=brief in your .env file to keep the output readable (one line per model call).
Cost: ~$0.10–0.30 per report with the default models (web searches are $10 per 1,000).
"""

import operator
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from course_utils import trace
from course_utils.lc_trace import Tracer

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
smart = init_chat_model(f"anthropic:{MODEL}", max_tokens=16000)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=8000)
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)
MAX_REVISIONS = 2

# Anthropic's server-side web search (Phase 3 project). It runs on Anthropic's servers: no tool
# code here. ⚠️ GOTCHA: Haiku 5.5 needs the older `web_search_20250305`. With the newer
# `web_search_20260209` it fails SILENTLY: no error, the model just says it couldn't search.
WEB_SEARCH = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}


# ===========================================================================
# State and schemas
# ===========================================================================
class Question(BaseModel):
    angle: Literal["market", "competitors", "customers", "risks", "technology", "business model"]
    question: str = Field(description="A specific question a web search can answer")


class ResearchPlan(BaseModel):
    questions: list[Question] = Field(description="3 or 4 questions, each a different angle")


class Critique(BaseModel):
    passed: bool = Field(description="True only if every rubric item is met")
    feedback: str = Field(description="Specific fixes, or empty if passed")


class AnalystState(TypedDict, total=False):
    idea: str
    plan: list[dict]                                   # [{"angle": ..., "question": ...}]
    findings: Annotated[list[dict], operator.add]      # appended by parallel researchers
    report: str
    critique: dict
    revisions: int
    report_path: str


class ResearchTask(TypedDict):                         # what each parallel researcher receives
    idea: str
    angle: str
    question: str


def progress(text: str) -> None:
    get_stream_writer()({"progress": text})            # shown by main() as it happens


# ===========================================================================
# Nodes
# ===========================================================================
def plan(state: AnalystState) -> dict:
    progress("📋 planning the research...")
    p = smart.with_structured_output(ResearchPlan, method="json_schema").invoke(
        f"You lead a startup research team. Startup idea: {state['idea']}\n"
        "Write 3-4 research questions, each from a different angle, that would most help a founder "
        "decide whether to build this. Make each answerable with a few web searches.")
    return {"plan": [q.model_dump() for q in p.questions]}


def review_plan(state: AnalystState) -> dict:
    # Pause for a human. Resume value: "ok", or a replacement list of questions.
    answer = interrupt({"plan": state["plan"]})
    if answer == "ok":
        return {}
    return {"plan": [{"angle": "market", "question": q} for q in answer]}


def assign_researchers(state: AnalystState) -> list[Send]:
    # Map step: one researcher run per question, all in parallel.
    return [Send("research", {"idea": state["idea"], **q}) for q in state["plan"]]


researcher = create_agent(
    cheap, tools=[WEB_SEARCH],
    system_prompt="You are a startup researcher. Use web search (at most 3 searches). Reply with 4-6 bullet "
                  "points of concrete findings (numbers, names, dates), each ending with its source URL "
                  "in parentheses. Say clearly when you couldn't find something. No intro, no conclusion.")


def research(task: ResearchTask) -> dict:
    progress(f"🔎 [{task['angle']}] {task['question']}")
    r = researcher.invoke({"messages": [{"role": "user", "content":
                                         f"Startup idea: {task['idea']}\nResearch question: {task['question']}"}]})
    progress(f"✔ [{task['angle']}] done")
    return {"findings": [{"angle": task["angle"], "question": task["question"], "notes": r["messages"][-1].text}]}


RUBRIC = """1. Starts with a 3-sentence executive summary and a clear verdict: build / don't build / validate first.
2. Every factual claim with a number has a source URL from the findings.
3. Has a section per research angle, plus "Biggest risks" and "Next 3 steps".
4. Says where the research found nothing, instead of guessing.
5. Under 700 words."""


def write_report(state: AnalystState) -> dict:
    findings = "\n\n".join(f"## {f['angle']}: {f['question']}\n{f['notes']}"
                           for f in sorted(state["findings"], key=lambda f: f["angle"]))
    if state.get("critique"):
        progress(f"✏️  revising the report (round {state.get('revisions', 0) + 1})")
        prompt = (f"Revise this report to fix the feedback. Use only the findings.\n\nFeedback:\n"
                  f"{state['critique']['feedback']}\n\nReport:\n{state['report']}\n\nFindings:\n{findings}")
    else:
        progress("✍️  writing the report")
        prompt = (f"Write a startup research report in markdown for this idea: {state['idea']}\n"
                  f"Follow this rubric:\n{RUBRIC}\n\nUse ONLY these findings:\n{findings}")
    return {"report": smart.invoke(prompt).text, "revisions": state.get("revisions", 0) + (1 if state.get("critique") else 0)}


def critique(state: AnalystState) -> dict:
    c = smart.with_structured_output(Critique, method="json_schema").invoke(
        f"Grade this report strictly against the rubric.\n\nRubric:\n{RUBRIC}\n\nReport:\n{state['report']}")
    progress(f"🧑‍⚖️ critique: {'passed ✅' if c.passed else 'needs work: ' + c.feedback[:120]}")
    return {"critique": c.model_dump()}


def after_critique(state: AnalystState) -> Literal["write_report", "save"]:
    if state["critique"]["passed"] or state.get("revisions", 0) >= MAX_REVISIONS:
        return "save"
    return "write_report"


def save(state: AnalystState) -> dict:
    slug = re.sub(r"[^a-z0-9]+", "-", state["idea"].lower()).strip("-")[:50] or "report"
    path = WORKSPACE / f"{slug}.md"
    path.write_text(state["report"], encoding="utf-8")
    progress(f"💾 saved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    return {"report_path": str(path)}


# ===========================================================================
# The graph
# ===========================================================================
def build_graph():
    g = StateGraph(AnalystState)
    g.add_node("plan", plan)
    g.add_node("review_plan", review_plan)
    g.add_node("research", research)
    g.add_node("write_report", write_report)
    g.add_node("critique", critique)
    g.add_node("save", save)
    g.add_edge(START, "plan")
    g.add_edge("plan", "review_plan")
    g.add_conditional_edges("review_plan", assign_researchers, ["research"])
    g.add_edge("research", "write_report")       # waits for ALL researchers
    g.add_edge("write_report", "critique")
    g.add_conditional_edges("critique", after_critique)
    g.add_edge("save", END)
    return g.compile(checkpointer=InMemorySaver())


def ask_human(plan_: list[dict], auto_yes: bool):
    print("\n📋 Research plan:")
    for i, q in enumerate(plan_, 1):
        print(f"   {i}. [{q['angle']}] {q['question']}")
    if auto_yes:
        print("   (--yes: approved automatically)")
        return "ok"
    answer = input("\nPress Enter to approve, or type your own questions separated by ';' → ").strip()
    return "ok" if not answer else [q.strip() for q in answer.split(";") if q.strip()]


def main():
    args = [a for a in sys.argv[1:] if a != "--yes"]
    auto_yes = "--yes" in sys.argv
    idea = " ".join(args) or input("Startup idea: ").strip()
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [Tracer()],
              "max_concurrency": 4}

    inputs: dict | Command = {"idea": idea}
    while True:   # each pass runs until the graph ends or pauses at an interrupt
        paused = None
        for chunk in graph.stream(inputs, config, stream_mode=["custom", "updates"], version="v2"):
            if chunk["type"] == "custom":
                print(f"   {chunk['data']['progress']}")
            elif chunk["type"] == "updates" and "__interrupt__" in chunk["data"]:
                paused = chunk["data"]["__interrupt__"][0].value
        if paused is None:
            break
        inputs = Command(resume=ask_human(paused["plan"], auto_yes))

    final = graph.get_state(config).values
    print(f"\n{'=' * 80}\n{final['report']}\n{'=' * 80}")
    print(f"📄 {final['report_path']}  (revisions: {final.get('revisions', 0)}, "
          f"critique passed: {final['critique']['passed']})")
    trace.show_totals("Startup analyst")


if __name__ == "__main__":
    main()
