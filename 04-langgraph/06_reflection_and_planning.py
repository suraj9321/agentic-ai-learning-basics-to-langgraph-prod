"""
Lesson 06: Loops that think: reflection (evaluator-optimizer) and plan-and-execute.

What you'll learn:
  - Reflection: a writer and a critic in a loop, with a rubric and a round limit
  - Plan-and-execute: a planner writes steps, an executor agent does them one at a time,
    a replanner decides "done" or "change the plan"
  - When each pattern is worth its extra model calls (and when a plain agent is enough)

Run:  uv run python 04-langgraph/06_reflection_and_planning.py
"""

import operator
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from course_utils import trace
from course_utils import tools as course_tools
from course_utils.lc_trace import Tracer
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
smart = init_chat_model(f"anthropic:{MODEL}", max_tokens=16000)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=4000)
CONFIG = {"callbacks": [Tracer()]}


# ---------------------------------------------------------------------------
# 1. Reflection: writer ⇄ critic
# ---------------------------------------------------------------------------
trace.step("1. Reflection: write → critique → rewrite")

RUBRIC = """1. Under 120 words.
2. Opens with the reader's problem, not with "I" or "We".
3. Mentions ONE concrete, believable benefit (a number or a specific outcome).
4. Addresses confidentiality, since the reader is a law firm.
5. Ends with a single low-effort call to action (a question, not a link)."""


class Critique(BaseModel):
    passed: bool = Field(description="True only if EVERY rubric item is met")
    failed_items: list[int] = Field(description="Numbers of the rubric items that are not met")
    feedback: str = Field(description="Specific, actionable fixes. Empty if passed.")


class EmailState(TypedDict, total=False):
    brief: str
    draft: str
    critique: Critique
    rounds: int


def write(state: EmailState) -> dict:
    if state.get("critique"):   # a rewrite: give the writer its last draft AND the feedback
        prompt = (f"Rewrite this cold email to fix the feedback. Reply with the email only.\n\n"
                  f"Draft:\n{state['draft']}\n\nFeedback:\n{state['critique']['feedback']}")
    else:
        prompt = f"Write a cold email. Reply with the email only.\n{state['brief']}"
    return {"draft": cheap.invoke(prompt).text, "rounds": state.get("rounds", 0) + 1}


critic_llm = smart.with_structured_output(Critique, method="json_schema")


def critique(state: EmailState) -> dict:
    c = critic_llm.invoke(f"Grade this cold email strictly against the rubric.\n\nRubric:\n{RUBRIC}\n\n"
                          f"Email:\n{state['draft']}")
    print(f"   🧑‍⚖️ round {state['rounds']}: passed={c.passed} failed={c.failed_items} "
          f"({len(state['draft'].split())} words)")
    return {"critique": c.model_dump()}   # a dict in the state (lesson 04's GOTCHA)


def good_enough(state: EmailState) -> Literal["write", "__end__"]:
    if state["critique"]["passed"] or state["rounds"] >= 3:   # ALWAYS cap the loop
        return END
    return "write"


g = StateGraph(EmailState)
g.add_node("write", write)
g.add_node("critique", critique)
g.add_edge(START, "write")
g.add_edge("write", "critique")
g.add_conditional_edges("critique", good_enough)
reflect = g.compile()
out = reflect.invoke({"brief": "From: founder of an AI meeting-notes startup. To: a managing partner at a "
                               "50-lawyer firm. Goal: a 15-minute call."}, CONFIG)
print(f"\n✉️  after {out['rounds']} round(s), passed={out['critique']['passed']}:\n{out['draft']}")
# 💡 WHY a separate critic: models are better at checking against a rubric than at following
# five rules while writing. The writer is cheap (Haiku); the critic is the smart model, because
# judging is the hard part. Each round costs 2 calls, so cap it.
# ⚠️ GOTCHA: a critic with a vague rubric ("is it good?") almost never says passed, or always
# does. Make every rubric item checkable, like a unit test. Phase 5 uses the same idea for
# LLM-as-judge evals.


# ---------------------------------------------------------------------------
# 2. Plan-and-execute
# ---------------------------------------------------------------------------
trace.step("2. Plan → execute one step → replan → ...")

NIMBUS = Path(__file__).parent.parent / "02-rag" / "data" / "nimbus"
retriever = HybridRetriever(chunk_documents(load_documents(NIMBUS)))


@tool
def search_help_center(query: str) -> str:
    """Search Nimbus's help centre (pricing, billing, refunds, security, integrations,
    troubleshooting). Use short, specific queries, one topic per search."""
    return format_context(retriever.search(query, k=4))


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '(99 + 2 * 8) * 12'. Use for ALL maths."""
    return course_tools.calculator(expression)


# The EXECUTOR: a small ReAct agent (lesson 02) that does ONE step at a time.
executor = create_agent(cheap, tools=[search_help_center, calculator],
                        system_prompt="You complete ONE step of a larger plan. Use the tools. "
                                      "Reply with the result of the step in 1-3 sentences, with numbers.")


class Plan(BaseModel):
    steps: list[str] = Field(description="Short, concrete steps. Each one answerable with a search or a calculation.")


class Replan(BaseModel):
    done: bool = Field(description="True if the results already answer the question")
    final_answer: str = Field(description="The answer to the question if done, else empty")
    remaining_steps: list[str] = Field(description="Updated steps still to do, if not done")


class PlanState(TypedDict, total=False):
    question: str
    steps: list[str]
    results: Annotated[list[str], operator.add]   # "step → result" lines, appended
    answer: str


def plan(state: PlanState) -> dict:
    p = smart.with_structured_output(Plan, method="json_schema").invoke(
        f"Make a step-by-step plan (max 4 steps) to answer this question about Nimbus, a SaaS product. "
        f"Steps can search Nimbus's help centre or calculate.\nQuestion: {state['question']}")
    print("   📋 plan:", *[f"\n      {i + 1}. {s}" for i, s in enumerate(p.steps)])
    return {"steps": p.steps}


def execute(state: PlanState) -> dict:
    step = state["steps"][0]
    context = "\n".join(state.get("results", [])) or "(none yet)"
    r = executor.invoke({"messages": [{"role": "user", "content":
                                       f"Results so far:\n{context}\n\nYour step: {step}"}]})
    result = r["messages"][-1].text
    print(f"   ▶ {step}\n     → {result[:160]}")
    return {"results": [f"{step} → {result}"], "steps": state["steps"][1:]}


def replan(state: PlanState) -> dict:
    r = smart.with_structured_output(Replan, method="json_schema").invoke(
        f"Question: {state['question']}\n\nDone so far:\n" + "\n".join(state["results"]) +
        f"\n\nPlanned next: {state['steps']}\n\nIf you can answer now, set done=true and write the final "
        "answer. Otherwise return the remaining steps (you may change them).")
    if r.done or len(state["results"]) >= 6:   # cap: max 6 executed steps
        return {"answer": r.final_answer or "Stopped: step limit reached.", "steps": []}
    return {"steps": r.remaining_steps}


def after_replan(state: PlanState) -> Literal["execute", "__end__"]:
    return "execute" if state["steps"] else END


p = StateGraph(PlanState)
p.add_node("plan", plan)
p.add_node("execute", execute)
p.add_node("replan", replan)
p.add_edge(START, "plan")
p.add_edge("plan", "execute")
p.add_edge("execute", "replan")
p.add_conditional_edges("replan", after_replan)
planner = p.compile()
q = ("We're a team of 12 people. What would Nimbus Pro cost us for a year if we pay annually, "
     "and does any plan meet our need for HIPAA compliance?")
res = planner.invoke({"question": q, "results": []}, {"callbacks": []})   # tracer off: watch the ▶ lines
print(f"\n✅ {res['answer']}")
# 💡 WHY plan first: on long tasks a ReAct agent can lose the thread. A written plan keeps it on
# track, the steps can use a cheaper model, and the plan itself is something a human can approve
# (an interrupt after "plan", lesson 04). The cost: more calls, and a plan made before seeing any
# data can be wrong, which is why the replanner exists.
# When is a plain agent (lesson 02) enough? When the task takes a few tool calls. Reach for
# plan-and-execute when tasks take many steps or need to be reviewed before they run.

trace.show_totals("Lesson 06 totals (section 2 ran without the tracer, so it isn't counted)")

# 🧪 TRY:
#   1. Remove rubric item 5 and run section 1 again. Does it pass in fewer rounds?
#   2. Use `cheap` as the critic. Is it stricter or more lenient? (Phase 5 measures this properly.)
#   3. Ask the planner something the help centre can't answer ("Who is Nimbus's CEO?"). What does
#      the replanner do? Does the step limit kick in?
#   4. Add an interrupt after "plan" so a human can edit the steps before anything runs.
