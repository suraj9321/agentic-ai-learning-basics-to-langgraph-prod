"""
Lesson 05: Workflow patterns: chaining, routing, parallel fan-out, map-reduce.

These are the patterns from Anthropic's "Building effective agents" (see the README), built in
LangGraph. They're WORKFLOWS: your code decides the path, and LLMs do the steps. Start with
these before reaching for a fully autonomous agent: they're cheaper, faster and easier to test.

What you'll learn:
  - Prompt chaining with a gate: step 1 → check in code → step 2 (or retry step 1)
  - Routing with Command(goto=...): a node decides where to go next, no routing function needed
  - Parallel fan-out ("sectioning"): several nodes run at once, then a node combines them
  - Map-reduce with Send: run one node per item in a list whose length you don't know in advance

Run:  uv run python 04-langgraph/05_workflow_patterns.py
"""

import operator
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import BaseModel

from course_utils import trace
from course_utils.lc_trace import Tracer
from course_utils.rag import load_documents

load_dotenv(override=True)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=2000)
CONFIG = {"callbacks": [Tracer()]}
NIMBUS = Path(__file__).parent.parent / "02-rag" / "data" / "nimbus"


# ---------------------------------------------------------------------------
# 1. Prompt chaining with a gate
# ---------------------------------------------------------------------------
trace.step("1. Chaining: pitch → gate (code) → tweets")


class PitchState(TypedDict, total=False):
    idea: str
    pitch: str
    attempts: int
    tweets: str


def write_pitch(state: PitchState) -> dict:
    pitch = cheap.invoke(f"Write a one-sentence pitch (max 20 words) for this startup: {state['idea']}. "
                         "Reply with the sentence only.").text.strip()
    return {"pitch": pitch, "attempts": state.get("attempts", 0) + 1}


def gate(state: PitchState) -> Literal["write_tweets", "write_pitch", "__end__"]:
    words = len(state["pitch"].split())
    print(f"   🚦 gate: {words} words, attempt {state['attempts']}")
    if words <= 20:
        return "write_tweets"
    return "write_pitch" if state["attempts"] < 3 else END   # retry, but not forever


def write_tweets(state: PitchState) -> dict:
    return {"tweets": cheap.invoke(f"Write 2 launch tweets based on this pitch: {state['pitch']}").text}


g = StateGraph(PitchState)
g.add_node("write_pitch", write_pitch)
g.add_node("write_tweets", write_tweets)
g.add_edge(START, "write_pitch")
g.add_conditional_edges("write_pitch", gate)
g.add_edge("write_tweets", END)
out = g.compile().invoke({"idea": "AI meeting notes for law firms, with privilege-aware redaction"}, CONFIG)
print(f"\n📣 {out['pitch']}\n{out['tweets']}")
# 💡 WHY a gate in code: checks you can write in code (length, valid JSON, contains a citation, a
# number is in range) are free and 100% reliable. Save LLM-as-judge for what code can't check.


# ---------------------------------------------------------------------------
# 2. Routing with Command(goto=...)
# ---------------------------------------------------------------------------
trace.step("2. Routing: a node that picks the next node")


class Route(BaseModel):
    expert: Literal["pricing", "technical", "general"]


class QAState(TypedDict, total=False):
    question: str
    expert: str
    answer: str


router_llm = cheap.with_structured_output(Route, method="json_schema")


# Lesson 01 routed with add_conditional_edges + a routing function. Alternative: the node itself
# returns Command(update=..., goto=...): it updates the state AND says where to go next.
# The return type Command[Literal[...]] tells LangGraph the possible destinations (for drawing
# and validation).
def route_question(state: QAState) -> Command[Literal["pricing", "technical", "general"]]:
    expert = router_llm.invoke(f"Which expert should answer this Nimbus customer question? {state['question']}").expert
    return Command(update={"expert": expert}, goto=expert)


def expert_node(persona: str):
    def node(state: QAState) -> dict:
        return {"answer": cheap.invoke(f"You are Nimbus's {persona}. Answer in 2 sentences: {state['question']}").text}
    return node


r = StateGraph(QAState)
r.add_node("route", route_question)
r.add_node("pricing", expert_node("pricing specialist"))
r.add_node("technical", expert_node("senior support engineer"))
r.add_node("general", expert_node("friendly support agent"))
r.add_edge(START, "route")
for name in ["pricing", "technical", "general"]:
    r.add_edge(name, END)
router = r.compile()
for q in ["Is there a discount for nonprofits?", "The Zoom bot never joins my meetings, why?"]:
    res = router.invoke({"question": q}, CONFIG)
    print(f"\n❓ {q}\n🧭 → {res['expert']}: {res['answer']}")
# Conditional edge or Command? Use a conditional edge when the decision only READS the state.
# Use Command when the node computes something AND decides (here: one LLM call does both),
# and for handoffs between agents (lesson 07).
# 💡 WHY route at all: each expert gets a short, focused prompt (and could use a different model
# or tools). One giant "you are an expert in everything" prompt does each job worse.


# ---------------------------------------------------------------------------
# 3. Parallel fan-out ("sectioning")
# ---------------------------------------------------------------------------
trace.step("3. Parallel: three reviewers at once, then combine")


class ReviewState(TypedDict, total=False):
    plan: str
    reviews: Annotated[list[str], operator.add]   # reducer: parallel nodes APPEND (lesson 01)
    verdict: str


def reviewer(angle: str):
    def node(state: ReviewState) -> dict:
        text = cheap.invoke(f"Review this startup plan ONLY from the {angle} angle. 2 bullet points.\n"
                            f"Plan: {state['plan']}").text
        return {"reviews": [f"## {angle}\n{text}"]}
    return node


def combine(state: ReviewState) -> dict:
    joined = "\n\n".join(state["reviews"])
    return {"verdict": cheap.invoke(f"Three reviews of a plan:\n{joined}\n\nGive a one-paragraph verdict.").text}


p = StateGraph(ReviewState)
for angle in ["legal/compliance", "cost", "go-to-market"]:
    p.add_node(angle, reviewer(angle))
    p.add_edge(START, angle)          # all three start in the SAME step → they run in parallel
    p.add_edge(angle, "combine")      # combine waits until all three are done
p.add_node("combine", combine)
p.add_edge("combine", END)
start = time.perf_counter()
res = p.compile().invoke({"plan": "Sell AI meeting notes to law firms at $30/seat/month, cloud-hosted, "
                                  "launch via LinkedIn ads.", "reviews": []}, CONFIG)
print(f"\n⏱  {time.perf_counter() - start:.1f}s for 4 model calls (3 of them in parallel)")
print(f"⚖️  {res['verdict']}")
# 💡 WHY: independent sub-tasks in parallel = lower latency. It's Phase 1 lesson 07's
# asyncio.gather, as edges. Each reviewer also gets a narrow prompt and does a better job.


# ---------------------------------------------------------------------------
# 4. Map-reduce with Send: one node run per item
# ---------------------------------------------------------------------------
trace.step("4. Map-reduce with Send()")

# Section 3 had a FIXED number of branches (3 edges). What if the number comes from the data,
# like "summarise every document in this folder"? Send(node, payload) starts one run of `node`
# per payload, in parallel. Each run gets ITS OWN small input, not the whole state.


class DocsState(TypedDict, total=False):
    docs: list[dict]
    summaries: Annotated[list[str], operator.add]
    overview: str


class OneDoc(TypedDict):          # what each mapped run receives
    doc: dict


def fan_out(state: DocsState) -> list[Send]:
    # A routing function that returns a LIST OF Send = "run summarise once per document"
    return [Send("summarise", {"doc": d}) for d in state["docs"]]


def summarise(state: OneDoc) -> dict:
    d = state["doc"]
    text = cheap.invoke(f"Summarise this help-centre page in one sentence:\n{d['text'][:3000]}").text
    return {"summaries": [f"- {d['source']}: {text}"]}   # merged into the parent state by the reducer


def reduce_summaries(state: DocsState) -> dict:
    joined = "\n".join(sorted(state["summaries"]))
    return {"overview": cheap.invoke(f"These are one-line summaries of a help centre:\n{joined}\n\n"
                                     "What are the 3 biggest gaps a new customer might hit? Be brief.").text}


m = StateGraph(DocsState)
m.add_node("summarise", summarise)
m.add_node("reduce", reduce_summaries)
m.add_conditional_edges(START, fan_out, ["summarise"])   # 3rd argument: the possible destinations
m.add_edge("summarise", "reduce")
m.add_edge("reduce", END)
docs = load_documents(NIMBUS)
res = m.compile().invoke({"docs": docs, "summaries": []}, {**CONFIG, "max_concurrency": 4})
print("\n" + "\n".join(sorted(res["summaries"])))
print(f"\n🧩 {res['overview']}")
# max_concurrency=4: at most 4 summarise runs at once (rate limits!). Phase 1 lesson 07 did this
# with an asyncio.Semaphore.
# ⚠️ GOTCHA: results arrive in COMPLETION order, not input order. Sort them, or include an index.
# The same Send pattern powers "orchestrator-workers": an LLM writes the list of sub-tasks, and
# Send runs a worker per sub-task. You'll build that in the project.

trace.show_totals("Lesson 05 totals")

# 🧪 TRY:
#   1. Change the gate in section 1 to max 8 words. How many attempts does it take? What happens
#      after 3 failures, and what would a user see?
#   2. Add a "refunds" expert to section 2. What do you need to change? (Route, the node, the
#      Command's Literal, and an edge.)
#   3. In section 3, make one reviewer raise an exception. Does combine still run?
#   4. In section 4, set max_concurrency=1 and time it. Then 7.
