"""
Lesson 01: LangGraph basics: state, nodes, edges, reducers, conditional routing.

What you'll learn:
  - A graph = STATE (a typed dict) + NODES (functions that return state updates) + EDGES
  - Reducers: how an update is merged into the state (overwrite vs append vs add_messages)
  - Conditional edges: routing with plain Python
  - A real LLM workflow: ticket triage (classify → route → draft a reply)

Sections 1–3 use no LLM at all (free): LangGraph is just a way to run functions in an order
you control, with a shared state. Section 4 adds the model.

Run:  uv run python 04-langgraph/01_graph_basics.py
"""

import operator
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from course_utils import trace
from course_utils.lc_trace import Tracer

load_dotenv(override=True)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=4000)
# Pass callbacks when you invoke the GRAPH: they reach every model call inside every node.
# (Lesson 04 shows why you shouldn't pass config= to models inside nodes.)
CONFIG = {"callbacks": [Tracer()]}


# ---------------------------------------------------------------------------
# 1. The smallest graph: state, nodes, edges
# ---------------------------------------------------------------------------
trace.step("1. State + nodes + edges")


# 🐍 PYTHON NOTE: TypedDict describes the KEYS and value types of a plain dict. At runtime the
# state is an ordinary dict ({"text": ..., "words": ...}); the class is for you and your editor.
class TextState(TypedDict):
    text: str
    words: int
    shout: str


# A NODE is a plain function: it receives the whole state and returns ONLY the keys it changes.
def count_words(state: TextState) -> dict:
    return {"words": len(state["text"].split())}


def make_loud(state: TextState) -> dict:
    return {"shout": state["text"].upper() + "!"}


builder = StateGraph(TextState)          # 1) say what the state looks like
builder.add_node("count_words", count_words)   # 2) add nodes (name → function)
builder.add_node("make_loud", make_loud)
builder.add_edge(START, "count_words")   # 3) wire them: START → count_words → make_loud → END
builder.add_edge("count_words", "make_loud")
builder.add_edge("make_loud", END)
graph = builder.compile()                # 4) compile: checks the wiring, returns a Runnable

print(graph.invoke({"text": "langgraph is just functions and a dict"}))
# invoke() returns the FINAL STATE: every key, after every node has run.

# stream_mode="updates" yields what each node returned, one node at a time. This is the best
# way to see a graph run, and you'll use it constantly.
for update in graph.stream({"text": "hello graph"}, stream_mode="updates"):
    print("  update:", update)

# The graph can draw itself. Paste this into https://mermaid.live (or a ```mermaid block in a
# markdown file in VS Code) to see the picture.
print(graph.get_graph().draw_mermaid())
# 💡 WHY: in Phase 1 the order of steps was hidden in a while-loop. In a graph, the order is
# DATA: you can draw it, test each node alone, pause between nodes (lesson 04) and resume.


# ---------------------------------------------------------------------------
# 2. Reducers: how updates are merged into the state
# ---------------------------------------------------------------------------
trace.step("2. Reducers: overwrite vs append")


# By default a node's update OVERWRITES the key. A reducer changes that. Annotated[type, fn] attaches
# the function LangGraph uses to merge: new_value = fn(old_value, update).
# 🐍 PYTHON NOTE: Annotated[list[str], operator.add] is still "a list of str" for type checkers;
# the extra item is metadata that libraries can read. operator.add(a, b) is just a + b.
class LogState(TypedDict):
    last: str                                   # no reducer → overwrite
    log: Annotated[list[str], operator.add]     # reducer → old + new (append)


def step_a(state: LogState) -> dict:
    return {"last": "a", "log": ["a ran"]}


def step_b(state: LogState) -> dict:
    return {"last": "b", "log": ["b ran"]}


b = StateGraph(LogState)
b.add_node("a", step_a)
b.add_node("b", step_b)
b.add_edge(START, "a")
b.add_edge("a", "b")
b.add_edge("b", END)
print(b.compile().invoke({"last": "", "log": ["start"]}))
# → last == "b" (overwritten), log == ["start", "a ran", "b ran"] (appended)

# Reducers matter most for PARALLEL nodes. Two nodes that both start from START run in the same
# "super-step". If they write the same key with no reducer, LangGraph can't know which one wins:
class NoReducer(TypedDict):
    result: str


p = StateGraph(NoReducer)
p.add_node("left", lambda s: {"result": "left"})
p.add_node("right", lambda s: {"result": "right"})
p.add_edge(START, "left")
p.add_edge(START, "right")     # two edges from START = fan-out: left and right run in parallel
p.add_edge("left", END)
p.add_edge("right", END)
try:
    p.compile().invoke({"result": ""})
except InvalidUpdateError as e:
    print("❌ InvalidUpdateError:", str(e).splitlines()[0])
# ⚠️ GOTCHA: "Can receive only one value per step" means two parallel nodes wrote the same key.
# Fix: give the key a reducer (Annotated[list, operator.add]) so both updates are kept.


# ---------------------------------------------------------------------------
# 3. Conditional edges: routing in plain Python
# ---------------------------------------------------------------------------
trace.step("3. Conditional edges")


class NumberState(TypedDict):
    n: int
    path: Annotated[list[str], operator.add]


def check(state: NumberState) -> dict:
    return {"path": ["check"]}


def even(state: NumberState) -> dict:
    return {"path": ["even"]}


def odd(state: NumberState) -> dict:
    return {"path": ["odd"]}


# A ROUTING FUNCTION reads the state and returns the NAME of the next node.
# The Literal[...] return type tells LangGraph (and the drawing) which nodes it can go to.
def route(state: NumberState) -> Literal["even", "odd"]:
    return "even" if state["n"] % 2 == 0 else "odd"


r = StateGraph(NumberState)
r.add_node("check", check)
r.add_node("even", even)
r.add_node("odd", odd)
r.add_edge(START, "check")
r.add_conditional_edges("check", route)     # after "check", call route() to pick the next node
r.add_edge("even", END)
r.add_edge("odd", END)
router = r.compile()
print(router.invoke({"n": 4, "path": []}), router.invoke({"n": 7, "path": []})["path"])
print(router.get_graph().draw_mermaid())   # conditional edges are drawn as dotted lines
# 💡 WHY: the ROUTING DECISION can be code (cheap, testable) or an LLM's output (section 4).
# A loop is just a conditional edge that points backwards (lesson 02's agent loop).


# ---------------------------------------------------------------------------
# 4. A real workflow: ticket triage with an LLM
# ---------------------------------------------------------------------------
trace.step("4. Ticket triage: classify → route → draft")


class Triage(BaseModel):
    category: Literal["bug", "billing", "other"]
    urgency: Literal["low", "high"]
    summary: str = Field(description="One sentence")


class TicketState(TypedDict):
    ticket: str
    triage: Triage | None
    reply: str


classifier = cheap.with_structured_output(Triage, method="json_schema")  # Phase 3 lesson 02


def classify(state: TicketState) -> dict:
    return {"triage": classifier.invoke(f"Classify this support ticket:\n{state['ticket']}")}


def draft(instructions: str):
    """Make a drafting node. Each route gets the same code with different instructions."""
    # 🐍 PYTHON NOTE: a function that RETURNS a function (a "closure"). The inner node remembers
    # `instructions` from the call that created it.
    def node(state: TicketState) -> dict:
        prompt = f"{instructions}\n\nTicket: {state['ticket']}\nReply in 2-3 sentences."
        return {"reply": cheap.invoke(prompt).text}
    return node


def route_ticket(state: TicketState) -> Literal["bug_reply", "billing_reply", "general_reply"]:
    return {"bug": "bug_reply", "billing": "billing_reply"}.get(state["triage"].category, "general_reply")


t = StateGraph(TicketState)
t.add_node("classify", classify)
t.add_node("bug_reply", draft("You are Nimbus support. Apologise and ask for exact steps to reproduce."))
t.add_node("billing_reply", draft("You are Nimbus billing. Be precise; never promise a refund."))
t.add_node("general_reply", draft("You are Nimbus support. Be friendly and helpful."))
t.add_edge(START, "classify")
t.add_conditional_edges("classify", route_ticket)
for name in ["bug_reply", "billing_reply", "general_reply"]:
    t.add_edge(name, END)
triage_graph = t.compile()

result = triage_graph.invoke({"ticket": "I was charged twice for my Pro plan this month!",
                              "triage": None, "reply": ""}, config=CONFIG)
print(f"\n🏷  {result['triage']}\n✉️  {result['reply']}")
# Look at the 📤 panels: two model calls, each with its own small prompt. Compare with ONE big
# prompt that does everything: separate steps are easier to test, cheaper models can do the
# easy ones, and you can see exactly which step went wrong.
# This is Phase 3 exercise 3, as a graph: no RunnableBranch needed.


# ---------------------------------------------------------------------------
# 5. MessagesState and the add_messages reducer
# ---------------------------------------------------------------------------
trace.step("5. MessagesState: the reducer every chat graph uses")

# Chat graphs keep a list of messages. MessagesState is a ready-made state:
#     class MessagesState(TypedDict):
#         messages: Annotated[list[AnyMessage], add_messages]
# add_messages APPENDS new messages, but a message with an EXISTING id REPLACES the old one,
# and RemoveMessage(id=...) deletes one. That's how you edit history inside a graph.
history = [HumanMessage("hi", id="1"), AIMessage("hello!", id="2")]
print([m.content for m in add_messages(history, [HumanMessage("how are you?", id="3")])])  # append
print([m.content for m in add_messages(history, [AIMessage("HELLO!", id="2")])])           # replace id 2
print([m.content for m in add_messages(history, [RemoveMessage(id="1")])])                  # delete id 1
# ⚠️ GOTCHA: a plain dict like {"role": "user", "content": "hi"} is converted to a HumanMessage
# with a new id. You can pass dicts in, but you always get message objects out.


class ChatState(MessagesState):   # 🐍 subclassing a TypedDict adds keys to it
    turns: int


def reply(state: ChatState) -> dict:
    answer = cheap.invoke(state["messages"])
    return {"messages": [answer], "turns": state.get("turns", 0) + 1}


c = StateGraph(ChatState)
c.add_node("reply", reply)
c.add_edge(START, "reply")
c.add_edge("reply", END)
out = c.compile().invoke({"messages": [{"role": "user", "content": "Name one graph algorithm. One line."}]},
                         config=CONFIG)
print(f"\n🤖 {out['messages'][-1].text}   (turns={out['turns']}, messages in state={len(out['messages'])})")

trace.show_totals("Lesson 01 totals")

# 🧪 TRY:
#   1. Add a third node "c" to section 2 that writes log=["c ran"]. Then make "b" and "c" run in
#      parallel after "a" (two edges from "a"). What's the order of the log entries?
#   2. In section 4, add an "escalate" node for urgency == "high" that runs BEFORE drafting.
#      Hint: a routing function can look at more than one field.
#   3. Make route_ticket return a node name that doesn't exist. When does it fail: at compile()
#      or at invoke()? Then remove the Literal[...] annotation and check the drawing again.
#   4. Print triage_graph.get_graph().draw_mermaid() and paste it into mermaid.live.
