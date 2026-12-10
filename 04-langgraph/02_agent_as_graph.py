"""
Lesson 02: Build the agent loop as a graph (what create_agent is, underneath).

What you'll learn:
  - The ReAct agent as 2 nodes + 1 conditional edge: model → (tools → model)* → END
  - A tool node written by hand, then the prebuilt ToolNode + tools_condition
  - A step limit kept in the STATE (Phase 1's max_steps), and a custom field the graph tracks
  - Error handling and retries on a node (retry_policy)

Same tools as Phase 3 lesson 03: Nimbus's help-centre search (Phase 2 retriever) + the calculator.

Run:  uv run python 04-langgraph/02_agent_as_graph.py
"""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import RetryPolicy

from course_utils import trace
from course_utils import tools as course_tools
from course_utils.lc_trace import Tracer
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
model = init_chat_model(f"anthropic:{MODEL}", max_tokens=16000)
CONFIG = {"callbacks": [Tracer()]}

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


TOOLS = [search_help_center, calculator]
SYSTEM = SystemMessage("You are Nimbus support. Look facts up with search_help_center; "
                       "use the calculator for maths. Cite chunk ids. Be brief.")


# ---------------------------------------------------------------------------
# 1. The agent loop as a graph, every piece by hand
# ---------------------------------------------------------------------------
trace.step("1. model ⇄ tools, by hand")

model_with_tools = model.bind_tools(TOOLS)
tools_by_name = {t.name: t for t in TOOLS}
MAX_MODEL_CALLS = 6


# The state: the message list (add_messages reducer, lesson 01) plus a counter we control.
class AgentState(MessagesState):
    model_calls: int


def call_model(state: AgentState) -> dict:
    # The system prompt is added at call time, not stored in the state, so you can change it
    # without touching saved conversations.
    ai = model_with_tools.invoke([SYSTEM] + state["messages"])
    return {"messages": [ai], "model_calls": state.get("model_calls", 0) + 1}


def run_tools(state: AgentState) -> dict:
    ai = state["messages"][-1]
    results = []
    for call in ai.tool_calls:   # Phase 1: for block in response.content if block.type == "tool_use"
        try:
            output = tools_by_name[call["name"]].invoke(call["args"])
            results.append(ToolMessage(content=output, tool_call_id=call["id"]))
        except Exception as e:   # the model sees the error and can recover (Phase 1 lesson 05)
            results.append(ToolMessage(content=f"Error: {e}", tool_call_id=call["id"], status="error"))
    return {"messages": results}   # add_messages APPENDS these to the history


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    if state["model_calls"] >= MAX_MODEL_CALLS:
        return END                          # Phase 1's max_steps, now a field in the state
    return "tools" if state["messages"][-1].tool_calls else END


builder = StateGraph(AgentState)
builder.add_node("model", call_model)
builder.add_node("tools", run_tools)
builder.add_edge(START, "model")
builder.add_conditional_edges("model", should_continue)
builder.add_edge("tools", "model")      # ← the LOOP: after tools, always back to the model
agent = builder.compile()
print(agent.get_graph().draw_mermaid())

result = agent.invoke({"messages": [{"role": "user", "content":
                       "What does Pro cost per year for 12 people if we pay annually?"}]}, CONFIG)
print(f"\n✅ ({result['model_calls']} model calls) {result['messages'][-1].text}")
# Put this next to Phase 1's run_agent() (01-llm-basics/06_agent_loop.py):
#   while loop          → the edge tools → model
#   if stop_reason ...  → should_continue()
#   messages.append()   → nodes return {"messages": [...]} and the reducer appends
#   max_steps           → model_calls in the state
# Same algorithm. The difference: every step is now a checkpoint you can save, pause, inspect
# and resume (lessons 03–04), and you can add nodes anywhere in the loop.


# ---------------------------------------------------------------------------
# 2. Watch it run: stream_mode="updates"
# ---------------------------------------------------------------------------
trace.step("2. Streaming the steps")

question = {"messages": [{"role": "user", "content": "How do I fix ERR-4012, and is Teams supported on Starter?"}]}
for update in agent.stream(question, CONFIG, stream_mode="updates"):
    for node, changes in update.items():
        last = changes["messages"][-1]
        what = (f"asks for {[c['name'] for c in last.tool_calls]}" if getattr(last, "tool_calls", None)
                else f"{type(last).__name__}: {last.text[:80]!r}")
        print(f"  ▶ {node:<6} → {what}")
# Two searches in ONE model turn → one "tools" step that runs both. That's parallel tool calling.


# ---------------------------------------------------------------------------
# 3. The prebuilt pieces: ToolNode + tools_condition
# ---------------------------------------------------------------------------
trace.step("3. ToolNode and tools_condition")

# ToolNode = run_tools above, plus: parallel execution of several calls, error handling, and
# injecting state/store/runtime into tools that ask for them. tools_condition = should_continue
# without the step limit (it returns "tools" or END).
prebuilt = StateGraph(MessagesState)
prebuilt.add_node("model", lambda s: {"messages": [model_with_tools.invoke([SYSTEM] + s["messages"])]})
prebuilt.add_node("tools", ToolNode(TOOLS))
prebuilt.add_edge(START, "model")
prebuilt.add_conditional_edges("model", tools_condition)
prebuilt.add_edge("tools", "model")
small_agent = prebuilt.compile()
r = small_agent.invoke({"messages": [{"role": "user", "content": "What's 15% off $99, times 12?"}]}, CONFIG)
print("\n✅", r["messages"][-1].text)
# 💡 WHY three levels? create_agent (Phase 3) = this graph + middleware hooks + structured output.
# Use create_agent when the standard loop fits; build the graph yourself when you need steps
# the loop doesn't have: a planning node first, an approval node before some tools, a
# reflection node at the end... (lessons 04–06).


# ---------------------------------------------------------------------------
# 4. Retries on a node
# ---------------------------------------------------------------------------
trace.step("4. retry_policy: retry a flaky node")

attempts = {"n": 0}


def flaky_lookup(state: MessagesState) -> dict:
    attempts["n"] += 1
    if attempts["n"] < 3:
        raise ConnectionError(f"order service timed out (attempt {attempts['n']})")
    return {"messages": [{"role": "assistant", "content": f"Order found on attempt {attempts['n']}."}]}


g = StateGraph(MessagesState)
# RetryPolicy re-runs the node when it raises. By default it retries most exceptions except
# programming errors (ValueError, TypeError...), with exponential backoff between attempts.
g.add_node("lookup", flaky_lookup, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.2))
g.add_edge(START, "lookup")
g.add_edge("lookup", END)
print(g.compile().invoke({"messages": []})["messages"][-1].content)
# ⚠️ GOTCHA: a retried node runs AGAIN from the top. If it charged a card before failing, it
# charges twice. Keep side effects idempotent (safe to repeat), or split them into their own node.
# The Anthropic SDK already retries 429/5xx inside model calls (max_retries=2); retry_policy is
# for YOUR code: APIs, databases, flaky tools.

trace.show_totals("Lesson 02 totals")

# 🧪 TRY:
#   1. Set MAX_MODEL_CALLS = 1 and re-run section 1. What's the last message? How would you
#      tell the user the agent stopped early? (Hint: add a "give_up" node instead of END.)
#   2. Add a "guard" node between model and tools that blocks calculator calls containing "**"
#      (powers can be huge). Return a ToolMessage error instead of running the tool.
#   3. Make search_help_center raise an exception. Compare what the model sees with run_tools
#      (section 1) and with ToolNode (section 3).
#   4. Change retry_policy to max_attempts=2. What error do you get, and where?
