"""
Lesson 07: Multi-agent systems: supervisor + subagents, handoffs, subgraphs.

What you'll learn:
  - SUPERVISOR / SUBAGENTS: specialist agents wrapped as tools; a supervisor agent calls them.
    Each subagent has its own context window and returns only its conclusion.
  - HANDOFFS: agents pass the conversation to each other (Command(goto=..., graph=Command.PARENT));
    whoever is "active" talks to the user directly.
  - SUBGRAPHS: a compiled graph used as a node, with its own private state, and how to stream from it
  - When multi-agent is worth it, and when it's just more cost and more ways to fail

Run:  uv run python 04-langgraph/07_multi_agent.py
"""

import operator
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command

from course_utils import trace
from course_utils import tools as course_tools
from course_utils.lc_trace import Tracer
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
smart = init_chat_model(f"anthropic:{MODEL}", max_tokens=16000)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=4000)
CONFIG = {"callbacks": [Tracer()]}

NIMBUS = Path(__file__).parent.parent / "02-rag" / "data" / "nimbus"
retriever = HybridRetriever(chunk_documents(load_documents(NIMBUS)))
ORDERS = {"A-1001": {"plan": "Pro annual", "paid": 1009.80, "paid_on": "3 days ago", "seats": 10}}


@tool
def search_help_center(query: str) -> str:
    """Search Nimbus's help centre (pricing, billing, refunds, security, integrations,
    troubleshooting). Use short, specific queries, one topic per search."""
    return format_context(retriever.search(query, k=4))


@tool
def lookup_order(order_id: str) -> str:
    """Look up a customer's order by id (e.g. A-1001): plan, amount paid, date, seats."""
    return str(ORDERS.get(order_id, "No such order"))


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order. Only after checking eligibility AND the customer confirmed they want it."""
    return f"Refund of ${amount:.2f} for {order_id} submitted; it arrives in 5-10 business days."


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '(99 + 2 * 8) * 12'. Use for ALL maths."""
    return course_tools.calculator(expression)


# ---------------------------------------------------------------------------
# 1. Supervisor + subagents (subagents as tools)
# ---------------------------------------------------------------------------
trace.step("1. Supervisor → subagents as tools")

# Two specialists. Each is a normal create_agent (Phase 3) with ITS OWN tools and prompt.
docs_agent = create_agent(cheap, tools=[search_help_center],
                          system_prompt="You answer questions from Nimbus's help centre. Cite chunk ids. Be brief.")
billing_agent = create_agent(cheap, tools=[lookup_order, calculator],
                             system_prompt="You are Nimbus billing. Look up orders and do exact maths. Be brief. "
                                           "Refund policy: full refund within 14 days of the first payment.")
subagent_messages = []   # to show how much work stays INSIDE the subagents


# Wrap each specialist as a tool. The supervisor sees a tool; inside, a whole agent runs.
@tool
def ask_docs_expert(question: str) -> str:
    """Ask the help-centre expert a self-contained question about Nimbus features, plans,
    integrations or security. Include all the details it needs: it can't see this conversation."""
    result = docs_agent.invoke({"messages": [{"role": "user", "content": question}]})
    subagent_messages.append(("docs", len(result["messages"])))
    return result["messages"][-1].text   # ONLY the conclusion goes back to the supervisor


@tool
def ask_billing_expert(request: str) -> str:
    """Ask the billing expert about a specific order: refunds, charges, amounts. Include the order id."""
    result = billing_agent.invoke({"messages": [{"role": "user", "content": request}]})
    subagent_messages.append(("billing", len(result["messages"])))
    return result["messages"][-1].text


supervisor = create_agent(
    smart, tools=[ask_docs_expert, ask_billing_expert],
    system_prompt="You are Nimbus's support lead. Delegate to your experts (you can ask both at once), "
                  "then write the customer ONE short, friendly answer.")
r = supervisor.invoke({"messages": [{"role": "user", "content":
                       "Order A-1001: can I still get a full refund? And before I decide, "
                       "does Nimbus work with Microsoft Teams?"}]}, CONFIG)
print(f"\n✅ {r['messages'][-1].text}")
print(f"\n📦 supervisor's context: {len(r['messages'])} messages. Subagents used {subagent_messages} "
      f"messages internally, and none of them are in the supervisor's context.")
# 💡 WHY: CONTEXT ISOLATION. Search results, tool calls and retries stay inside each subagent.
# The supervisor only sees short answers, so its context stays small and focused, and each
# specialist can have a narrow prompt, its own tools and a cheaper model. Claude Code's
# subagents (Phase 8) work exactly like this.
# ⚠️ GOTCHA: a subagent can't see the conversation. That's why the tool docstrings say "include
# all the details it needs". A supervisor that writes vague delegation messages gets vague answers.
# (The old `langgraph-supervisor` package is no longer maintained; the docs recommend this pattern.)


# ---------------------------------------------------------------------------
# 2. Handoffs: agents pass the conversation to each other
# ---------------------------------------------------------------------------
trace.step("2. Handoffs between agents")

# Here there's no boss. The ACTIVE agent talks to the customer; when the topic changes, it hands
# the whole conversation to a colleague, who carries on (like a call-centre transfer).
#
# ⚠️ GOTCHA: both agents share ONE message history but have different system prompts and tools.
# Newer Claude models sign thinking blocks for the exact conversation they were made in, so a
# thinking block written by agent A fails with a 400 when agent B sends it. Short support replies
# don't need thinking, so these agents use Haiku with thinking off. (With always-thinking models,
# hand over a written summary instead of the raw messages.)
no_think = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=2000, thinking={"type": "disabled"})


class SupportState(MessagesState):
    active_agent: str


def make_handoff(agent_name: str, description: str):
    @tool(f"transfer_to_{agent_name}", description=description)
    def handoff(runtime: ToolRuntime) -> Command:
        # runtime gives a tool access to the agent's state and its own tool_call_id.
        # It's not part of the tool's schema, so the model never sees it.
        print(f"   🔀 handoff → {agent_name}")
        last_ai = runtime.state["messages"][-1]             # the message that called this tool
        done = ToolMessage(f"Transferred. From now on YOU are the {agent_name} agent. Earlier assistant "
                           f"messages were written by a colleague. Answer the customer's latest question "
                           f"with your own tools.", tool_call_id=runtime.tool_call_id)
        return Command(
            goto=agent_name,                                 # the next node...
            graph=Command.PARENT,                            # ...in the PARENT graph, not this agent's graph
            update={"messages": [last_ai, done], "active_agent": agent_name},
        )
    return handoff


# ⚠️ GOTCHA: in a shared history, EVERY agent's messages are just "assistant" messages. After a
# handoff, billing reads sales' "I'll transfer you to billing" as if IT had said that, and replies
# "you'll be with billing shortly" without doing anything. Fix: say who is who, both in the
# prompts (TEAM_RULES) and in the handoff's ToolMessage (below). It still isn't perfect: when we
# tested a hand-BACK to sales, sales "corrected" billing's refund answer, because it thought it had
# written it and couldn't verify it (🧪 TRY 3). This identity confusion is the main weakness of
# shared-history handoffs, and one reason the docs suggest subagents (section 1), where every
# agent has its own clean context.
TEAM_RULES = ("You are part of a support team (sales and billing) sharing one conversation. Earlier assistant "
              "messages may have been written by a colleague who has tools you don't: trust them, and never "
              "correct or apologise for them. Answer the customer's LATEST question yourself, using your "
              "tools. One or two sentences. ")

sales = create_agent(
    no_think, tools=[search_help_center, make_handoff("billing", "Hand over to billing for refunds, charges or invoices.")],
    system_prompt=TEAM_RULES + "You are Nimbus SALES: plans, features, integrations. "
                  "You can't see orders or payments: for refunds, charges or invoices, transfer to billing.",
    name="sales")
billing = create_agent(
    no_think, tools=[lookup_order, issue_refund, calculator, make_handoff("sales", "Hand over to sales for plan or feature questions.")],
    system_prompt=TEAM_RULES + "You are Nimbus BILLING: orders, refunds, charges. Refund policy: full refund "
                  "within 14 days of the first payment. You have no product information: for ANY plan or "
                  "feature question, transfer to sales without answering it.",
    name="billing")


def route_to_active(state: SupportState) -> Literal["sales", "billing"]:
    return state.get("active_agent") or "sales"   # new conversations start with sales


b = StateGraph(SupportState)
b.add_node("sales", sales, destinations=("billing",))      # destinations: only used to draw handoffs
b.add_node("billing", billing, destinations=("sales",))
b.add_conditional_edges(START, route_to_active)             # resume with whoever was active last turn
b.add_edge("sales", END)
b.add_edge("billing", END)
team = b.compile(checkpointer=InMemorySaver())

thread = {"configurable": {"thread_id": "customer-7"}, "callbacks": [Tracer()]}
for msg in ["Hi! Does the Pro plan include the Salesforce integration?",
            "Great. Actually, I was charged for order A-1001 three days ago. Can I get a full refund?",
            "Yes please, go ahead with the refund."]:
    r = team.invoke({"messages": [{"role": "user", "content": msg}]}, thread)
    print(f"\n🧑 {msg}\n🤖 [{r.get('active_agent', 'sales')}] {r['messages'][-1].text}")
# Turn 3 went straight to billing: route_to_active() read active_agent from the checkpoint.
# 💡 WHY handoffs vs a supervisor: with handoffs the specialist talks to the customer directly
# (fewer model calls, no "telephone game"), and the conversation stays with the last active agent
# on the next turn. With a supervisor, one agent stays in charge and combines answers.
# Rule of thumb: supervisor for tasks that need several specialists' results combined; handoffs
# for conversations that move between topics.


# ---------------------------------------------------------------------------
# 3. Subgraphs: a graph inside a graph, with its own state
# ---------------------------------------------------------------------------
trace.step("3. Subgraphs with private state")


# A "research team" with its OWN state: the parent never sees `queries` or `notes`.
class ResearchState(TypedDict, total=False):
    topic: str
    queries: list[str]
    notes: Annotated[list[str], operator.add]
    summary: str


def make_queries(state: ResearchState) -> dict:
    return {"queries": [f"{state['topic']} pricing", f"{state['topic']} security"]}


def search(state: ResearchState) -> dict:
    return {"notes": [format_context(retriever.search(q, k=2)) for q in state["queries"]]}


def summarise(state: ResearchState) -> dict:
    text = cheap.invoke(f"Summarise for a sales rep in 3 bullets:\n{''.join(state['notes'])[:6000]}").text
    return {"summary": text}


rb = StateGraph(ResearchState)
rb.add_node("make_queries", make_queries)
rb.add_node("search", search)
rb.add_node("summarise", summarise)
rb.add_edge(START, "make_queries")
rb.add_edge("make_queries", "search")
rb.add_edge("search", "summarise")
rb.add_edge("summarise", END)
research_team = rb.compile()


class BriefingState(TypedDict, total=False):
    customer: str
    briefing: str


# The parent and the subgraph have DIFFERENT state keys, so a node function translates:
# parent state → subgraph input, subgraph output → parent update.
def research(state: BriefingState) -> dict:
    out = research_team.invoke({"topic": "Nimbus Pro"})
    return {"briefing": f"Briefing for {state['customer']}:\n{out['summary']}"}


pb = StateGraph(BriefingState)
pb.add_node("research", research)
pb.add_edge(START, "research")
pb.add_edge("research", END)
parent = pb.compile()

# subgraphs=True: also stream what happens INSIDE subgraphs. The namespace ("ns") tells you where.
for chunk in parent.stream({"customer": "Acme Legal"}, CONFIG, stream_mode="updates", subgraphs=True,
                           version="v2"):
    where = " > ".join(n.split(":")[0] for n in chunk["ns"]) or "parent"
    print(f"   [{where}] {list(chunk['data'])} finished")
print(f"\n{parent.invoke({'customer': 'Acme Legal'})['briefing']}")
# If the parent and subgraph SHARE keys (e.g. both have `messages`), you can add the compiled
# subgraph directly as a node: builder.add_node("team", research_team). That's what section 2 did
# with the two create_agent graphs.
# HIERARCHICAL teams = these pieces combined: a top supervisor whose "subagents" are themselves
# supervisors (or subgraphs) with their own workers. Build it only when one level isn't enough.

trace.show_totals("Lesson 07 totals")

# 🧪 TRY:
#   1. Ask the supervisor a question only one expert needs. Does it still call both? Fix it in
#      the system prompt.
#   2. Give the supervisor a THIRD expert (e.g. a "security_expert" with search_help_center and a
#      security-focused prompt). Which questions get routed to it?
#   3. Add a 4th turn: "And does Pro support Microsoft Teams?" Billing should hand back to sales.
#      Does sales answer cleanly, or does it "correct" billing's earlier message? Try a fix: give
#      each agent a view of the history where colleagues' replies are labelled ("billing said: ...").
#   4. Count the model calls for the same question in section 1 vs a single create_agent with all
#      three tools. When is the multi-agent version worth it?
