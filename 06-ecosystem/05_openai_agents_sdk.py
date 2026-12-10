"""
Lesson 05: Framework tour 2/3: the OpenAI Agents SDK (running Claude).

OpenAI's agent framework: small, with a few strong ideas.
  - Agent = instructions + tools + an optional output_type; Runner.run() drives the loop
  - HANDOFFS: an agent can transfer the conversation to another agent (Phase 4 lesson 07, built in)
  - GUARDRAILS: input/output checks that run alongside the agent and can stop it ("tripwires")
  - SESSIONS: conversation memory (e.g. SQLite) without passing history by hand
  - TRACING: built in, but it sends traces to OpenAI's platform by default

It's built for OpenAI models, but it can call any model with an OpenAI-compatible API. Here it talks
to Claude through Anthropic's OpenAI SDK compatibility endpoint.
⚠️ Anthropic documents that endpoint as "primarily intended to test and compare model capabilities, and
not considered a long-term or production-ready solution". Some features are ignored (e.g. `strict`
on tools) and prompt caching isn't available. Fine for this tour; for a Claude product, use a
framework with native Claude support (LangChain, Pydantic AI) or the Anthropic SDK.

Run:  uv run python 06-ecosystem/05_openai_agents_sdk.py
"""

import os
from pathlib import Path

from agents import (Agent, GuardrailFunctionOutput, InputGuardrailTripwireTriggered, OpenAIChatCompletionsModel,
                    RunContextWrapper, Runner, SQLiteSession, function_tool, input_guardrail,
                    set_tracing_disabled)
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from course_utils import trace
from course_utils import tools as course_tools
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
# Tracing would upload every run to OpenAI's dashboard (and warn, since there's no OpenAI key).
# Turn it off, or plug in your own processor (it supports custom exporters, e.g. to OTel, Phase 5).
set_tracing_disabled(True)
claude = AsyncOpenAI(base_url="https://api.anthropic.com/v1/", api_key=os.environ["ANTHROPIC_API_KEY"])
model = OpenAIChatCompletionsModel(model="claude-haiku-5-5", openai_client=claude)
retriever = HybridRetriever(chunk_documents(load_documents(Path(__file__).parent.parent / "02-rag" / "data" / "nimbus")))


# ---------------------------------------------------------------------------
# 1. An agent with tools and a structured output
# ---------------------------------------------------------------------------
trace.step("1. Agent + tools + output_type")


@function_tool   # name from the function, description from the docstring, schema from the type hints
def search_help_center(query: str) -> str:
    """Search Nimbus's help centre. Short, specific queries."""
    return format_context(retriever.search(query, k=4))


@function_tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic like '99 + 2 * 8'."""
    return course_tools.calculator(expression)


class SupportReply(BaseModel):
    answer: str = Field(description="2-4 sentences")
    citations: list[str]
    needs_human: bool


support = Agent(
    name="support",
    instructions="You are Nimbus support. Always search the help centre before answering; use the calculator "
                 "for maths. Cite chunk ids.",
    model=model,
    tools=[search_help_center, calculator],
    output_type=SupportReply,
)
result = Runner.run_sync(support, "What does Pro cost per month for 12 people?", max_turns=8)
print(f"  {result.final_output}")
print("  items:", [type(i).__name__ for i in result.new_items])
# Runner.run_sync ≈ agent.invoke (Phase 3). max_turns ≈ a model call limit. new_items is the
# trajectory: tool calls, tool outputs, messages (handy for Phase 5's trajectory evals).


# ---------------------------------------------------------------------------
# 2. Handoffs: a triage agent passes the conversation on
# ---------------------------------------------------------------------------
trace.step("2. Handoffs")

billing = Agent(name="billing", model=model, tools=[calculator],
                handoff_description="Billing: refunds, invoices, charges, payment maths.",
                instructions="You are Nimbus billing. Refunds: full refund within 14 days of the first payment. "
                             "Answer the customer's latest question in 1-2 sentences.")
tech = Agent(name="tech_support", model=model, tools=[search_help_center],
             handoff_description="Technical support: errors, integrations, the bot not joining meetings.",
             instructions="You are Nimbus technical support. Search the help centre. Answer in 1-3 sentences.")
triage = Agent(name="triage", model=model, handoffs=[billing, tech],
               instructions="Route the customer to the right specialist. Don't answer yourself.")
for q in ["I'm getting ERR-4012 every morning.", "I paid 5 days ago. Can I still get a full refund?"]:
    r = Runner.run_sync(triage, q, max_turns=8)
    print(f"  🧑 {q}\n  🤖 [{r.last_agent.name}] {str(r.final_output)[:200]}")
# Each handoff is offered to the model as a tool called transfer_to_<agent>. Same idea as Phase 4
# lesson 07 section 2, with less code.
# ⚠️ GOTCHA: same weakness as in Phase 4: agents share one history. While testing, a specialist once
# added "I also called transfer_to_billing, a tool I don't have", confused by the triage agent's
# earlier tool call. (input_filter on a handoff can trim what the next agent sees.)


# ---------------------------------------------------------------------------
# 3. Guardrails with tripwires
# ---------------------------------------------------------------------------
trace.step("3. An input guardrail")


class TopicCheck(BaseModel):
    on_topic: bool
    reason: str


checker = Agent(name="topic_checker", model=model, output_type=TopicCheck,
                instructions="Is this message a question for a SaaS meeting-notes company's support team?")


@input_guardrail
async def nimbus_only(ctx: RunContextWrapper, agent: Agent, user_input) -> GuardrailFunctionOutput:
    check = await Runner.run(checker, user_input, context=ctx.context)
    return GuardrailFunctionOutput(output_info=check.final_output, tripwire_triggered=not check.final_output.on_topic)


guarded = Agent(name="support", model=model, tools=[search_help_center], input_guardrails=[nimbus_only],
                instructions="You are Nimbus support. Search the help centre. Be brief.")
for q in ["Does Nimbus work with Slack?", "Solve this calculus homework: integrate x^2 sin(x)."]:
    try:
        r = Runner.run_sync(guarded, q, max_turns=6)
        print(f"  ✅ {q[:45]:<45} → {str(r.final_output)[:100]}")
    except InputGuardrailTripwireTriggered as e:
        print(f"  🛑 {q[:45]:<45} → blocked: {e.guardrail_result.output.output_info.reason[:80]}")
# Lesson 02's topic filter, as a framework feature. By default the guardrail runs IN PARALLEL with the
# agent (lower latency); if the tripwire fires, the run is stopped with an exception.
# ⚠️ GOTCHA: "in parallel" means the main agent may already have started (and spent tokens, or even
# called a tool) when the guardrail trips. For guardrails that must run first, set
# run_in_parallel=False on the guardrail, or keep side-effecting tools behind a code check.


# ---------------------------------------------------------------------------
# 4. Sessions: memory across turns
# ---------------------------------------------------------------------------
trace.step("4. Sessions")

session = SQLiteSession("customer-42")   # in memory; pass a file path to keep it between runs
Runner.run_sync(guarded, "Hi, I'm on the Starter plan with 3 people.", session=session)
r = Runner.run_sync(guarded, "Can I add a fourth person to my plan?", session=session)
print(f"  🤖 {str(r.final_output)[:220]}")
# Session ≈ LangGraph's checkpointer + thread_id (Phase 4 lesson 03), for conversation history only.

# 💡 WHEN TO PICK IT: a team already on OpenAI models; you like small APIs; handoffs and guardrails out
# of the box. Less suited to: non-OpenAI models in production (through compatibility layers), and
# complex workflows with pauses and approvals (LangGraph).

# 🧪 TRY:
#   1. Add an output_guardrail that trips if the reply contains a URL outside nimbus.example (lesson 02).
#   2. Give the billing handoff an input_filter that removes the triage agent's tool calls from the
#      history. Does the "I called a tool I don't have" confusion go away?
#   3. Pass SQLiteSession("customer-42", "sessions.db") and run the file twice. Does it remember?
