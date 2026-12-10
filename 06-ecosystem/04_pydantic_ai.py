"""
Lesson 04: Framework tour 1/3: Pydantic AI.

The tour builds the SAME agent in three frameworks: Nimbus support, with help-centre search and a
calculator, returning a structured reply. Compare each one with what you know (Phase 1 by hand,
Phase 3 create_agent, Phase 4 LangGraph).

Pydantic AI comes from the team behind Pydantic (the validation library you've used since Phase 1).
Its pitch: agents as normal, type-checked Python. What stands out:
  - type-safe DEPENDENCIES: per-run data (user, database, API clients) passed into tools and prompts
  - OUTPUT VALIDATION with automatic retries (raise ModelRetry and the model tries again)
  - TestModel: run your agent in unit tests with NO API calls
  - usage limits, and a built-in OpenTelemetry integration (Logfire or any OTel backend, Phase 5)

Run:  PYDANTIC_AI_NO_BANNER=1 uv run python 06-ecosystem/04_pydantic_ai.py
"""

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")   # hides an advert for its tracing product
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits

from course_utils import trace
from course_utils import tools as course_tools
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
NIMBUS = Path(__file__).parent.parent / "02-rag" / "data" / "nimbus"


# ---------------------------------------------------------------------------
# 1. The agent: model, dependencies, output type, instructions, tools
# ---------------------------------------------------------------------------
trace.step("1. A Pydantic AI agent")


@dataclass
class Deps:
    """Everything a run needs from the outside world. In an app: the logged-in user, a DB session..."""
    customer_name: str
    plan: str
    retriever: HybridRetriever


class SupportReply(BaseModel):
    answer: str = Field(description="The reply to the customer, 2-4 sentences")
    citations: list[str] = Field(description="Chunk ids the answer is based on, e.g. pricing.md#1")
    needs_human: bool = Field(description="True if a human should follow up")


agent = Agent(
    "anthropic:claude-haiku-5-5",          # provider:model, like init_chat_model in Phase 3
    deps_type=Deps,
    output_type=SupportReply,              # the final answer is validated against this
    instructions="You are Nimbus support. ALWAYS call search_help_center before answering, and the "
                 "calculator for any maths. Cite chunk ids.",
)


@agent.instructions                        # dynamic instructions: computed per run from the deps
def about_customer(ctx: RunContext[Deps]) -> str:
    return f"The customer is {ctx.deps.customer_name}, on the {ctx.deps.plan} plan."


@agent.tool                                 # a tool that can use the deps (ctx is NOT shown to the model)
def search_help_center(ctx: RunContext[Deps], query: str) -> str:
    """Search Nimbus's help centre. Short, specific queries."""
    return format_context(ctx.deps.retriever.search(query, k=4))


@agent.tool_plain                           # a tool that needs no deps
def calculator(expression: str) -> str:
    """Evaluate arithmetic like '99 + 2 * 8'."""
    try:
        return course_tools.calculator(expression)
    except ValueError as e:
        # ⚠️ Pydantic AI does NOT turn a tool exception into a message for the model (LangChain's
        # ToolNode does): an uncaught exception ends the whole run. Return the error as text so the
        # model can fix its input (or raise ModelRetry("...") to make it retry). Section 2 found this.
        return f"Error: {e}. Use only numbers and + - * / ( )."


@agent.output_validator                     # business rules on the final output
def must_cite(ctx: RunContext[Deps], reply: SupportReply) -> SupportReply:
    if not reply.citations and not reply.needs_human:
        raise ModelRetry("Every answer must cite at least one chunk id. Search the help centre first.")
    return reply


deps = Deps(customer_name="Priya", plan="Starter", retriever=HybridRetriever(chunk_documents(load_documents(NIMBUS))))
result = agent.run_sync("We have 4 people now. Can we stay on my plan? What would Pro cost us per month?",
                        deps=deps, usage_limits=UsageLimits(request_limit=8))
print(f"  answer:      {result.output.answer}\n  citations:   {result.output.citations}\n"
      f"  needs_human: {result.output.needs_human}")
print(f"  usage: {result.usage.requests} model requests, {result.usage.tool_calls} tool calls, "
      f"{result.usage.input_tokens} in / {result.usage.output_tokens} out tokens")
print("  messages:", [type(m).__name__ for m in result.all_messages()])
# Map it to what you know:
#   Agent(...)              ≈ create_agent(model, tools, system_prompt, response_format)  (Phase 3)
#   deps / RunContext       ≈ create_agent's context_schema + runtime.context (Phase 4 lesson 03)
#   @agent.output_validator ≈ Phase 6 lesson 02 section 4, built in: ModelRetry sends the error back
#   UsageLimits             ≈ ModelCallLimitMiddleware (Phase 3 lesson 06)
# ⚠️ GOTCHA found while writing this: without "ALWAYS call search_help_center before answering",
# Haiku sometimes filled in the structured output straight away ("Let me check your plan for you.")
# without calling any tool. With output_type, the final answer is itself a tool call, so the model
# can "finish" first. Say explicitly that tools come first, and validate (must_cite does).


# ---------------------------------------------------------------------------
# 2. Unit tests with no API calls: TestModel
# ---------------------------------------------------------------------------
trace.step("2. TestModel: test your agent's wiring for free")

with agent.override(model=TestModel()):     # swap the real model for a fake one
    fake = agent.run_sync("Anything", deps=deps)
print(f"  TestModel output: {fake.output}")
print(f"  tool calls it made: {fake.usage.tool_calls}  (it calls every tool once with made-up args)")
# A true story: the first version of calculator didn't catch errors. TestModel called it with
# expression="a", and the exception crashed the run. A real model would rarely send "a", so this bug
# could have hidden until production. That's what cheap wiring tests are for.
# TestModel calls your tools with arguments generated from their schemas, then returns output that
# matches output_type. That tests the plumbing (deps, tools, validators) in milliseconds, for free,
# in CI. It doesn't test answer QUALITY: that's what Phase 5's evals are for. (FunctionModel lets you
# script exactly what the fake model does, for more specific tests.)


# ---------------------------------------------------------------------------
# 3. Conversations and streaming
# ---------------------------------------------------------------------------
trace.step("3. A second turn, reusing the message history")

follow_up = agent.run_sync("And if we pay annually instead?", deps=deps, message_history=result.all_messages())
print(f"  🤖 {follow_up.output.answer}")
# No checkpointer: you pass the history back yourself (like Phase 1). For token streaming there's
# agent.run_stream(...); for full control over every step, agent.iter(...).

# 💡 WHEN TO PICK PYDANTIC AI: you like typed Python, you want validation and dependency injection
# everywhere, you want simple, testable single agents (or a few). For complex graphs with
# checkpoints and human approval, LangGraph is more complete (Pydantic AI has its own pydantic-graph,
# but it's smaller).

# 🧪 TRY:
#   1. Remove "ALWAYS call search_help_center before answering" from the instructions and run 3
#      times. How often does must_cite have to send the model back?
#   2. Write a real unit test with FunctionModel that returns a reply with NO citations and check
#      that must_cite raises ModelRetry.
#   3. Set UsageLimits(request_limit=1). What error do you get, and when?
