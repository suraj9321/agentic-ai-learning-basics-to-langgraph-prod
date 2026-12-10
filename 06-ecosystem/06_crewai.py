"""
Lesson 06: Framework tour 3/3: CrewAI.

CrewAI models a TEAM: agents with a role, a goal and a backstory, who work through TASKS, organised as
a CREW that runs them in a PROCESS (sequential, or hierarchical with a manager). It's the most
"role-play" style framework: quick to describe a multi-agent pipeline in near-plain English.

⚠️ This file runs in its OWN environment: when we wrote it, CrewAI didn't support Python 3.14 (the
course's version). uv can run it with Python 3.13 and CrewAI in a throwaway environment, without
touching the course's .venv:

Run:  uv run --isolated --no-project --python 3.13 --with "crewai[anthropic]" --with python-dotenv \
          python 06-ecosystem/06_crewai.py

(So it can't import course_utils either: it has its own tiny keyword search below.)
"""

import os
import re
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")   # CrewAI sends anonymous usage telemetry by default
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM, Agent, Crew, Process, Task   # noqa: E402  (imports after the env vars on purpose)
from crewai.tools import tool                         # noqa: E402
from dotenv import load_dotenv                        # noqa: E402
from pydantic import BaseModel, Field                 # noqa: E402

load_dotenv(override=True)
NIMBUS = Path(__file__).parent.parent / "02-rag" / "data" / "nimbus"

# "anthropic/<model>" uses CrewAI's native Anthropic client (that's what the [anthropic] extra installs).
llm = LLM(model="anthropic/claude-haiku-5-5", max_tokens=2000)

# A deliberately simple search: split each page into "## " sections, score by shared words.
SECTIONS = [(f"{p.name}#{i}", s.strip()) for p in sorted(NIMBUS.glob("*.md"))
            for i, s in enumerate(re.split(r"\n(?=## )", p.read_text(encoding="utf-8")))]


@tool("search_help_center")
def search_help_center(query: str) -> str:
    """Search Nimbus's help centre. Returns the 3 most relevant sections with their ids."""
    words = set(re.findall(r"\w+", query.lower()))
    scored = sorted(SECTIONS, key=lambda s: -len(words & set(re.findall(r"\w+", s[1].lower()))))
    return "\n\n".join(f"[{sid}]\n{text[:1200]}" for sid, text in scored[:3])


class SupportReply(BaseModel):
    answer: str = Field(description="The reply to the customer, 2-4 sentences")
    citations: list[str]
    needs_human: bool


# ---------------------------------------------------------------------------
# Agents: role, goal, backstory (these become the system prompt)
# ---------------------------------------------------------------------------
researcher = Agent(
    role="Help-centre researcher",
    goal="Find the exact facts in Nimbus's help centre that answer the customer's question",
    backstory="You know the help centre well and never rely on memory. You note which section each fact "
              "came from, and you prefer the most recently updated page when two disagree.",
    tools=[search_help_center], llm=llm, verbose=False)

writer = Agent(
    role="Customer support writer",
    goal="Write a short, friendly, accurate reply using only the researcher's facts",
    backstory="You write clear support replies. If the facts don't answer the question, you say so and "
              "flag it for a human.",
    llm=llm, verbose=False)

# ---------------------------------------------------------------------------
# Tasks: what to do, what the result should look like, who does it
# ---------------------------------------------------------------------------
research = Task(
    description="Customer question: {question}\nFind the facts that answer it, with section ids.",
    expected_output="Bullet points of facts, each with its section id in brackets.",
    agent=researcher)

reply = Task(
    description="Write the reply to the customer's question: {question}",
    expected_output="A support reply with citations.",
    agent=writer,
    context=[research],             # this task receives the research task's output
    output_pydantic=SupportReply)   # structured, validated output

crew = Crew(agents=[researcher, writer], tasks=[research, reply], process=Process.sequential, verbose=False)

for question in ["Can I add a 4th seat to the Starter plan?", "Is Nimbus HIPAA compliant? We're a clinic."]:
    result = crew.kickoff(inputs={"question": question})   # {question} in the descriptions is filled in
    out: SupportReply = result.pydantic
    print(f"\n🧑 {question}\n🤖 {out.answer}\n   citations={out.citations} needs_human={out.needs_human}")
    print(f"   tokens: {result.token_usage.total_tokens}, model requests: {result.token_usage.successful_requests}")
    print(f"   research notes passed to the writer: {result.tasks_output[0].raw[:150]!r}...")

# Map it to what you know:
#   Agent(role, goal, backstory) ≈ a system prompt, written as a persona
#   Task(context=[...])          ≈ an edge that passes one step's output to the next (Phase 4 lesson 05)
#   Process.sequential           ≈ prompt chaining; Process.hierarchical ≈ a supervisor (Phase 4 lesson 07)
#   output_pydantic              ≈ with_structured_output
# 💡 WHEN TO PICK CREWAI: quick prototypes of role-based pipelines ("researcher → writer → editor"),
# readable by non-engineers. Its "Flows" add event-driven control flow. Less control over the exact
# prompts, state and loop than LangGraph, and (at the time of writing) it lagged on new Python versions.
# ⚠️ GOTCHA: role-play prompts cost tokens. In our run this two-agent crew used 13k and 24k tokens
# (6 and 12 model requests) for one-fact questions; lesson 04's single Pydantic AI agent answered a
# harder question in ~4k tokens and 2 requests. More agents ≠ better answers.

# 🧪 TRY:
#   1. Switch to Process.hierarchical with manager_llm=llm. How does the run change? How many more tokens?
#   2. Add an "editor" agent and task that checks the reply against the research notes before it's sent.
#   3. Ask something the docs don't cover ("Do you have a mobile app?"). Does the writer set needs_human?
