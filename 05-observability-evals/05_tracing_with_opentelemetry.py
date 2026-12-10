"""
Lesson 05: Tracing with OpenTelemetry: the open standard under every observability tool.

LangSmith (Phase 3) records traces through LangChain callbacks. OpenTelemetry (OTel) is the
vendor-neutral standard for the same idea, used across the whole software industry. Langfuse,
Arize Phoenix, Datadog, Grafana, Honeycomb and LangSmith itself can all receive OTel traces.
Learn it once, then switch backends by changing one exporter.

What you'll learn:
  - TRACE = a tree of SPANS (a named, timed operation with attributes and a parent)
  - The Anthropic SDK emits a span for every API call by itself, with standard `gen_ai.*` attributes
  - Your own spans (retrieve, tools, the agent run) + the SDK's spans = one trace of your whole app
  - Metadata-only vs full-content mode (privacy), and how to send spans to a real backend

Uses the raw Anthropic SDK (like Phase 1). Nothing leaves your machine: spans are printed here.

Run:  uv run python 05-observability-evals/05_tracing_with_opentelemetry.py
"""

from pathlib import Path

import anthropic
from dotenv import load_dotenv
from opentelemetry import trace as otel
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from course_utils import trace
from course_utils import tools as course_tools
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
HAIKU = "claude-haiku-5-5"

# ---------------------------------------------------------------------------
# Setup: a tracer provider with an exporter. (Do this ONCE, before the first traced call.)
# ---------------------------------------------------------------------------
# The PROVIDER creates tracers. The PROCESSOR decides when finished spans are sent. The EXPORTER
# decides where they go. Here: kept in memory, so we can print them as a tree. In production you'd
# use a BatchSpanProcessor + an OTLP exporter pointing at your backend (section 5).
exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
otel.set_tracer_provider(provider)
tracer = otel.get_tracer("nimbus-support")       # a name for "who produced these spans"

client = anthropic.Anthropic()   # created AFTER the provider, so it picks it up automatically

SHOW = ["gen_ai.request.model", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
        "anthropic.message.stop_reason", "gen_ai.tool.name", "rag.query", "rag.doc_ids", "app.question"]


def print_tree(title: str) -> None:
    """Print the finished spans as an indented tree (what a tracing UI draws), then clear them."""
    spans = exporter.get_finished_spans()
    children: dict = {}
    for s in spans:
        children.setdefault(s.parent.span_id if s.parent else None, []).append(s)

    def walk(parent_id, depth):
        for s in sorted(children.get(parent_id, []), key=lambda s: s.start_time):
            ms = (s.end_time - s.start_time) / 1e6
            attrs = {k: v for k, v in s.attributes.items() if k in SHOW}
            print(f"  {'  ' * depth}{'└─ ' if depth else ''}{s.name}  [{ms:.0f} ms]  {attrs or ''}")
            walk(s.context.span_id, depth + 1)

    print(f"  🌳 {title}  (trace_id {spans[0].context.trace_id:032x}"[:60] + "...)")
    walk(None, 0)
    exporter.clear()


# ---------------------------------------------------------------------------
# 1. Spans by hand: a trace is a tree of timed operations
# ---------------------------------------------------------------------------
trace.step("1. Your own spans")

with tracer.start_as_current_span("handle_request") as root:       # the root span = the whole request
    root.set_attribute("app.question", "What is 2+2?")
    with tracer.start_as_current_span("validate_input"):             # a child: started inside the root
        pass
    with tracer.start_as_current_span("compute") as span:
        span.set_attribute("app.result", 4)
        span.add_event("cache miss")                                   # a timestamped note inside a span
print_tree("hand-made spans")
# 🐍 PYTHON NOTE: `with ... as span:` is a context manager. The span starts when the block starts and
# ends when it ends, even if an exception is raised (then the span's status is set to ERROR).
# "current span" = the innermost open `with` block. New spans become its children automatically:
# that's how the tree gets built without passing ids around.


# ---------------------------------------------------------------------------
# 2. The Anthropic SDK traces itself
# ---------------------------------------------------------------------------
trace.step("2. One API call = one SDK span with gen_ai.* attributes")

client.messages.create(model=HAIKU, max_tokens=50, messages=[{"role": "user", "content": "Say hi in 3 words."}])
span = exporter.get_finished_spans()[0]
print(f"  span name: {span.name}")
for key in sorted(span.attributes):
    print(f"    {key} = {span.attributes[key]}")
exporter.clear()
# These names follow the OpenTelemetry GenAI SEMANTIC CONVENTIONS: every tool that understands them
# (Langfuse, Phoenix, Datadog...) knows `gen_ai.usage.input_tokens` is input tokens, with no mapping.
# Same information as course_utils/trace.py's 📥 panel, in a standard format.
# By default the span holds METADATA ONLY: model, tokens, timing, ids. No prompts, no answers.


# ---------------------------------------------------------------------------
# 3. Your spans + the SDK's spans = a trace of the whole app
# ---------------------------------------------------------------------------
trace.step("3. A RAG answer and a tool-using agent, fully traced")

retriever = HybridRetriever(chunk_documents(load_documents(Path(__file__).parent.parent / "02-rag" / "data" / "nimbus")))


def answer_question(question: str) -> str:
    with tracer.start_as_current_span("answer_question") as root:
        root.set_attribute("app.question", question)
        with tracer.start_as_current_span("retrieve") as span:
            chunks = retriever.search(question, k=3)
            span.set_attribute("rag.query", question)
            span.set_attribute("rag.doc_ids", [c["id"] for c in chunks])   # attributes can be lists
        # The SDK call happens INSIDE our root span, so its span becomes a child of it.
        response = client.messages.create(
            model=HAIKU, max_tokens=300,
            system="Answer from the documents in 1-2 sentences. Cite ids.",
            messages=[{"role": "user", "content": f"{format_context(chunks)}\n\nQuestion: {question}"}])
        return response.content[-1].text


print("  🤖", answer_question("How long are transcripts kept on Pro?"))
print_tree("RAG")

# A tool-using agent: Phase 1's loop, with a span per tool execution.
TOOLS = [{"name": "calculator", "description": "Evaluate arithmetic like '99 * 12 * 0.85'.",
          "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}},
                           "required": ["expression"]}}]


def run_agent(question: str, max_steps: int = 5) -> str:
    with tracer.start_as_current_span("agent_run") as root:
        root.set_attribute("app.question", question)
        messages = [{"role": "user", "content": question}]
        for _ in range(max_steps):
            response = client.messages.create(model=HAIKU, max_tokens=1000, tools=TOOLS, messages=messages)
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                return response.content[-1].text
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    with tracer.start_as_current_span(f"execute_tool {block.name}") as span:
                        span.set_attribute("gen_ai.tool.name", block.name)        # GenAI convention name
                        output = course_tools.calculator(block.input["expression"])
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            messages.append({"role": "user", "content": results})
        return "Stopped: max_steps reached."


print("  🤖", run_agent("What's 15% off $99, times 12? Use the calculator."))
print_tree("agent")
# 💡 WHY this matters: when a request is slow or wrong in production, the trace shows WHERE: was it
# retrieval (which docs?), the model (how many tokens?), or a tool (how long, what output?). That's
# the same question you answered with 📤/📥 panels in every lesson, now for every real user.


# ---------------------------------------------------------------------------
# 4. Content mode: should spans contain prompts and answers?
# ---------------------------------------------------------------------------
trace.step("4. metadata_only (default) vs content")

content_client = anthropic.Anthropic(open_telemetry={"traces": {"content_mode": "content"}})
content_client.messages.create(model=HAIKU, max_tokens=30, messages=[{"role": "user", "content": "Name a colour."}])
span = exporter.get_finished_spans()[0]
extra = [k for k in span.attributes if "message" in k and k != "anthropic.message.stop_reason"]
print(f"  extra attributes in content mode: {extra}")
for k in extra:
    print(f"    {k} = {str(span.attributes[k])[:120]}")
exporter.clear()
# Full content makes debugging much easier (you can read the conversation in the trace) and lets
# you build eval datasets from real traffic (lesson 06). But your tracing backend then stores your
# users' messages: check its access controls and retention, and your privacy policy, first.
# ⚠️ GOTCHA: a backend that can't receive large spans drops them. Content is truncated by default at
# ~0.75 MB per span (`anthropic.content.truncated` = true when that happens).


# ---------------------------------------------------------------------------
# 5. Sending spans to a real backend
# ---------------------------------------------------------------------------
trace.step("5. Where spans go in production")
print("""  Swap the exporter, keep everything else:

      # uv add opentelemetry-exporter-otlp-proto-http
      from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
      from opentelemetry.sdk.trace.export import BatchSpanProcessor
      provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))   # batches, sends in background

  OTLPSpanExporter reads the standard env vars, so the backend is configuration, not code:
      OTEL_EXPORTER_OTLP_ENDPOINT=<your backend's OTLP URL>
      OTEL_EXPORTER_OTLP_HEADERS=<auth header, e.g. an API key>
      OTEL_SERVICE_NAME=nimbus-support

  Backends that accept OTel (see the README for their setup pages): Langfuse and Arize Phoenix
  (open source, LLM-focused, self-hostable), LangSmith, Datadog, Grafana Tempo, Honeycomb, or
  Jaeger running locally in Docker for experiments.""")
# 💡 WHY OTel AND LangSmith? LangSmith's callbacks see LangChain/LangGraph internals in great detail.
# OTel sees EVERYTHING in your service (HTTP handlers, database queries, other services) in one
# trace, and doesn't lock you into one vendor. Many teams send the same spans to both.

# 🧪 TRY:
#   1. Add a span around the reranking step inside retrieval (look at course_utils/rag.py). How long
#      does reranking take compared with the model call?
#   2. Make the calculator tool raise an exception inside its span. What status does the span get?
#      (Look at span.status in print_tree.)
#   3. Run Jaeger locally (docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/jaeger:latest),
#      add the OTLP exporter with OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318, and open
#      http://localhost:16686 to see your traces drawn.
#   4. Add a `user.id` attribute to the root span. How would you use it to find one user's slow requests?
