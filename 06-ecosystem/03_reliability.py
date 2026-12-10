"""
Lesson 03: Reliability: retries, timeouts, fallbacks, rate limits, caching, idempotent tools.

In production, model APIs fail: rate limits (429), overloads (529), network blips, timeouts, the odd
500. A demo ignores them; a product survives them. This lesson simulates failures (a "flaky" model
that fails on purpose) so you can watch each technique work, deterministically and for free.

  1. Which errors to retry, and which never to retry
  2. Timeouts: never wait forever
  3. Retries with backoff: .with_retry() and ModelRetryMiddleware
  4. Fallbacks: another model when the first one fails
  5. Rate limiting on your side
  6. Caching identical calls
  7. Idempotent tools: retries must not refund twice

Run:  uv run python 06-ecosystem/03_reliability.py
"""

import time
from concurrent.futures import ThreadPoolExecutor

import anthropic
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware, ToolRetryMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tools import tool

from course_utils import trace

load_dotenv(override=True)
HAIKU = "anthropic:claude-haiku-5-5"
cheap = init_chat_model(HAIKU, max_tokens=200)


class FlakyChatModel(BaseChatModel):
    """Wraps a real model and fails the first `fail_first` calls, like a bad minute on the network."""
    inner: BaseChatModel
    fail_first: int = 2
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_first:
            print(f"   💥 call {self.calls}: simulated connection error")
            raise ConnectionError(f"simulated network error (call {self.calls})")
        print(f"   ✔ call {self.calls}: real model answers")
        return self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


# ---------------------------------------------------------------------------
# 1. Which errors to retry
# ---------------------------------------------------------------------------
trace.step("1. Retryable vs not retryable")
print("""  RETRY (temporary):  429 rate limit · 529 overloaded · 500/502/503 · timeouts · connection errors
  DON'T RETRY (it will fail again, and you pay each time):
      400 bad request (your request is wrong) · 401/403 auth · 404 unknown model
      a refusal (stop_reason "refusal"): retrying the same request rarely helps, so route it instead
  The Anthropic SDK already retries the temporary ones 2 times by default (max_retries=2), with
  backoff, and honours the server's retry-after header. ChatAnthropic passes max_retries through.""")


# ---------------------------------------------------------------------------
# 2. Timeouts
# ---------------------------------------------------------------------------
trace.step("2. Timeouts: a real call with an impossible deadline")

impatient = init_chat_model(HAIKU, max_tokens=200, timeout=0.05, max_retries=0)   # 50 ms, no retries
start = time.perf_counter()
try:
    impatient.invoke("Write a haiku about patience.")
except anthropic.APITimeoutError as e:
    print(f"  ⏱  gave up after {time.perf_counter() - start:.2f}s: {type(e).__name__}")
# The default timeout is 10 MINUTES. For a chat UI, a user leaves after ~10-30 seconds. Set a timeout
# that matches your product, and stream long answers (Phase 7) so "slow" doesn't look like "stuck".
# ⚠️ GOTCHA: with retries, worst-case wait = timeout × (max_retries + 1). Budget for that.


# ---------------------------------------------------------------------------
# 3. Retries with exponential backoff
# ---------------------------------------------------------------------------
trace.step("3. Retries: .with_retry() on a Runnable, ModelRetryMiddleware in an agent")

flaky = FlakyChatModel(inner=cheap, fail_first=2)
robust = flaky.with_retry(stop_after_attempt=3, wait_exponential_jitter=True,
                          retry_if_exception_type=(ConnectionError, anthropic.RateLimitError,
                                                   anthropic.InternalServerError, anthropic.APIConnectionError))
start = time.perf_counter()
print(f"  🤖 {robust.invoke('Say OK.').text}   ({time.perf_counter() - start:.1f}s, {flaky.calls} calls)")
# EXPONENTIAL BACKOFF: wait ~1s, then ~2s, then ~4s... so a struggling server gets room to recover.
# JITTER: add randomness, so 1,000 clients that failed at the same moment don't all retry at the same
# moment (the "thundering herd").

# In an agent: the same thing as middleware, around every model call.
flaky_agent_model = FlakyChatModel(inner=cheap, fail_first=1)
agent = create_agent(flaky_agent_model, tools=[], middleware=[
    ModelRetryMiddleware(max_retries=3, initial_delay=0.5, backoff_factor=2.0,
                         retry_on=(ConnectionError, anthropic.RateLimitError, anthropic.InternalServerError,
                                   anthropic.APIConnectionError, anthropic.APITimeoutError))])
r = agent.invoke({"messages": [{"role": "user", "content": "Say OK."}]})
print(f"  🤖 agent: {r['messages'][-1].text}")
# ⚠️ GOTCHA: ModelRetryMiddleware's default retry_on retries EVERY exception, including 400 Bad
# Request, which fails identically every time (and with a big prompt, costs money every time). Pass
# the retryable types explicitly, like above.


# ---------------------------------------------------------------------------
# 4. Fallbacks: a different model when one is down
# ---------------------------------------------------------------------------
trace.step("4. Fallbacks")

broken = init_chat_model("anthropic:claude-does-not-exist", max_tokens=200, max_retries=0)   # → 404
with_backup = broken.with_fallbacks([cheap])
print(f"  🤖 {with_backup.invoke('Say OK.').text}   (the primary failed with 404; the fallback answered)")

agent = create_agent(broken, tools=[], middleware=[ModelFallbackMiddleware(cheap)])
r = agent.invoke({"messages": [{"role": "user", "content": "Say OK."}]})
print(f"  🤖 agent with ModelFallbackMiddleware: {r['messages'][-1].text}")
# Real uses: a smaller model when the big one is overloaded; another region or provider (Bedrock,
# Vertex) during an outage; a different model when one REFUSES (Anthropic's API can do that for
# you on some models: the `fallbacks` request parameter).
# ⚠️ GOTCHA: a fallback model behaves differently (prompt following, tool use, output format).
# Run your eval suite (Phase 5) against the fallback too, or the outage becomes a quality incident.


# ---------------------------------------------------------------------------
# 5. Rate limiting on your side
# ---------------------------------------------------------------------------
trace.step("5. A client-side rate limiter")

limited = init_chat_model(HAIKU, max_tokens=20,
                          rate_limiter=InMemoryRateLimiter(requests_per_second=2, max_bucket_size=1))
start = time.perf_counter()
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(lambda i: limited.invoke(f"Reply with the number {i}."), range(6)))
print(f"  6 parallel calls at max 2/second took {time.perf_counter() - start:.1f}s (without the limiter: ~1s)")
# 💡 WHY limit yourself: your API key has limits (requests and tokens per minute). Hitting them gives
# 429s for EVERYONE using your app. Smoothing traffic on your side (a limiter, a queue, max_concurrency
# in LangGraph) is better than retrying after the fact. For several servers, use a shared limiter (Redis).


# ---------------------------------------------------------------------------
# 6. Caching identical calls
# ---------------------------------------------------------------------------
trace.step("6. Exact-match caching")

set_llm_cache(InMemoryCache())   # every LangChain model call now checks the cache first
for attempt in (1, 2):
    start = time.perf_counter()
    cheap.invoke("In one sentence: what is a vector database?")
    print(f"  attempt {attempt}: {time.perf_counter() - start:.2f}s")
set_llm_cache(None)
# The second call came from memory: ~0 s and $0. Good for repeated, non-personal requests (FAQ-style
# questions, eval re-runs, development). In production use a shared cache (Redis, SQLite).
# ⚠️ GOTCHA: an exact-match cache returns the SAME answer forever, even after your docs change, and
# must never mix users ("what's MY balance?"). Key it carefully and give it an expiry.
# Different idea, same word: PROMPT caching (Anthropic's cache_control) reuses the processed PREFIX of
# a long prompt and cuts its input cost ~90%. That's Phase 7's cost engineering.


# ---------------------------------------------------------------------------
# 7. Idempotent tools: a retry must not do things twice
# ---------------------------------------------------------------------------
trace.step("7. Idempotency: retried tools, one refund")

processed: dict[str, str] = {}   # in production: a database table with a unique key
payment_api_attempts = {"n": 0}


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    key = f"refund:{order_id}:{amount}"           # the IDEMPOTENCY KEY: same request → same key
    if key in processed:
        return processed[key] + " (already done; not repeated)"
    payment_api_attempts["n"] += 1
    if payment_api_attempts["n"] == 1:            # the payment API times out AFTER charging...
        processed[key] = f"Refunded ${amount} on {order_id}."
        raise TimeoutError("payment API timed out (but the refund went through!)")
    processed[key] = f"Refunded ${amount} on {order_id}."
    return processed[key]


refund_agent = create_agent(cheap, tools=[issue_refund], middleware=[
    ToolRetryMiddleware(max_retries=2, initial_delay=0.2, retry_on=(TimeoutError,))],
    system_prompt="You process refunds that staff ask for.")
r = refund_agent.invoke({"messages": [{"role": "user", "content": "Refund $29 on order A-2002."}]})
print(f"  🤖 {r['messages'][-1].text[:160]}")
print(f"  refunds actually made: {len(processed)} (payment API called {payment_api_attempts['n']} time(s))")
# The first attempt "timed out" but had already refunded. The retry found the key and did NOT refund
# again. Real payment APIs (Stripe etc.) accept an idempotency key for exactly this reason.
# 💡 WHY: Phase 4 lesson 02 warned that retried nodes run again from the top. Any tool with side
# effects that can be retried (by middleware, by LangGraph, or by the model calling it twice) needs
# an idempotency key.

# 🧪 TRY:
#   1. Set fail_first=5 in section 3. What happens after the last retry? How should the app tell the user?
#   2. Write a CIRCUIT BREAKER: after 3 failures in a row, skip the primary model for 30 seconds and go
#      straight to the fallback. Why is that better than retrying every request during an outage?
#   3. Remove the idempotency check in issue_refund. How many refunds happen now?
#   4. Use .with_retry() and .with_fallbacks() together: retry the primary twice, then fall back.
