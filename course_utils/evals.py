"""
course_utils.evals: a small eval harness. Phase 5 lesson 01 builds the same thing step by step.

    from course_utils import evals

    dataset = evals.load_jsonl("05-observability-evals/data/support_eval.jsonl")
    exp = evals.run_experiment("rag-v1", target, dataset, [must_include, correctness])
    evals.show(exp)
    evals.compare(exp_a, exp_b)
    evals.save(exp, folder)

The pieces:
  - an EXAMPLE is a dict from the dataset: an input (e.g. "question") plus what a good output looks like
  - a TARGET is the thing you test: target(example) -> output dict. Put the answer in output["answer"],
    and optionally output["cost"] (USD) and anything evaluators need (retrieved ids, tool calls...)
  - an EVALUATOR scores one output: evaluator(example, output) -> {"key", "score", "comment"}
    (or a list of those). Scores are numbers from 0 to 1; True/False count as 1/0.
  - an EXPERIMENT = one target run over the whole dataset, with every evaluator's scores
"""

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from rich.markup import escape
from rich.table import Table

from course_utils import trace as t


def load_jsonl(path: str | Path) -> list[dict]:
    """One JSON object per line → a list of dicts."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def cost_of(message) -> float:
    """USD cost of one LangChain AIMessage, from its usage_metadata and the course price table.
    Prompt caching (Phase 7 lesson 04): LangChain's input_tokens INCLUDES cached tokens, which are billed
    differently: cache reads at ~0.1x the input price, cache writes (5-minute cache) at ~1.25x, 1-hour cache writes at ~2x."""
    usage = getattr(message, "usage_metadata", None) or {}
    model = (getattr(message, "response_metadata", None) or {}).get("model_name", "claude-opus-5-5")
    pin, pout = t.PRICES.get(model, t.PRICES["claude-opus-5-5"])
    details = usage.get("input_token_details") or {}
    cache_read = details.get("cache_read", 0) or 0
    # LangChain reports cache WRITES as ephemeral_5m/1h_input_tokens (cache_creation may say 0)
    write_5m = details.get("ephemeral_5m_input_tokens", 0) or 0
    write_1h = details.get("ephemeral_1h_input_tokens", 0) or 0
    if not (write_5m or write_1h):
        write_5m = details.get("cache_creation", 0) or 0
    plain = usage.get("input_tokens", 0) - cache_read - write_5m - write_1h
    return (plain * pin + cache_read * pin * 0.1 + write_5m * pin * 1.25 + write_1h * pin * 2.0
            + usage.get("output_tokens", 0) * pout) / 1e6


def _as_list(result) -> list[dict]:
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


def run_experiment(name: str, target, dataset: list[dict], evaluators: list, max_workers: int = 4,
                   metadata: dict | None = None) -> dict:
    """Run target on every example (in parallel), then every evaluator on every output."""

    def run_one(example: dict) -> dict:
        start = time.perf_counter()
        try:
            output, error = target(example), None
        except Exception as e:   # a crash is a result too: score it as a failure, don't stop the run
            output, error = {"answer": ""}, f"{type(e).__name__}: {e}"
        latency = time.perf_counter() - start
        scores, comments = {}, {}
        for evaluator in evaluators:
            try:
                for r in _as_list(evaluator(example, output)):
                    scores[r["key"]] = float(r["score"]) if r["score"] is not None else None
                    if r.get("comment"):
                        comments[r["key"]] = r["comment"]
            except Exception as e:
                comments[getattr(evaluator, "__name__", "evaluator")] = f"evaluator crashed: {e}"
        return {"id": example["id"], "example": example, "output": output, "scores": scores,
                "comments": comments, "latency": latency, "error": error}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(run_one, dataset))   # map keeps the dataset order

    keys = sorted({k for r in rows for k in r["scores"]})
    summary = {}
    for k in keys:
        vals = [r["scores"][k] for r in rows if r["scores"].get(k) is not None]
        summary[k] = statistics.mean(vals) if vals else None
    summary["latency_p50"] = statistics.median(r["latency"] for r in rows)
    summary["cost_total"] = sum(r["output"].get("cost", 0) or 0 for r in rows)
    summary["errors"] = sum(1 for r in rows if r["error"])
    return {"name": name, "created": datetime.now().isoformat(timespec="seconds"),
            "metadata": metadata or {}, "rows": rows, "summary": summary}


def _fmt(v) -> str:
    if v is None:
        return "-"
    if v in (0.0, 1.0):
        return "[green]✔[/]" if v == 1.0 else "[red]✘[/]"
    return f"{v:.2f}"


def show(exp: dict, comments: bool = True) -> None:
    """Print one experiment: a row per example, a column per score, then the averages."""
    keys = [k for k in exp["summary"] if k not in ("latency_p50", "cost_total", "errors")]
    table = Table(title=f"🧪 {exp['name']}", show_lines=False)
    table.add_column("example")
    for k in keys:
        table.add_column(k, justify="center")
    table.add_column("latency", justify="right")
    for r in exp["rows"]:
        table.add_row(r["id"] + (" [red](error)[/]" if r["error"] else ""),
                      *[_fmt(r["scores"].get(k)) for k in keys], f"{r['latency']:.1f}s")
    s = exp["summary"]
    table.add_row("[bold]average[/]", *[f"[bold]{s[k]:.0%}[/]" if s[k] is not None else "-" for k in keys],
                  f"p50 {s['latency_p50']:.1f}s")
    t.console.print(table)
    t.console.print(f"   cost: ${s['cost_total']:.4f}   errors: {s['errors']}")
    if comments:
        for r in exp["rows"]:
            for k, c in r["comments"].items():
                if r["scores"].get(k) not in (1.0,):   # only explain what failed
                    t.console.print(f"   [dim]{escape(r['id'])} · {k}:[/] {escape(c[:220])}")


def compare(a: dict, b: dict) -> None:
    """Side-by-side averages, and the examples whose scores changed between two experiments."""
    keys = [k for k in a["summary"] if k in b["summary"]]
    table = Table(title=f"⚖️  {a['name']}  vs  {b['name']}")
    for col in ["metric", a["name"], b["name"], "change"]:
        table.add_column(col, justify="right")
    for k in keys:
        va, vb = a["summary"][k], b["summary"][k]
        if va is None or vb is None:
            continue
        if k in ("latency_p50", "cost_total", "errors"):
            fa, fb, delta = (f"{va:.2f}", f"{vb:.2f}", f"{vb - va:+.2f}") if k != "cost_total" else \
                            (f"${va:.4f}", f"${vb:.4f}", f"{vb - va:+.4f}")
        else:
            fa, fb = f"{va:.0%}", f"{vb:.0%}"
            delta = f"[green]{vb - va:+.0%}[/]" if vb > va else (f"[red]{vb - va:+.0%}[/]" if vb < va else "0")
        table.add_row(k, fa, fb, delta)
    t.console.print(table)
    by_id = {r["id"]: r for r in a["rows"]}
    for rb in b["rows"]:
        ra = by_id.get(rb["id"])
        if not ra:
            continue
        changed = [k for k in rb["scores"] if ra["scores"].get(k) != rb["scores"].get(k)]
        for k in changed:
            arrow = "📈" if (rb["scores"][k] or 0) > (ra["scores"].get(k) or 0) else "📉"
            t.console.print(f"   {arrow} {rb['id']} · {k}: {_fmt(ra['scores'].get(k))} → {_fmt(rb['scores'][k])}")


def save(exp: dict, folder: str | Path) -> Path:
    """Write the experiment as JSON (e.g. to compare with tomorrow's run). Returns the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{exp['name']}-{exp['created'].replace(':', '')}.json"
    path.write_text(json.dumps(exp, indent=2, default=str), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# A reusable LLM-as-judge (Phase 5 lessons 01-02 explain each design choice)
# ---------------------------------------------------------------------------
CORRECTNESS_PROMPT = """You are grading a customer-support answer against a reference answer.

Question: {question}
Reference answer (the facts a correct answer must agree with): {reference}
Answer to grade: {answer}

Rules:
- CORRECT: agrees with every key fact in the reference. Different wording is fine. Extra details that
  are not in the reference are fine too: you can't verify them, so ignore them unless they contradict
  the reference. (Whether extra details are grounded is a different evaluator's job.)
- INCORRECT: contradicts the reference, or misses a key fact the question asks for.
- If the reference says the information isn't available, the answer is CORRECT only if it says it
  doesn't know (and doesn't make something up).
Write the explanation first, then the verdict."""


def correctness_judge(model, key: str = "correct"):
    """Make an evaluator that asks `model` whether output["answer"] agrees with example["reference"]."""
    from typing import Literal

    from pydantic import BaseModel, Field

    class Verdict(BaseModel):
        # ⚠️ named "explanation", not "reasoning": asking newer models to write out their "reasoning"
        # can trigger a reasoning_extraction refusal (Phase 5 lesson 02).
        explanation: str = Field(description="How the answer compares with each key fact of the reference")
        verdict: Literal["CORRECT", "INCORRECT"]

    judge = model.with_structured_output(Verdict, method="json_schema")

    def evaluator(example: dict, output: dict) -> dict:
        v = judge.invoke(CORRECTNESS_PROMPT.format(question=example["question"], reference=example["reference"],
                                                   answer=output.get("answer", "")))
        return {"key": key, "score": v.verdict == "CORRECT", "comment": v.explanation}

    evaluator.__name__ = key
    return evaluator


GROUNDEDNESS_PROMPT = """Check whether an answer is supported by the documents it was based on.

Documents:
{documents}

Answer:
{answer}

List every factual claim in the answer that the documents do NOT support (names, numbers, policies,
features). Saying "I don't know" or asking the user to contact support is not a claim. Then decide:
grounded = true only if there are no unsupported claims."""


def groundedness_judge(model, key: str = "grounded"):
    """Reference-free judge: are the claims in output["answer"] supported by output["documents"]?
    Needs no reference answer, so it works on production traffic (Phase 5 lessons 02 and 06)."""
    from pydantic import BaseModel, Field

    class Grounded(BaseModel):
        unsupported_claims: list[str] = Field(description="Claims NOT supported by the documents")
        grounded: bool

    judge = model.with_structured_output(Grounded, method="json_schema")

    def evaluator(example: dict, output: dict) -> dict:
        g = judge.invoke(GROUNDEDNESS_PROMPT.format(documents=output.get("documents", ""), answer=output.get("answer", "")))
        return {"key": key, "score": g.grounded, "comment": "; ".join(g.unsupported_claims)}

    evaluator.__name__ = key
    return evaluator
