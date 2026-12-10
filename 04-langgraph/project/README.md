# 🛠 Mini-project: multi-agent "startup research analyst"

Give it a startup idea and get a researched, sourced, critiqued report. It's an orchestrator-workers system
with a human in the loop, and it uses every idea from this phase:

```
plan ──► review_plan (⏸ you approve or edit) ──► research × N (parallel, Send) ──► write_report ⇄ critique ──► save
 smart        interrupt + Command(resume)          Haiku agents + web search        smart, max 2 revisions     markdown
```

```bash
uv run python 04-langgraph/project/startup_analyst.py "AI meeting notes for law firms"
uv run python 04-langgraph/project/startup_analyst.py --yes "..."    # skip the approval prompt
```
Set `TRACE=brief` in `.env` for readable output. A run costs about $0.10–0.30. One test run: 4 researchers,
11 model calls, ~160k input tokens, $0.25 with Sonnet 5.5 as `MODEL`. The report is saved in `workspace/`.

Example progress output:
```
   📋 planning the research...
📋 Research plan:
   1. [market] How many law firms in the US ... have adopted AI tools ...?
   2. [competitors] Which AI meeting note products ... target law firms ...?
   ...
Press Enter to approve, or type your own questions separated by ';' →
   🔎 [risks] What are the attorney-client privilege ... risks ...
   🔎 [market] ...                       ← all researchers start at once
   ✔ [competitors] done
   ...
   ✍️  writing the report
   🧑‍⚖️ critique: needs work: ... the executive summary is not 3 sentences ...
   ✏️  revising the report (round 1)
   💾 saved 04-langgraph/project/workspace/ai-meeting-notes-for-law-firms.md
```

## Read the code in this order
1. `AnalystState`: which keys have reducers, and why `findings` needs one.
2. `build_graph()`: draw it on paper, then check with `graph.get_graph().draw_mermaid()`.
3. `assign_researchers` + `research`: the map step. What does each researcher receive, and what does it NOT see?
4. `review_plan` + the `while True` loop in `main()`: how a CLI handles an interrupt. A web app does the
   same thing across two HTTP requests (Phase 7).
5. `write_report` ⇄ `critique`: reflection with a cap. In the test run the critique still failed after 2
   revisions (the report ran over 700 words). What would you change: the rubric, the writer prompt, or the cap?

## Your tasks (do at least 1–4)
1. **Make it yours.** Run it on 2 ideas from `notes/ideas.md`. Read the reports critically: which claims are
   sourced, which are padding? Add one rubric item that catches the worst problem you found.
2. **Cost and quality.** Find the expensive steps (`/cost`-style totals, or LangSmith). Try `max_uses=2`, a
   smaller `max_tokens` for researchers, or Sonnet as the writer. Record cost vs report quality in a table here.
3. **Persistence + resume.** Swap `InMemorySaver` for `SqliteSaver`, print the `thread_id`, and add a
   `--resume <thread_id>` flag. Kill the program while it waits for plan approval, then resume it.
4. **Better human-in-the-loop.** Let the human also approve the FINAL report before saving: an interrupt in
   `save` showing the critique result, with options: save / revise once more / discard.
5. **Your documents too.** Give researchers a second tool: `search_my_docs` over a folder of your notes or PDFs
   (copy it from the Phase 3 project). Route "internal" questions to it and "market" questions to the web.
6. **Stretch: a researcher subgraph.** Replace the single researcher agent with a subgraph: generate queries →
   search → check that each finding has a source URL → retry once if not. Stream it with `subgraphs=True`.
7. **Stretch: evals.** Save 3 reports and write a rubric-based LLM judge that scores them. You'll grow this into a
   full eval suite in Phase 5.

## Interview talking points
- Why orchestrator-workers: research questions are independent, so they run in parallel with small,
  focused contexts. Only short findings reach the writer.
- Where the human sits and why: approving the plan is cheap and prevents wasted research spend.
- Why the critic is a separate call with a rubric, and why the loop is capped.
- What you'd add for production: persistence (Postgres), retries on researchers, a budget cap, evals
  (Phase 5), and a UI that streams progress (Phase 7).
- Compare with Anthropic's [multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system):
  what did they do that you didn't, and why?
