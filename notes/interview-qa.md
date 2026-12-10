# Interview Q&A: in my own words

Answer each question after the lesson that covers it. Short, clear, with an example.
Rewrite answers as your understanding improves. This becomes your interview prep doc.

## Phase 0–1: LLM basics & agents
### What is a token, and why do engineers care?

### What does it mean that the model is "stateless"?

### Agent vs. workflow: what's the difference? When do you use each?

### Walk through a tool call, message by message.

### How do you keep an agent safe and within budget?

## Phase 2: RAG
### What is RAG, and when would you use it instead of fine-tuning?

### What is an embedding? How does semantic search work?

### How do you choose a chunk size? What does overlap do?

### Why use hybrid search? How does Reciprocal Rank Fusion work?

### What does a reranker do, and why not use it for the whole search?

### How do you evaluate a RAG system? (retrieval metrics vs answer quality)

### Your RAG bot gives a wrong answer. How do you debug it?

### How do you stop a RAG bot from hallucinating? From leaking one customer's data to another?

### Classic RAG vs agentic RAG: trade-offs?

## Phase 3: LangChain + LangSmith
### What is a Runnable / LCEL? When would you NOT use LCEL?

### What does `create_agent` do under the hood?

### How does a tool's docstring affect agent behaviour?

### How does conversation memory work in a LangChain agent (checkpointer, thread_id)?

### What is middleware in LangChain agents? Give 3 production uses.

### How do you debug an agent that gives a confident but wrong answer?

### LangChain vs the raw provider SDK: trade-offs? When would you pick each?

### What do you look at in a LangSmith trace? How do tags, metadata and feedback help in production?

## Phase 4: LangGraph
### When would you use LangGraph instead of `create_agent` (or no framework)?

### What are state, reducers and super-steps? Why do parallel nodes need a reducer?

### How does a checkpointer work? What do threads, `get_state_history` and time travel give you?

### Short-term vs long-term memory in an agent: how would you build each? What are the risks?

### How does human-in-the-loop work with `interrupt()`? Why must code before it be idempotent?

### Workflow vs agent: name 4 workflow patterns and when you'd pick each.

### Supervisor + subagents vs handoffs: trade-offs? What is context isolation?

### Walk through a multi-agent research system you built. What did it cost, and what would you change for production?

## Phase 5: Observability & evals
### How do you evaluate an LLM app before shipping it? What's in your eval set?

### Code evaluators vs LLM-as-judge vs human review: when do you use each?

### How do you know your LLM judge is trustworthy? What biases do judges have?

### How do you evaluate an agent beyond its final answer?

### Your new prompt scores 2% higher. Do you ship it? How do you deal with noise?

### What would you monitor for an LLM app in production? Which alerts would you set?

### What is OpenTelemetry, and why use it alongside (or instead of) LangSmith?

### How do production failures make your evals better over time?

## Phase 6: Ecosystem
### What is prompt injection? Direct vs indirect, and why is indirect worse for agents?

### How would you secure an agent that reads untrusted content (emails, web pages, tickets)?

### What is the "lethal trifecta"? Give an example and how you'd break it.

### Input vs output vs tool guardrails: give an example of each.

### Which API errors do you retry, and how? What is an idempotency key and when do you need one?

### How do you design for a model provider outage?

### LangGraph vs Pydantic AI vs OpenAI Agents SDK vs CrewAI: when would you pick each?

### How do you measure whether a security defence works without breaking the product?

## Phase 7: Production
### How do you serve an agent over HTTP? Why SSE for streaming, and what events do you send?

### How does human-in-the-loop work across HTTP requests and server restarts?

### Why should API servers be stateless? Where do conversations live?

### What would you log for every LLM request, and why?

### How do you estimate and reduce the cost of an LLM feature? Walk through the levers.

### What is prompt caching, and when doesn't it help?

### Design an AI support agent for 10,000 tickets a day (with numbers).

### What breaks when you go from one server process to many?

## Phase 8: Claude Code & agent tooling
### Walk me through what happens inside a coding agent when I ask it to fix a failing test.

### How would you stop a coding agent from leaking secrets? Name at least three layers.

### What is progressive disclosure, and where does it show up in agent design?

### What is MCP, and how does it relate to tool calling? Tools vs resources vs prompts?

### Why do multi-agent systems use subagents? What's the trade-off?

### Prompt instructions vs hooks/middleware for agent guardrails: when do you need each?

### How would you run an AI agent safely in CI? What can go wrong?

### Raw API vs a framework vs an agent SDK: how do you choose for a new product?
