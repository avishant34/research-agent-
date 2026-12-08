# Production Multi-Agent Research Agent

LangGraph-based multi-agent research system with mandatory grounding, citation verification, hybrid retrieval, and structured evaluation.

## Overview

This project implements an agentic research pipeline that retrieves evidence, grades relevance, extracts atomic claims, audits citations, and generates a grounded report. The generator is constrained to verified claims only. When evidence is insufficient after retries, the system abstains instead of inventing facts.

Core flow:

1. Plan and decompose the query  
2. Hybrid retrieve (private KB, dense vectors, BM25, web)  
3. Grade documents and rewrite the query if needed  
4. Extract claims and verify them against source text  
5. Optional human-in-the-loop review  
6. Write a structured report with confidence, sources, and evaluation metrics  

## Key Features

- **Intent router** — research vs chitchat vs refuse at entry
- **Parallel sub-query fan-out** — LangGraph `Send` across planned sub-questions
- **Sufficiency / gap check** — write, research more, or abstain
- **Passage-level evidence quotes** on verified claims
- **Contradiction flags** across sources
- **Mandatory grounding** — Final answer is built only from verified claims; model-only knowledge is not used  
- **Citation audit** — Each claim is checked against the cited source passage  
- **Self-correcting retrieval** — Relevance grading with query rewrite (max retries configurable)  
- **Hybrid retrieval** — Private knowledge base, Pinecone dense search, BM25 sparse search, Tavily web search  
- **Private KB priority** — Internal documents ranked higher via configurable boost  
- **Domain controls** — Whitelist / blacklist for source URLs  
- **Multi-agent specialization** — Planner, Researcher, Grader, Claim Extractor, Critic/Auditor, Writer  
- **Structured output** — Pydantic models for claims, sources, and the final report  
- **Confidence & limitations** — Overall confidence score and explicit limitation notes  
- **Human-in-the-loop** — Optional interrupt before the Writer; resume via API or `Command`  
- **Budgets** — Token and cost limits with hard stop  
- **Observability** — Node-level traces; LangSmith-ready  
- **Evaluation** — Faithfulness, citation accuracy, and answer relevancy metrics  
- **FastAPI server** — REST API for research, resume, health, and Pinecone admin  

## Architecture

```
User Query
    ↓
[Intent Router] research | chitchat | refuse
    ↓
[Planner] → Sub-questions
    ↓
[Parallel research_branch] (LangGraph Send, up to max_concurrency)
    ├── Hybrid retrieve (Private KB + Pinecone + BM25 + Tavily)
    ├── Grade relevance
    └── Compress research notes
    ↓
[Merge] graded docs + notes
    ↓
[Claim Extractor] atomic claims + evidence quotes
    ↓
[Critic + Citation Auditor] verify + contradictions
    ↓
[Sufficiency] write | research_more | abstain
    ↓
[HITL Gate] optional
    ↓
[Writer] grounded report + quotes + sources + eval + budget
```

### Agents

| Agent | Role |
|-------|------|
| Planner | Decompose query, set research strategy |
| Researcher | Hybrid retrieve across private, vector, sparse, and web sources |
| Grader | Score document relevance; trigger rewrite when weak |
| Rewriter | Reformulate query for the next retrieval attempt |
| Claim Extractor | Extract atomic claims from graded documents |
| Critic / Auditor | Fact-check claims and validate citations |
| Writer | Produce final grounded report or abstain |

## Tech Stack

| Layer | Technology |
|-------|------------|
| Orchestration | LangGraph (StateGraph, checkpointer, interrupt) |
| LLM | OpenAI / Anthropic via LangChain (`get_llm` factory); mock mode for offline runs |
| Embeddings | OpenAI `text-embedding-3-small` (configurable) |
| Vector store | Pinecone (namespaces: `private`, `public`); Weaviate hook |
| Sparse retrieval | In-process BM25 |
| Web search | Tavily |
| API | FastAPI + Uvicorn |
| Validation | Pydantic v2 |
| Persistence | MemorySaver (default); PostgresSaver when `POSTGRES_URI` is set |
| Cache | Redis (optional) |
| Observability | LangSmith (optional) |
| Evaluation | Built-in faithfulness / citation metrics; Ragas optional |

## Installation & Setup

### Requirements

- Python 3.10+
- (Optional) Pinecone, OpenAI/Anthropic, Tavily, Redis, Postgres API access

### Install

```bash
cd production_research_agent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Copy the example env file and set values as needed:

```bash
cp .env.example .env
```

| Variable | Purpose |
|----------|---------|
| `LLM_PROVIDER` | `openai` \| `anthropic` \| `mock` |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | LLM and embeddings |
| `TAVILY_API_KEY` | Live web search |
| `PINECONE_API_KEY` / `PINECONE_INDEX` | Dense vector retrieval |
| `POSTGRES_URI` | Durable checkpointer |
| `REDIS_URL` | Optional cache |
| `LANGCHAIN_API_KEY` / `LANGCHAIN_TRACING_V2` | LangSmith tracing |
| `ENABLE_HITL` | Human review before final report |
| `RESEARCH_API_KEY` | Optional API auth header `X-API-Key` |
| `RATE_LIMIT_PER_MIN` | Per-client rate limit (default 30) |
| `MAX_TOKENS_PER_RUN` / `MAX_COST_USD_PER_RUN` | Budget limits |
| `PRIVATE_KB_PRIORITY` / `PRIVATE_KB_BOOST` | Internal doc ranking |
| `DOMAIN_WHITELIST` / `DOMAIN_BLACKLIST` | Source domain filters |

### CLI (offline demo)

```bash
export PYTHONPATH=.
export ENABLE_HITL=false
export LLM_PROVIDER=mock
python main.py "How to reduce hallucinations in multi-agent RAG?"
```

### FastAPI server

```bash
export PYTHONPATH=.
export LLM_PROVIDER=mock          # or openai / anthropic
export ENABLE_HITL=false
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness and Pinecone status |
| GET | `/ready` | Readiness checks |
| POST | `/research` | Run full research pipeline |
| POST | `/research/stream` | NDJSON stream of traces + report |
| POST | `/research/resume` | Resume after HITL interrupt |
| POST | `/admin/pinecone/seed` | Upsert seed documents |
| GET | `/admin/pinecone/status` | Index stats |
| GET | `/docs` | Swagger UI |

Example:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "How to reduce hallucinations in LangGraph?"}'
```

### Pinecone

```bash
export PINECONE_API_KEY=pcsk_...
export PINECONE_INDEX=research-agent
export OPENAI_API_KEY=sk-...   # embeddings

python scripts/seed_pinecone.py
# or: curl -X POST http://localhost:8000/admin/pinecone/seed
```

Namespaces:

- `private` — internal documents (higher priority)  
- `public` — public / seeded corpus  

`hybrid_retrieve()` queries Pinecone, merges with BM25 and Tavily, then applies private boost and domain filters.

### Human-in-the-loop

```python
from core.graph import run_research

result = run_research("...", thread_id="t1")  # may interrupt when ENABLE_HITL=true

result = run_research(
    "...",
    thread_id="t1",
    resume={"approved": True, "feedback": "Looks good"},
)
```

Via API:

```bash
# Start with HITL
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "...", "enable_hitl": true}'

# Resume
curl -X POST http://localhost:8000/research/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "api-xxx", "approved": true, "feedback": "LGTM"}'
```

### Report shape

Each completed run returns a structured report including:

- Grounded answer with inline source IDs  
- Verified claims (support status, confidence, verification note)  
- Sources (title, URL, date, snippet, credibility)  
- Evaluation (`faithfulness`, `citation_accuracy`, `answer_relevancy`)  
- Budget summary (tokens, cost, call count)  

## Tests

```bash
export PYTHONPATH=.
export LLM_PROVIDER=mock
export ENABLE_HITL=false
pytest tests/ -v
```

Coverage includes retrieval (BM25/hybrid), agents (planner/grader/critic/writer), full graph e2e, budget isolation, and FastAPI endpoints.

## Project layout


```
production_research_agent/
├── api/server.py              # FastAPI app
├── agents/                    # Planner, Researcher, Grader, …
├── core/
│   ├── graph.py               # LangGraph StateGraph
│   ├── budget.py              # Token/cost tracker
│   └── persistence.py         # Checkpointer + Redis
├── tools/
│   ├── retrieval.py           # Hybrid retrieve
│   └── pinecone_store.py      # Pinecone client
├── schemas/                   # State + Pydantic models
├── evals/metrics.py           # Faithfulness / citation metrics
├── observability/tracing.py   # LangSmith helpers
├── scripts/seed_pinecone.py
├── config/settings.py
├── main.py
├── requirements.txt
└── .env.example
```
