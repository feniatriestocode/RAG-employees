# RAG-employees: Policy Query Assistant

An agentic assistant that answers employee questions about internal policies
with **factually correct, cited, version-aware** guidance. Ask it about the
current policy, or about the policy as it stood in a specific year or version
("Based on the 2020 policy, can I refund without a receipt?").

The PoC uses the ApexNova Commerce Group customer-management guidelines
(2020, 2021, 2022 and 2024 editions, PDF). The design is built to scale to
many more documents and much larger files.

> **Status:** Task 1 (architecture) is done. The agent API (Task 2) and UI
> (Task 3) are being built. Sections marked _planned_ describe the target
> and are not yet runnable.

---

## Why this design

Correctness is the main goal, so the system is built around these rules:

- **Evidence or nothing.** Every statement in an answer must cite a policy passage retrieved in the same turn. A verification step rejects answers with missing, invented or misquoted citations.
- **Deterministic version resolution.** "2020", "March 2022" or "current" is mapped to a concrete document version by code and a database lookup, not by the LLM. Retrieval is filtered to that version, so text from another year cannot leak into the answer.
- **Transparent scope.** Every answer names the policy version it is based on. When no year is given, it uses the version in effect today and says so.
- **Abstain over guess.** If the evidence is insufficient, the assistant says the policy does not cover the question and suggests escalation.
- **Auditable.** Each answer is logged with the question, resolved version, retrieved chunk ids and model/prompt versions.

Example of the target answer shape:

> **Decline the refund request** (based on: Customer Management Policy, 2020)
> - Refunds are only allowed within 7 days of purchase
> - A physical paper receipt is required
> - Politely explain the policy and offer manager escalation if needed
>
> _Sources: [§ Refunds, p. x], [§ Proof of purchase, p. y]_

## Architecture

| | |
|---|---|
| **Production architecture** | [docs/diagrams/01-production-architecture.md](docs/diagrams/01-production-architecture.md) · [draw.io](docs/diagrams/production-architecture.drawio) |
| **High-level flow** (ingestion, query path, LangGraph agent, example sequence) | [docs/diagrams/02-high-level-flow.md](docs/diagrams/02-high-level-flow.md) |
| **Design choices, data model, assumptions** | [docs/architecture.md](docs/architecture.md) |
| **Implementation decision log** (what was chosen, why, alternatives) | [docs/decisions.md](docs/decisions.md) |

![Production architecture](docs/diagrams/rendered/production-architecture.png)

**In short:**

- **Ingestion (async):** PDF upload → validation and dedupe (SHA-256) → object storage → queue → layout-aware parsing → metadata (year, version, effective dates) → section-aware chunking → embeddings → atomic activation of the new version in Postgres.
- **Query (sync):** FastAPI `POST /v1/chat` → LangGraph agent: understand the query → resolve the policy version → tool-driven hybrid retrieval (vector + full-text, version-filtered, reranked) → grade the evidence → generate a structured answer → verify the citations → persist session memory and the audit record.
- **Storage:** PostgreSQL + pgvector holds the documents, versions, chunks, embeddings, full-text index, session checkpoints and audit log.

![LangGraph agent flow](docs/diagrams/rendered/flow-agent-langgraph.png)

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI, Pydantic |
| Agent orchestration | LangGraph (Postgres checkpointer for per-session memory) |
| Vector + keyword store | PostgreSQL 17 + pgvector 0.8 (HNSW, filtered iterative scan), Postgres full-text search |
| PDF processing | PyMuPDF, layout-aware (headings from font size/weight, page numbers kept); OCR fallback planned |
| LLM | Google Gemini (AI Studio free tier): `gemini-3.5-flash-lite` with fallback models and a cool-down circuit breaker; switchable via `.env` |
| Embeddings / reranking | Local ONNX models via fastembed: `BAAI/bge-base-en-v1.5` embeddings, `ms-marco-MiniLM-L-12-v2` cross-encoder (no API key, CPU) |
| Deployment | Cloud-agnostic (Kubernetes + managed services); Docker Compose locally |
| UI | Streamlit |

## Repository layout

```text
RAG-employees/
├── src/rag/
│   ├── ingestion/     # PDF parsing, metadata extraction, chunking
│   ├── embeddings/    # embedding model client
│   ├── vectorstore/   # Postgres/pgvector access, schema
│   ├── retrieval/     # hybrid search, reranking, version resolution
│   ├── generation/    # LangGraph agent, prompts, answer verification
│   ├── api/           # FastAPI app and routes
│   ├── config.py      # settings (env vars / .env)
│   ├── models.py      # domain dataclasses
│   ├── services.py    # composition root (wiring)
│   └── cli.py         # `rag` command line
├── ui/                # chat UI (+ document upload)
├── data/
│   ├── raw/           # source policy PDFs (not committed)
│   └── eval/          # evaluation questions and expected answers
├── evaluation/        # offline evaluation harness
├── tests/             # unit/ (no services needed) and integration/ (Postgres + PDFs)
├── docs/
│   ├── architecture.md
│   └── diagrams/      # Mermaid, draw.io, rendered PNG/SVG
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

## Getting started

Ingestion, retrieval and the agent (with session memory) work today from the command line. The REST API and the UI come next.

Prerequisites: Docker with Compose, Python 3.11+ and [uv](https://docs.astral.sh/uv/). The agent will also need a free Gemini API key from [Google AI Studio](https://aistudio.google.com) (`GOOGLE_API_KEY` in `.env`).

```bash
cp .env.example .env
```

```bash
uv venv -p 3.11 .venv && uv pip install -e ".[dev]"
```

```bash
docker compose up -d db
```

Put the policy PDFs in `data/raw/PDF/`, then:

```bash
.venv/bin/rag ingest data/raw/PDF
```

```bash
.venv/bin/rag versions
```

```bash
.venv/bin/rag search "refund without a receipt after 10 days" --year 2020
```

Ask the agent (needs `GOOGLE_API_KEY` in `.env`):

```bash
.venv/bin/rag ask "A customer wants a refund 10 days after purchase, without a receipt but with a bank transaction on their phone. Based on the 2020 policy, what should I do?" --session demo
```

```bash
.venv/bin/rag ask "And what would the current policy say?" --session demo
```

The second question is a follow-up: the agent recalls the situation from session memory and answers from the 2024 version. Use `rag chat` for an interactive conversation and `--json` to see the full structured response (citations, versions used, verification result).

`ingest` is idempotent: identical files are skipped by SHA-256. The first run downloads the local models (about 0.3 GB) into `~/.cache/rag-employees/models`. `search` shows how a year is resolved to a policy version (for example, 2023 has no edition, so the 2022 version applies) and the ranked evidence with citations. No LLM is involved.

### Tests and code quality

```bash
.venv/bin/pytest
```

```bash
.venv/bin/pytest -m integration
```

```bash
.venv/bin/ruff check src tests && .venv/bin/mypy src
```

Unit tests need no services. Integration tests need `docker compose up -d db` and the PDFs.

### API _(planned)_

```http
POST /v1/chat
{ "session_id": "s-42", "message": "Based on the 2020 policy, can I refund without a receipt after 10 days?" }
```

Response: the answer, its citations (document, version, section, page), the policy version used and a verification status.

## Evaluation _(planned)_

`data/eval/questions.json` holds questions with expected answers and the expected policy version. The harness in `evaluation/` reports answer correctness, citation precision, version accuracy and abstention behaviour. It is meant to run as a CI gate, so changes to prompts or models cannot silently lower accuracy.

## Roadmap

- [x] **Task 1:** Architecture diagrams (production + high-level flow) and design notes
- [ ] **Task 2:** Agentic Policy Query API
  - [x] Foundations: settings, logging, Postgres + pgvector, schema
  - [x] PDF ingestion: layout-aware parsing, version metadata, section-aware chunks, local embeddings
  - [x] Retrieval: deterministic version resolution, hybrid search (vector + full-text), reranking
  - [x] Agent tools and LangGraph graph (evidence grading, structured answers, citation verification)
  - [x] Session memory (LangGraph Postgres checkpointer, per `session_id`)
  - [ ] FastAPI endpoints, audit log
- [ ] **Task 3:** Chat UI with error/retry states, plus the document upload and ingestion page
- [ ] Evaluation harness and test suite

## Assumptions

See [docs/architecture.md § Assumptions](docs/architecture.md#6-assumptions-please-confirm-or-correct). In particular: the four PDFs are yearly editions of one policy family, and "the 2020 policy" means the version in effect during 2020.
