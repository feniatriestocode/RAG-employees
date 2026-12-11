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
| Vector + keyword store | PostgreSQL 16 + pgvector (HNSW), Postgres full-text search |
| PDF processing | Layout-aware parser with page and heading extraction (OCR fallback planned) |
| LLM | Google Gemini (AI Studio free tier) behind a provider-agnostic LangChain client; switchable via `.env` |
| Embeddings | Local sentence-transformers model (no API key, reproducible) |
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
│   ├── config.py      # settings (models, chunk size, top-k)
│   └── pipeline.py    # query flow entry point
├── ui/                # chat UI (+ document upload)
├── data/
│   ├── raw/           # source policy PDFs (not committed)
│   └── eval/          # evaluation questions and expected answers
├── evaluation/        # offline evaluation harness
├── tests/
├── docs/
│   ├── architecture.md
│   └── diagrams/      # Mermaid, draw.io, rendered PNG/SVG
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

## Getting started _(planned)_

Prerequisites: Docker with Compose, Python 3.11+, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com) (`GOOGLE_API_KEY` in `.env`).

```bash
cp .env.example .env          # then fill in your keys
```

```bash
docker compose up -d          # Postgres/pgvector, API, worker, UI
```

```bash
# ingest the policy PDFs placed in data/raw/
python -m rag.ingestion data/raw/
```

The API will be available at `http://localhost:8000` (OpenAPI docs at `/docs`), and the UI at the address printed by Compose.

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
- [ ] **Task 2:** Agentic Policy Query API (LangGraph, tools, session memory, citations, verification)
- [ ] **Task 3:** Chat UI with error/retry states, plus the document upload and ingestion page
- [ ] Evaluation harness and test suite

## Assumptions

See [docs/architecture.md § Assumptions](docs/architecture.md#6-assumptions-please-confirm-or-correct). In particular: the four PDFs are yearly editions of one policy family, and "the 2020 policy" means the version in effect during 2020.
