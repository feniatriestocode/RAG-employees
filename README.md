# RAG-employees: Policy Query Assistant

An assistant that answers employees' questions about internal policies with
**correct, cited, version-aware** guidance. You can ask about the current
policy, or about the policy as it was in a specific year or version
("Based on the 2020 policy, can I refund without a receipt?").

The PoC runs on the ApexNova Commerce Group customer management guidelines
(the 2020, 2021, 2022 and 2024 editions, as PDFs). The design is meant to
scale to many more documents and much bigger files.

> **Status:** all three tasks are done: the architecture (Task 1), the agentic API
> with its evaluation (Task 2) and the chat UI with document upload (Task 3).

---

## Why it's built this way

Getting the answer right is the whole point, so the system sticks to a few rules:

- **Evidence or nothing.** Every statement in an answer has to cite a policy passage found for that question. A verification step throws out answers with missing, made-up or misquoted citations.
- **Code picks the version.** "2020", "March 2022" or "current" gets turned into an actual document version by code and a database lookup, not by the LLM. Search only looks inside that version, so text from another year can't sneak into the answer.
- **You always know the scope.** Every answer says which policy version it's based on. If you don't give a year, it uses the version in effect today and tells you so.
- **"I don't know" beats a guess.** If the evidence isn't enough, the assistant says the policy doesn't cover it and suggests asking a manager.
- **Everything is traceable.** Each answer is logged with the question, the version used, the passages cited, and the model and prompt versions.

Here's the shape of answer I'm after:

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
| **High-level flow** (ingestion, the query path, the LangGraph agent, an example sequence) | [docs/diagrams/02-high-level-flow.md](docs/diagrams/02-high-level-flow.md) |
| **Design choices, data model, assumptions** | [docs/architecture.md](docs/architecture.md) |
| **Decision log** (what I picked, why, and what I passed on) | [docs/decisions.md](docs/decisions.md) |
| **Evaluation results** | [docs/evaluation.md](docs/evaluation.md) |

![Production architecture](docs/diagrams/rendered/production-architecture.png)

**The short version:**

- **Ingestion (in the background):** PDF upload → validate and skip duplicates (SHA-256) → object storage → queue → layout-aware parsing → metadata (year, version, effective dates) → chunks that follow the sections → embeddings → the new version goes live in Postgres in one transaction.
- **Questions (live):** FastAPI `POST /v1/chat` → LangGraph agent: understand the question → pick the policy version → hybrid search driven by tools (meaning plus keywords, limited to that version, reranked) → judge the evidence → write a structured answer → check the citations → save the session memory and the audit record.
- **Storage:** PostgreSQL with pgvector holds the documents, versions, chunks, embeddings, full-text index, session checkpoints and the audit log.

![LangGraph agent flow](docs/diagrams/rendered/flow-agent-langgraph.png)

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI, Pydantic |
| Agent orchestration | LangGraph (a Postgres checkpointer for per-session memory) |
| Vector and keyword store | PostgreSQL 17 with pgvector 0.8 (HNSW, filtered iterative scans), plus Postgres full-text search |
| PDF processing | PyMuPDF, reading the layout (headings from font size and weight, page numbers kept). OCR fallback is planned |
| LLM | Google Gemini on the free AI Studio tier: `gemini-3.5-flash-lite`, with backup models and a circuit breaker. You can switch it in `.env` |
| Embeddings and reranking | Local ONNX models through fastembed: `BAAI/bge-base-en-v1.5` for embeddings and the `ms-marco-MiniLM-L-12-v2` cross-encoder (no API key, runs on CPU) |
| Deployment | Cloud agnostic (Kubernetes plus managed services), Docker Compose locally |
| UI | Streamlit (a separate client of the API), styled like the presentation deck |

## Repository layout

```text
RAG-employees/
├── src/rag/
│   ├── ingestion/     # PDF parsing, metadata, chunking
│   ├── embeddings/    # embedding model client
│   ├── vectorstore/   # Postgres/pgvector access, schema, audit log
│   ├── retrieval/     # hybrid search, reranking, version picking
│   ├── generation/    # LLM client, prompts, answer schemas
│   ├── agent/         # LangGraph graph, nodes, tools, verification, memory
│   ├── api/           # FastAPI app, middleware, schemas
│   ├── evaluation/    # gold set loading, scoring, runner
│   ├── config.py      # settings (env vars and .env)
│   ├── models.py      # domain dataclasses
│   ├── services.py    # wires everything together
│   └── cli.py         # the `rag` command
├── ui/
│   ├── app.py         # Streamlit entry point
│   ├── views/         # chat page, documents page
│   ├── policy_ui/     # API client, view logic, theme
│   └── static/        # background image from the deck
├── data/
│   ├── raw/           # source policy PDFs (not committed)
│   └── eval/          # evaluation questions and expected answers
├── tests/             # unit/ (no services needed) and integration/ (Postgres and the PDFs)
├── docs/
│   ├── architecture.md, decisions.md, evaluation.md
│   └── diagrams/      # Mermaid, draw.io, rendered PNG/SVG
├── Dockerfile         # API image
├── Dockerfile.ui      # UI image
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

## Getting started

You can use it from the browser (the UI), from the command line or through the API.

You'll need Docker with Compose, Python 3.11+ and [uv](https://docs.astral.sh/uv/). The agent also needs a free Gemini API key from [Google AI Studio](https://aistudio.google.com) (`GOOGLE_API_KEY` in `.env`).

```bash
cp .env.example .env
```

```bash
uv venv -p 3.11 .venv && uv pip install -e ".[dev,ui]"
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

Now ask the agent something:

```bash
.venv/bin/rag ask "A customer wants a refund 10 days after purchase, without a receipt but with a bank transaction on their phone. Based on the 2020 policy, what should I do?" --session demo
```

```bash
.venv/bin/rag ask "And what would the current policy say?" --session demo
```

The second one is a follow-up. The agent remembers the situation from the session and answers from the 2024 version. Use `rag chat` for a back-and-forth conversation, and `--json` if you want the full structured response (citations, versions used, verification result).

A few things worth knowing:
- `ingest` is safe to rerun. Files it has already seen are skipped by their SHA-256.
- The first run downloads the local models (about 0.3 GB) into `~/.cache/rag-employees/models`.
- `rag withdraw <version_id>` takes a version out of service (`rag versions --all` shows withdrawn ones too). Add `--purge` to erase it, its passages and its uploaded file for good.
- `search` doesn't use the LLM at all. It shows how a year turns into a policy version (2023 has no edition, so the 2022 version applies) and the ranked evidence with citations.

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

Unit tests don't need anything running. Integration tests need `docker compose up -d db` and the PDFs.

### UI

With the API running (see below), start the chat UI and open <http://localhost:8501>:

```bash
.venv/bin/streamlit run ui/app.py
```

- **Ask the policy:** a chat that greets you, shows each answer with a badge for the policy version it used, the decision in bold, the steps as bullets, and the sources (section, page and the exact quote) in a panel you can open. Unusual outcomes get a banner: not covered, couldn't verify, or "there's no 2023 edition, so I used 2022".
- **When something fails** you get a friendly message instead of a stack trace. If the model is busy or the API can't be reached there's a "Try again" button. If the free daily quota is used up, it tells you the time it resets, in your own time zone.
- **Policy documents:** the indexed versions and when each one was in effect, plus a form to upload a new PDF. Year, version and start date are read from the PDF, and you only fill them in to override. Uploaded the wrong file? "Withdraw" takes a version out of service right away (it asks first), and uploading the same file again brings it back.
- Conversations survive a page reload (the session id is in the URL), and "New conversation" starts over.

**No quota left? Use demo mode.** Start the API with `LLM_PROVIDER=demo` and everything runs without Gemini: real search, real citation checks, real memory, but the "answers" are just the best matching policy sentences. Add `[demo:overloaded]` or `[demo:quota]` to a question to see the error screens.

```bash
LLM_PROVIDER=demo .venv/bin/rag serve --port 8000
```

### API

Run it locally (the OpenAPI docs are at <http://localhost:8000/docs>):

```bash
.venv/bin/rag serve --port 8000
```

Or the whole stack in Docker (database, API and UI). The API image already has the embedding models inside:

```bash
docker compose --profile app up -d --build
```

Then open <http://localhost:8501>.

| Method | Path | What it does |
|---|---|---|
| `POST` | `/v1/chat` | Ask a question. Reuse `session_id` for follow-ups. |
| `GET` | `/v1/sessions/{id}/history` | The conversation of a session |
| `GET` | `/v1/policies` | The indexed policy versions and when each was in effect |
| `POST` | `/v1/documents` | Upload a policy PDF (with an optional `year`, `version_label` or `effective_from`). It's indexed right away |
| `DELETE` | `/v1/documents/{version_id}` | Withdraw a version: the assistant stops answering from it, nothing is erased |
| `GET` | `/health`, `/ready` | Is it up, and is it ready (database reachable, LLM key set) |

```bash
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"session_id": "s-42", "message": "Based on the 2020 policy, can I refund without a receipt after 10 days?"}'
```

The response has the answer in Markdown plus structured fields:
- `status`: answered, not_covered, clarification_needed, out_of_scope, no_matching_version or unverified
- `decision` and `actions`, with citation numbers
- `citations`: document, version, section, pages and the exact quote
- `policy_versions`: which versions were used, and whether the year matched exactly
- `verification`: how the answer was checked

How it behaves in production:
- **Errors** all look the same: `{error, detail, request_id}`. Bad input gets 422, an LLM outage gets 503 with `Retry-After`, and anything unexpected gets 500 without internal details.
- **Request ids:** every response has an `X-Request-ID` (yours, if you send a safe one). The same id is in the logs and the audit record.
- **Audit:** every answer and every failed request goes into the `audit_event` table, with the question, the rewritten question, the status, the verification result, the versions and chunks cited, the model, the prompt version and how long it took.
- **Security:** set `API_KEY` and every `/v1` call needs an `X-API-Key` header. CORS only allows `CORS_ORIGINS`. Uploads have a size limit, get renamed, and are checked to really be PDFs.

## Evaluation

[`data/eval/questions.json`](data/eval/questions.json) has 34 hand-written cases built from the four PDFs. They cover:
- a fact from every year and section
- "current" questions
- a year with no edition (2023 falls back to 2022, and says so)
- a year before the first edition
- comparisons between years
- follow-ups that keep or change the year
- off-topic and not-covered questions
- a prompt-injection attempt

Most cases ask about values that change between years (7, 14, 21 or 30 days, or limits from 50 to 200 euro), so an answer from the wrong version fails.

```bash
.venv/bin/rag eval
```

Reports land in `reports/`. Use `--only follow_up` (a category or a case id) to run just part of the set, and `--min-pass-rate 90` to exit with code 1 if it does worse than that, which makes it usable as a CI gate.

Scoring is done by code, so it's the same every time. Each case checks:
- the outcome (answer, abstain, clarify or no matching version)
- the exact policy versions used
- that every citation comes from an allowed version
- the expected facts (as regexes)
- no forbidden claims
- that the answer passed verification

I only look for the facts in what the agent itself says, not in the sources it quotes. LLM outages get retried, and if they don't clear up they're reported separately instead of counting as wrong answers.

Latest results ([docs/evaluation.md](docs/evaluation.md)): 33 of 34 on the last complete run. In every run the policy version was right, no citation came from the wrong year, and there were no forbidden claims.

## Roadmap

- [x] **Task 1:** Architecture diagrams (production and high-level flow) and design notes
- [x] **Task 2:** Agentic Policy Query API
  - [x] Foundations: settings, logging, Postgres with pgvector, schema
  - [x] PDF ingestion: layout-aware parsing, version metadata, chunks that follow the sections, local embeddings
  - [x] Retrieval: version picking in code, hybrid search (meaning plus keywords), reranking
  - [x] Agent tools and the LangGraph graph (evidence grading, structured answers, citation checks)
  - [x] Session memory (LangGraph's Postgres checkpointer, per `session_id`)
  - [x] FastAPI endpoints, audit log, Docker image
  - [x] Evaluation (34 gold cases, `rag eval`) and the test suite
- [x] **Task 3:** Chat UI with error and retry states, plus the document upload page
- [ ] Show the agent's steps live while it works ("finding the 2020 version", "searching", "checking sources"), through a streaming endpoint
- [ ] Session memory hardening: a cleanup job that deletes sessions older than N days (GDPR), summarising conversations longer than the 20-turn window, and tying sessions to the signed-in user

## Assumptions

See [docs/architecture.md § Assumptions](docs/architecture.md#6-assumptions-please-confirm-or-correct). The main ones: the four PDFs are yearly editions of one policy, and "the 2020 policy" means the version that was in effect during 2020.
