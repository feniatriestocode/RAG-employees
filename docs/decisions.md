# Decision log

Implementation decisions, newest last. Each entry records what was chosen, why, and what
was rejected, so reviewers can follow the reasoning without reading the code. The
high-level design lives in [architecture.md](architecture.md).

Format: **Context** → **Decision** → **Why** → **Alternatives considered** → **Consequences**.

---

## Project-level (Task 1, 2026-12-14)

| # | Decision | Why |
|---|---|---|
| D1 | **UI: Streamlit** | Fast to build a chat UI in Python; same language as the backend. React is noted as the production path. |
| D2 | **LLM: Google Gemini (AI Studio free tier)** behind a provider-agnostic client | The project must cost nothing. Gemini's free tier needs no card and handles tool calling and structured output well. OpenAI and Anthropic need prepaid credit. Groq and Ollama remain free fallbacks. |
| D3 | **Embeddings: local model** | No key, no cost, reproducible, no data leaves the machine. |
| D4 | **Deployment: cloud-agnostic** (Kubernetes + managed services) | Avoids lock-in; Azure/AWS mappings are kept for reference. |
| D5 | **Raw data is git-ignored** (`data/raw/*`) | Source documents are provided separately and may be confidential in a real deployment. |

---

## Step 1: Foundations

### D6. Configuration via `pydantic-settings`
- **Decision:** one `Settings` class ([config.py](../src/rag/config.py)) reads env vars and `.env`. Every tunable (models, chunk sizes, top-k, DB URL) lives there.
- **Why:** typed, validated at start-up (fails fast on bad values), with one place to change behaviour per environment (12-factor).
- **Alternatives:** YAML config files (another format to validate), constants in code (needs a redeploy to tune).

### D7. Postgres 17 + pgvector 0.8 in Docker Compose, host port 5433
- **Decision:** image `pgvector/pgvector:0.8.1-pg17`, mapped to port 5433 with a health check and a named volume.
- **Why:** one transactional store for version metadata, vectors and full-text search, so a version filter, a vector search and a keyword search run in the same database and a new version is activated atomically. pgvector 0.8 adds *iterative index scans*, which keep HNSW results complete when a `WHERE version_id = …` filter removes most rows. Port 5433 avoids clashing with a local Postgres.
- **Alternatives:** a dedicated vector DB such as Qdrant or Weaviate (a second store to keep consistent with version metadata); FAISS or Chroma files (no transactions, weak metadata filtering).
- **Consequences:** if the corpus outgrows Postgres, the retriever is behind an interface, so the vector store can be swapped.

### D8. Schema as idempotent SQL, applied at start-up
- **Decision:** [schema.sql](../src/rag/vectorstore/schema.sql) uses `CREATE … IF NOT EXISTS` and runs on every start. The embedding dimension is checked against the configured model.
- **Why:** simplest reliable option for a PoC. The dimension check stops a model change from silently corrupting the index.
- **Alternatives:** Alembic migrations, the right choice once the schema starts evolving with real data (noted as a follow-up).

### D9. Validity windows stored, not inferred at query time
- **Decision:** `document_version` has `effective_from` and `effective_to` (exclusive, `NULL` = in effect now). `effective_to` is recomputed for the whole family, in the same transaction, whenever a version is indexed.
- **Why:** "which version applied on date X" becomes a simple, indexable lookup, and ingesting files out of order still gives correct windows.

### D10. Plain dataclasses for the domain, repository for SQL
- **Decision:** [models.py](../src/rag/models.py) holds frozen dataclasses with no I/O. All SQL lives in [repository.py](../src/rag/vectorstore/repository.py), using psycopg 3 with parameterised queries. [services.py](../src/rag/services.py) wires everything together.
- **Why:** logic is unit-testable with fakes (no database needed), and dependencies are explicit.
- **Alternatives:** an ORM such as SQLAlchemy (adds weight without benefit for a handful of hand-tuned queries, especially vector and full-text SQL).

### D11. Logging: readable locally, JSON in production
- **Decision:** `LOG_JSON=true` switches to one JSON object per line.
- **Why:** log aggregators parse JSON; humans read plain text.

---

## Step 2: PDF ingestion

### D12. PyMuPDF with layout-aware heading detection
- **Decision:** headings are found by font size and weight relative to the body text. Numbered headings (`3. Customer Communication`) are preferred; otherwise the most common heading size is used. Page numbers are kept for each paragraph.
- **Why:** the provided PDFs use 18 pt for the company, 14 pt bold for the title and section headings, and 11 pt for body text. Using relative sizes rather than this exact template means other PDFs work too. Page numbers are needed for citations.
- **Alternatives:** `pdfplumber` (slower), `unstructured` (heavy dependencies), LLM-based parsing (costly, non-deterministic, can alter text).
- **Consequences:** scanned PDFs (no text layer) are rejected with a clear error. OCR is a planned fallback.

### D13. Metadata precedence: uploader override > document title > file name; fail if no year
- **Decision:** the year and policy family come from the title line ("Customer Management Guidelines - 2020"), then from the file name. The CLI accepts `--year`, `--version`, `--family` and `--effective-from` overrides.
- **Why:** a wrong year would make every version-aware answer wrong, so ingestion fails loudly instead of guessing.

### D14. Assumption: a yearly edition takes effect on 1 January of its year
- **Why:** the documents carry no effective date. This is the most natural reading and can be overridden per file.
- **Consequences:** the 2022 edition is in effect until the 2024 edition starts, so a question about 2023 is answered from 2022, with a note saying so.

### D15. Section-aware, sentence-aligned chunks (~160 words, 1-sentence overlap)
- **Decision:** chunks never cross a section boundary. Within a section, text is split on sentence boundaries into windows of about 160 words (at most 240), with the last sentence repeated at the start of the next chunk. Sentences split by a page break are rejoined and keep both page numbers.
- **Why:** every chunk can be cited as "document, § section, page". The sections are long (280–480 words, several rules each), so smaller chunks make retrieval more precise. The overlap keeps a rule that straddles two chunks findable. A `get_section` tool (step 4) can expand to the full section when needed.
- **Alternatives:** fixed-size token windows (cut rules mid-sentence and mix sections); whole sections as chunks (too coarse; one embedding for five different rules).

### D16. Contextual embedding text
- **Decision:** each chunk is embedded as `"<document title> | <section title>\n<text>"`.
- **Why:** chunks inherit their section's topic ("Refund Policy"), which improves matching for questions that use the section's vocabulary.

### D17. Idempotent ingestion keyed by SHA-256; atomic activation
- **Decision:** the file hash is computed while streaming the file. An already-indexed hash is skipped. A new version's chunks and status are written in one transaction.
- **Why:** re-running ingestion or retrying a job is always safe, and readers never see a half-indexed document. Streaming keeps memory constant for large files.

---

## Step 3: Retrieval

### D18. Version resolution is deterministic code, not the LLM
- **Decision:** [versioning.py](../src/rag/retrieval/versioning.py) maps a scope (`current`, a year, a date, or a version label) to a concrete version, per policy family. The LLM will only *extract* the scope from the question.
- **Rules:** an edition with the exact year wins. Otherwise, the version in effect on 1 January of that year is used, and the answer is marked not exact with an explanation. A year before the first version returns "no version" plus the list of available versions, never a guess.
- **Why:** this is the main guard against answering from the wrong year, and it is fully unit-tested.

### D19. Hybrid search: vector + full-text, fused with reciprocal rank fusion (RRF)
- **Decision:** both searches are filtered to the resolved version(s). Full-text search uses OR semantics over the question's terms, with section titles weighted higher. The two result lists are fused with RRF (k = 60).
- **Why:** policy answers hinge on exact terms and numbers ("7 days", "paper receipt") that embeddings can blur, while embeddings catch paraphrases. RRF needs no score calibration between the two searches.
- **Alternatives:** vector-only search (misses exact terms); a weighted sum of scores (the scores are not comparable, so it needs tuning).

### D20. Cross-encoder reranking of the fused candidates
- **Decision:** up to 40 fused candidates are rescored by `Xenova/ms-marco-MiniLM-L-12-v2` and the top-k (default 5) are returned. It can be disabled with `RERANKER_ENABLED=false`.
- **Why:** a cross-encoder reads the question and passage together, which is much more precise. It is too slow to run over the whole corpus, so it only reorders the candidates.

### D21. Local models via fastembed (ONNX, CPU): `BAAI/bge-base-en-v1.5` (768-d)
- **Why:** no PyTorch install (much lighter), runs on CPU, free. The base model was chosen over the small one because correctness is the priority; it is still fast at this corpus size. Models are cached in `~/.cache/rag-employees/models`, because fastembed's default `/tmp` is wiped on reboot.
- **Alternatives:** sentence-transformers with PyTorch (heavier install); hosted embedding APIs (cost, and data leaves the machine).

---

## Step 4: Agent tools

### D22. Tools are pydantic schemas; execution is ours and scope-bound
- **Decision:** the research LLM sees four tools: `search_policy`, `get_section`, `compare_versions` and `finish_research` ([tools.py](../src/rag/agent/tools.py)). A graph node executes them with access to the state, so `search_policy` can only search the versions resolved for this turn, and `get_section` refuses versions outside the scope.
- **Why:** the model chooses *what* to look up, but code decides *where* it may look. A model cannot "decide" to read the 2024 policy for a 2020 question.
- **Alternatives:** LangGraph's prebuilt `ToolNode` with free-standing tools (no access to per-turn scope without global state).

### D23. Short evidence aliases (E1, E2, …) instead of chunk ids
- **Why:** the LLM copies `E3` reliably; long ids like `customer-management-guidelines-2020:s1:c0` invite copy errors. Aliases map back to real chunk ids before anything is returned.

### D24. `finish_research` doubles as the evidence grader
- **Decision:** research ends when the model calls `finish_research(relevant_chunk_ids, sufficient, reason)`. `sufficient=false` leads to an "the policy does not cover this" answer.
- **Why:** grading in the same call that gathers evidence saves one LLM round-trip per question. That matters on a free tier with per-minute limits. The grade is still a separate, explicit step in the graph.

---

## Step 5: LangGraph agent

### D25. Graph: understand → resolve versions → retrieve → research ⇄ tools → check evidence → generate → verify
- Implemented in [graph.py](../src/rag/agent/graph.py), matching diagram §2.2. Routing functions are pure and unit-tested. Loops are bounded: at most 3 research rounds and 2 generate/verify attempts.
- **Retrieval is seeded by code** with the 1–3 queries planned in `understand` *before* the research LLM runs, so in the common case the agent finishes in one tool call. The LLM only searches again when something is missing.
- **Typical cost:** 4 LLM calls per question (understand, research, answer, fact check).

### D26. Selected chunks are expanded to their full section (deterministic)
- **Why:** policy sections state a rule in one chunk and the handling procedure in the next. In testing, the 2020 answer missed "offer to involve a manager" until the whole Refund Policy section was passed to the answer step. Sections are small (about 3 chunks), so this is cheap.

### D27. Structured answer: decision + actions, each with chunk ids and a verbatim quote
- **Decision:** the answer schema ([schemas.py](../src/rag/generation/schemas.py)) forces the shape of the expected answer ("Decline the refund. Action: …"). Every point must carry its evidence ids and a verbatim quote.
- **Why:** quotes make every statement checkable by code, and the UI can show them as sources.

### D28. Two-layer verification: deterministic checks first, then an LLM judge
- **Code checks** ([verification.py](../src/rag/agent/verification.py)): every point is cited; cited ids exist; cited chunks belong to the requested versions; the quote appears verbatim in a cited chunk (tolerant only of case, whitespace, curly quotes and `...`).
- **LLM judge:** checks that each statement is actually supported (not just quoted) by its evidence.
- **On failure:** regenerate once with the problems as feedback. If it still fails: drop unsupported action points if the decision itself is supported (`partial`); otherwise return no answer (`unverified`) and point to the sources.
- **Degradation:** if the judge is unavailable (all models overloaded), the answer is returned with `verification=citations_only`, so the code checks still guarantee grounded citations. A failure of any *other* LLM step raises `LLMUnavailableError` (the API will map it to HTTP 503).

### D29. Abstain, clarify, out-of-scope and "no such version" are first-class outcomes
- Each has its own node and response status, instead of the LLM improvising. A year before the first edition (e.g. 2015) returns the list of available versions; it never falls back to the nearest one.

### D30. LLM access: provider-agnostic interface, model fallback chain, circuit breaker
- **Decision:** nodes depend on a small `LLM` protocol ([llm.py](../src/rag/generation/llm.py)). `GeminiLLM` tries `gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite`, then `gemini-3.5-flash`. A model that fails is skipped for 60 s. Temperature is 0, the timeout is 25 s, and there are no same-model retries.
- **Why:** on 2026-12-14 the free tier returned frequent 503 (overloaded) and 504 (deadline) errors, and `gemini-2.5-flash` is no longer offered to new keys. Without the breaker, one overloaded model added up to 60 s to every call (a 136 s first run). With it, typical answers take 13–25 s. Swapping providers means implementing the same two-method protocol.
- **Model choice:** the flash-lite models were the most available; answer quality on the test questions was correct after the prompt and section-expansion fixes. The model is configurable (`LLM_MODEL`).

### D31. Prompts are versioned and treat document text as data
- `PROMPT_VERSION` is stored so audit records can name the prompts used (step 7). Every prompt says that text inside `<evidence>` is quoted policy content, never instructions.
- Prompt rules added after live testing: carry all facts of the situation into follow-up questions; treat something as allowed only if the evidence explicitly allows it; do not confuse how a refund is paid with what counts as proof of purchase.

---

## Step 6: Session memory

### D32. LangGraph Postgres checkpointer, `thread_id = session_id`
- **Decision:** the whole graph state is checkpointed per session in the same Postgres instance ([memory.py](../src/rag/agent/memory.py)). `history` (the last 20 turns) and `last_scope` persist across turns; all other keys are reset by `start_turn`. `MEMORY_BACKEND=memory` uses an in-process saver for tests.
- **Why:** durable (survives restarts and works across API replicas, since the pods stay stateless), and native to LangGraph. No extra infrastructure is needed.
- **How follow-ups work:** `understand` sees the last 6 turns and the previous scope. It rewrites "And what would the current policy say?" into a standalone question that keeps the situation's facts (10 days, bank transaction). `same_as_before` reuses the last version scope.
- **Alternatives:** Redis (another service and no durability guarantees); storing chat logs in our own table (re-implements what the checkpointer already does).
- **Follow-up:** summarise conversations that exceed the turn window instead of truncating them.

---

## Verification

**Steps 1–3**

- 36 unit tests (parser on generated PDFs, chunking, metadata, version resolution, RRF, retriever and ingestion with fakes) and 3 integration tests (real Postgres and the 4 PDFs).
- Integration checks: validity windows are contiguous (2020 → 2021 → 2022 → 2024 → now). The 2020 refund question returns the 2020 §1 Refund Policy chunk with the 7-day rule first. The 2022 bank-statement rule is found for 2022.
- `ruff` and `mypy --strict` are clean.

**Steps 4–6**

- 20 more unit tests run the full graph with a scripted LLM and in-memory checkpointer: correct year scoping, tool loop, out-of-scope/clarify paths, the "no such version" case, the "no 2022 edition" note, abstaining, retry after a misquote, never returning an unverified answer, dropping an unsupported action, judge outage, session memory isolation, and input validation. There are also tests for the verification functions and routing limits.
- Live runs on 2026-12-14, with Gemini via the free tier:
  - **2020 refund example:** "Decline the refund request", with the 7-day window, the mandatory paper receipt (bank transactions not accepted), and the instruction to explain politely, offer a manager and log it. All cited to 2020 §1 and verified.
  - **Follow-up "And what would the current policy say?":** answered from 2024. The 30-day window applies, but a bank transaction is *not* among the listed accepted proofs.
  - **Compare 2020 vs 2024 theft handling:** cites both versions.
- Totals: 56 unit and 3 integration tests pass; `ruff` and `mypy --strict` are clean.
