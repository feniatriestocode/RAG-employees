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

## Verification of steps 1–3

- 36 unit tests (parser on generated PDFs, chunking, metadata, version resolution, RRF, retriever and ingestion with fakes) and 3 integration tests (real Postgres and the 4 PDFs).
- Integration checks: validity windows are contiguous (2020 → 2021 → 2022 → 2024 → now). The 2020 refund question returns the 2020 §1 Refund Policy chunk with the 7-day rule first. The 2022 bank-statement rule is found for 2022.
- `ruff` and `mypy --strict` are clean.
