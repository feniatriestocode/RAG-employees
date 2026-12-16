# Decision log

These are the choices I made while building this, newest at the bottom. For each one
there's what I picked, why, and what I passed on. The idea is that you can follow the
reasoning without digging through the code. The big-picture design is in
[architecture.md](architecture.md).

Each entry roughly follows: **Context** → **Decision** → **Why** → **Alternatives** → **Consequences**.

---

## Project level (Task 1, 2026-12-14)

| # | Decision | Why |
|---|---|---|
| D1 | **UI: Streamlit** | It's quick to build a chat UI with it, and it's Python like the backend. For a real product I'd go with React. |
| D2 | **LLM: Google Gemini (AI Studio free tier)** behind a client that doesn't care about the provider | This had to cost nothing. Gemini's free tier doesn't ask for a card, and it's good at tool calling and structured output. OpenAI and Anthropic need prepaid credit. Groq and Ollama are free backups if I ever need them. |
| D3 | **Embeddings: a local model** | No key, no bill, the same results every time, and the documents never leave the machine. |
| D4 | **Deployment: cloud agnostic** (Kubernetes plus managed services) | No lock-in. I still note how it maps to Azure and AWS. |
| D5 | **Raw data is git-ignored** (`data/raw/*`) | The source documents come separately, and in a real company they'd probably be confidential. |

---

## Step 1: Foundations

### D6. Settings with `pydantic-settings`
- **Decision:** one `Settings` class ([config.py](../src/rag/config.py)) reads environment variables and `.env`. Everything you might want to tweak (models, chunk sizes, top-k, the database URL) lives there.
- **Why:** it's typed and checked at start-up, so a bad value stops the app straight away instead of halfway through a question. And there's exactly one place to change things per environment (the 12-factor way).
- **Alternatives:** YAML files (one more format to validate), or constants in the code (you'd need a redeploy just to tune something).

### D7. Postgres 17 with pgvector 0.8 in Docker Compose, on port 5433
- **Decision:** image `pgvector/pgvector:0.8.1-pg17`, mapped to port 5433, with a health check and a named volume.
- **Why:** one database holds the version info, the vectors and the full-text index. So filtering by version, searching by meaning and searching by keywords all happen in the same place, and a new version goes live in one transaction. pgvector 0.8 also brings *iterative index scans*, which keep the HNSW results complete even when a `WHERE version_id = …` filter throws away most rows. Port 5433 just avoids clashing with a Postgres you might already have running.
- **Alternatives:** a separate vector database like Qdrant or Weaviate (a second store to keep in sync with the version info), or FAISS or Chroma files (no transactions, and weak filtering).
- **Consequences:** if the documents ever outgrow Postgres, the retriever sits behind an interface, so I can swap the vector store.

### D8. The schema is plain SQL that's safe to rerun, applied at start-up
- **Decision:** [schema.sql](../src/rag/vectorstore/schema.sql) uses `CREATE … IF NOT EXISTS` and runs on every start. It also checks that the embedding size matches the configured model.
- **Why:** it's the simplest thing that works reliably for a PoC. The size check stops a model change from quietly breaking the index.
- **Alternatives:** Alembic migrations. That's the right move once the schema starts changing with real data, and it's on the follow-up list.

### D9. I store when each version was in effect, instead of working it out at query time
- **Decision:** `document_version` has `effective_from` and `effective_to` (`effective_to` is exclusive, and `NULL` means it's still in effect). Whenever a version is indexed, `effective_to` is recalculated for the whole policy family in the same transaction.
- **Why:** "which version applied on date X?" becomes a simple lookup with an index behind it. And it still comes out right if files are ingested in a random order.

### D10. Plain dataclasses for the data, one repository for all the SQL
- **Decision:** [models.py](../src/rag/models.py) has frozen dataclasses that don't touch the database. All the SQL lives in [repository.py](../src/rag/vectorstore/repository.py), using psycopg 3 with parameterised queries. [services.py](../src/rag/services.py) wires it all together.
- **Why:** the logic can be unit-tested with fakes, without a database, and it's always clear what depends on what.
- **Alternatives:** an ORM like SQLAlchemy. It adds weight without much benefit for a handful of hand-tuned queries, especially the vector and full-text ones.

### D11. Logs you can read locally, JSON in production
- **Decision:** `LOG_JSON=true` switches to one JSON object per line.
- **Why:** log tools like JSON, people like plain text.

---

## Step 2: PDF ingestion

### D12. PyMuPDF, finding headings from the layout
- **Decision:** I spot headings by their font size and weight compared with the body text. Numbered headings (`3. Customer Communication`) win. If there aren't any, I use the most common heading size. Every paragraph keeps its page number.
- **Why:** the PDFs use 18 pt for the company name, 14 pt bold for the title and the section headings, and 11 pt for the body. Going by relative sizes instead of this exact template means other PDFs work too. And I need page numbers for the citations.
- **Alternatives:** `pdfplumber` (slower), `unstructured` (lots of heavy dependencies), or having an LLM parse the PDF (costs money, isn't repeatable, and can change the text).
- **Consequences:** scanned PDFs with no text layer get rejected with a clear error. OCR is a planned fallback.

### D13. Where the year comes from: the uploader first, then the title, then the file name, and no year means no ingest
- **Decision:** the year and the policy family come from the title line ("Customer Management Guidelines - 2020"), or failing that from the file name. The CLI also takes `--year`, `--version`, `--family` and `--effective-from` to override them.
- **Why:** a wrong year would make every version-aware answer wrong. So if I can't tell, ingestion fails loudly rather than guessing.

### D14. Assumption: each yearly edition starts on 1 January of its year
- **Why:** the documents don't say when they take effect. This is the most natural reading, and you can override it per file.
- **Consequences:** the 2022 edition stays in effect until the 2024 one starts. So a question about 2023 is answered from 2022, with a note that says so.

### D15. Chunks follow sections and sentences (about 160 words, with a one-sentence overlap)
- **Decision:** a chunk never crosses into another section. Inside a section, the text is split at sentence boundaries into pieces of about 160 words (240 at most), and the last sentence of each piece is repeated at the start of the next. Sentences broken by a page break are stitched back together and keep both page numbers.
- **Why:** every chunk can be cited as "document, § section, page". The sections are long (280 to 480 words, with several rules each), so smaller chunks make search more precise. The overlap means a rule that sits across two chunks can still be found. And if more context is needed, the `get_section` tool (step 4) pulls in the whole section.
- **Alternatives:** fixed-size token windows (they cut rules mid-sentence and mix sections together), or one chunk per section (too coarse, since one embedding would have to cover five different rules).

### D16. Embedding text with its context
- **Decision:** each chunk is embedded as `"<document title> | <section title>\n<text>"`.
- **Why:** the chunk picks up its section's topic ("Refund Policy"), which helps it match questions that use that section's words.

### D17. Ingestion keyed by SHA-256, so it's safe to rerun, and new versions go live in one go
- **Decision:** the file's hash is worked out while streaming it. If that hash is already indexed, I skip it. A new version's chunks and status are written in a single transaction.
- **Why:** rerunning ingestion or retrying a job never breaks anything, and nobody ever sees a half-indexed document. Streaming keeps memory flat even for big files.

---

## Step 3: Retrieval

### D18. Code picks the policy version, not the LLM
- **Decision:** [versioning.py](../src/rag/retrieval/versioning.py) turns a scope (`current`, a year, a date or a version label) into an actual version, per policy family. The LLM only *pulls the scope out* of the question.
- **Rules:** if there's an edition for that exact year, it wins. If not, I use the version that was in effect on 1 January of that year, mark the answer as not exact and explain why. A year before the first version gives "no version" plus the list of versions I do have. It never guesses.
- **Why:** this is my main protection against answering from the wrong year, and it's fully covered by unit tests.

### D19. Hybrid search: meaning plus keywords, combined with reciprocal rank fusion (RRF)
- **Decision:** both searches only look inside the chosen version(s). The keyword search matches any of the question's words (OR), and section titles count for more. The two result lists are merged with RRF (k = 60).
- **Why:** policy answers often hang on exact words and numbers ("7 days", "paper receipt"), and embeddings can blur those. Embeddings, on the other hand, catch it when the question uses different words than the document. RRF doesn't need the two searches' scores to be on the same scale.
- **Alternatives:** vector search alone (misses exact terms), or adding up weighted scores (the scores aren't comparable, so it needs tuning).

### D20. A cross-encoder reranks the merged results
- **Decision:** up to 40 merged candidates get rescored by `Xenova/ms-marco-MiniLM-L-12-v2`, and I keep the top-k (5 by default). You can turn it off with `RERANKER_ENABLED=false`.
- **Why:** a cross-encoder reads the question and the passage together, so it's much more precise. It's too slow to run over everything, so it only reorders the shortlist.

### D21. Local models through fastembed (ONNX, CPU): `BAAI/bge-base-en-v1.5` (768 dimensions)
- **Why:** no PyTorch to install (much lighter), it runs on a normal CPU, and it's free. I picked the base model over the small one because getting things right matters most here, and it's still fast with this many documents. Models are cached in `~/.cache/rag-employees/models`, because fastembed's default, `/tmp`, gets wiped on reboot.
- **Alternatives:** sentence-transformers with PyTorch (a heavier install), or hosted embedding APIs (they cost money, and the data leaves the machine).

---

## Step 4: Agent tools

### D22. Tools are pydantic schemas, and I run them, inside the allowed scope
- **Decision:** the research LLM gets four tools: `search_policy`, `get_section`, `compare_versions` and `finish_research` ([tools.py](../src/rag/agent/tools.py)). A graph node runs them and can see the state. That's how `search_policy` only searches the versions picked for this question, and how `get_section` says no to versions outside that scope.
- **Why:** the model decides *what* to look up, but the code decides *where* it's allowed to look. The model can't just "decide" to read the 2024 policy for a 2020 question.
- **Alternatives:** LangGraph's ready-made `ToolNode` with standalone tools. Those can't see the per-question scope unless I use global state.

### D23. Short evidence names (E1, E2, …) instead of chunk ids
- **Why:** the LLM copies `E3` without mistakes, while long ids like `customer-management-guidelines-2020:s1:c0` invite typos. The short names are swapped back to the real chunk ids before anything goes out.

### D24. `finish_research` also grades the evidence
- **Decision:** research ends when the model calls `finish_research(relevant_chunk_ids, sufficient, reason)`. If `sufficient=false`, the answer becomes "the policy doesn't cover this".
- **Why:** grading in the same call that collects the evidence saves one LLM round trip per question, which matters on a free tier with per-minute limits. The grade is still its own clear step in the graph.

---

## Step 5: LangGraph agent

### D25. The graph: understand → resolve versions → retrieve → research ⇄ tools → check evidence → generate → verify
- It's in [graph.py](../src/rag/agent/graph.py) and matches diagram §2.2. The routing functions are pure and unit-tested. The loops have limits: at most 3 research rounds and 2 tries at writing and checking an answer.
- **Code kicks off the search** with the 1 to 3 queries that `understand` came up with, *before* the research LLM even runs. So usually the agent is done after one tool call, and the LLM only searches again if something's missing.
- **Typical cost:** 4 LLM calls per question (understand, research, answer, fact check).

### D26. Picked chunks get expanded to their whole section (done by code)
- **Why:** sections often state a rule in one chunk and how to handle it in the next. In testing, the 2020 answer kept missing "offer to involve a manager" until I passed the whole Refund Policy section to the answer step. Sections are small (about 3 chunks), so this is cheap.

### D27. A structured answer: a decision plus actions, each with chunk ids and a word-for-word quote
- **Decision:** the answer schema ([schemas.py](../src/rag/generation/schemas.py)) forces the answer into the expected shape ("Decline the refund. Action: …"). Every point has to carry its evidence ids and an exact quote.
- **Why:** the quotes mean code can check every statement, and the UI can show them as sources.

### D28. Two layers of checking: code first, then an LLM judge
- **Code checks** ([verification.py](../src/rag/agent/verification.py)): every point has a citation, the cited ids exist, the cited chunks belong to the requested versions, and the quote appears word for word in a cited chunk. The only things it forgives are case, spacing, curly quotes and `...`.
- **LLM judge:** checks that each statement is actually backed by its evidence, not just quoted.
- **When a check fails:** I write the answer again once, with the problems as feedback. If it still fails, there are two options. If the decision itself holds up, I drop the action points that don't (`partial`). If it doesn't, I return no answer at all (`unverified`) and point to the sources.
- **When things are down:** if the judge isn't available (all models overloaded), the answer goes out marked `verification=citations_only`. The code checks still guarantee the citations are real. If any *other* LLM step fails, I raise `LLMUnavailableError`, which the API turns into HTTP 503.

### D29. "Can't answer", "please clarify", "off topic" and "no such version" are proper outcomes
- Each one has its own node and its own response status, so the LLM doesn't have to improvise. A year before the first edition (say 2015) gets the list of versions I have. It never falls back to the closest one.

### D30. Talking to the LLM: a provider-neutral interface, a list of backup models, and a circuit breaker
- **Decision:** the nodes only know a small `LLM` protocol ([llm.py](../src/rag/generation/llm.py)). `GeminiLLM` tries `gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite`, then `gemini-3.5-flash`. A model that fails gets skipped for 60 seconds. Temperature is 0, the timeout is 25 seconds, and I don't retry the same model.
- **Why:** on 2026-12-14 the free tier kept returning 503 (overloaded) and 504 (timeout) errors, and `gemini-2.5-flash` isn't offered to new keys anymore. Without the breaker, one overloaded model added up to 60 seconds to every call (the first run took 136 seconds). With it, answers usually take 13 to 25 seconds. Switching provider just means implementing the same two-method protocol.
- **Model choice:** the flash-lite models were the most available, and after the prompt and section fixes the answers on my test questions were right. You can change the model with `LLM_MODEL`.

### D31. Prompts have a version, and document text is treated as data
- `PROMPT_VERSION` is saved so audit records can say which prompts were used (step 7). Every prompt says that whatever is inside `<evidence>` is quoted policy text, never instructions.
- Rules I added after live testing: follow-up questions carry over every fact of the situation, something only counts as allowed if the evidence says so, and how a refund is paid out is a different thing from what counts as proof of purchase.

---

## Step 6: Session memory

### D32. LangGraph's Postgres checkpointer, with `thread_id = session_id`
- **Decision:** the whole graph state is saved per session in the same Postgres ([memory.py](../src/rag/agent/memory.py)). `history` (the last 20 question and answer pairs) and `last_scope` carry over between questions, and `start_turn` resets everything else. `MEMORY_BACKEND=memory` keeps it in RAM for tests.
- **Why:** it survives restarts and works with several copies of the API (the pods stay stateless), and it's built into LangGraph. No extra infrastructure.
- **How follow-ups work:** `understand` sees the last 6 exchanges and the previous scope. It turns "And what would the current policy say?" into a full question that keeps the details (10 days, bank transaction). `same_as_before` reuses the last version scope.
- **Alternatives:** Redis (one more service, and no durability guarantees), or my own chat table (that would just rebuild what the checkpointer already does).
- **Follow-up:** summarise long conversations instead of just cutting off the oldest turns.

---

## Step 7: REST API

### D33. FastAPI with an app factory and injected services
- **Decision:** `create_app(services)` in [app.py](../src/rag/api/app.py). In production the app builds its services at start-up and loads the models right then, so the first request isn't slow. Tests pass in fakes plus the real agent graph with a scripted LLM.
- **Why:** FastAPI gives me request validation and OpenAPI docs from the same pydantic models the agent already returns. So the API contract can't drift away from the code.
- **Sync endpoints:** the agent, the database driver and the models are all synchronous. FastAPI runs sync endpoints in a thread pool, so one slow LLM call doesn't hold up other requests. Going async would only pay off with an async LLM client and database driver.

### D34. Audit log: a table I only ever add to, written for every outcome
- **Decision:** `audit_event` ([audit.py](../src/rag/vectorstore/audit.py)) records the question, its rewritten standalone version, the status, the verification result and its issues, the versions and chunk ids cited, the model, the prompt version, how long it took and the request id. Failed requests get recorded too, with the error.
- **Why:** auditability is part of the brief. With the chunk ids and the prompt version you can trace any answer back to the exact passages and prompts behind it. If writing the audit record fails, I log it, but the user still gets their answer.
- **Production:** send the same rows to a SIEM or to object storage with retention rules. Questions can contain personal data, so access has to be restricted.

### D35. One error format and clear status codes
- 422 for bad input (pydantic validation and the agent's own checks), 503 plus `Retry-After` when no LLM is available, 401 for a wrong API key, 413 for an upload that's too big, and 500 for anything else, without internal details. Every error body includes the `request_id`.
- The catch-all handler lives in the request-id middleware, so even unexpected errors come with the id you'll find in the logs.

### D36. Request ids
- If the caller sends an `X-Request-ID`, I only keep it if it's short and safe (letters, digits and `._-`), so nobody can sneak extra lines into the logs. Otherwise I make a new one.

### D37. A simple, optional API key
- `API_KEY` protects `/v1` and is compared in constant time. The health checks stay open. In production this gets replaced by SSO at the gateway (see the architecture), which is why auth is kept to one dependency that's easy to swap.

### D38. Uploads are indexed right away in the PoC
- The 4-page PDFs index in about a second, so `POST /v1/documents` indexes on the spot and returns the version id. Duplicates (same SHA-256) return 200 and aren't stored twice.
- **Production:** the same `IngestionService` runs in a worker fed by a queue (see the architecture diagram), and the endpoint returns 202 with a job id.

### D39. A container image with the models built in, running as a normal user
- The [Dockerfile](../Dockerfile) installs the package in a build stage and downloads the embedding and reranker models while building. So containers start without downloading anything and only need internet for the LLM. It runs as an unprivileged user and has a health check. The `api` compose service sits behind a profile, so the CLI workflow only needs the database.

---

## Step 8: Evaluation

### D40. A hand-written test set that covers every way the agent can go wrong
- **Decision:** 34 cases in [questions.json](../data/eval/questions.json), written after reading all 4 PDFs end to end. They cover facts from every year and section, "current" questions, a year with no edition (2023 goes to 2022, flagged as not exact), a year before the first edition, comparisons between years, follow-ups that change or keep the year, off-topic and not-covered questions, a prompt-injection attempt, and the brief's own example.
- **Why:** the biggest risk here is a *confident answer from the wrong year*. Most cases ask about a value that changes between years (7, 14, 21 or 30 days, or the 100, 150, 200 and 50 euro limits), so an answer from the wrong version fails.
- **Alternatives:** questions generated by an LLM (faster, but they tend to copy the document's wording and miss the version traps), or RAGAS-style metrics graded by an LLM (useful later, but they're not repeatable and they eat free-tier quota).

### D41. Scoring is done by code, and facts have to be stated, not just quoted
- **Checks per case:** the outcome (answered, not covered, off topic or no matching version), the exact set of policy versions used (and whether it had to be an exact match), every citation coming from an allowed version, the expected facts (as regexes), no forbidden claims, and the answer passing verification.
- I only look for facts in the decision and action points, not in the quoted sources. So the agent gets no credit for a fact it only quotes.
- **Why:** it's repeatable and free, and it can run as a CI gate (`rag eval --min-pass-rate 90`).
- **Limit:** regexes can't judge how well something is phrased, and they can be too literal. Several early failures were actually correct answers worded differently ("notify the security team", "follow up", "verify the customer's satisfaction", "do not check the ID"). That's why a person reads every failure before anything gets changed. An LLM judge could back up the patterns later.

### D42. LLM outages are counted separately from wrong answers
- If a case still fails after 2 retries because every model is overloaded or out of quota, it counts as an error, not a wrong answer, and the report shows it. A short pause between cases keeps the run under the free tier's per-minute limits.

### D43. What the evaluation found, and what I fixed
The first run passed 32 of 34, and I dug into both failures.
- **Theft protocol, 2024 (my grading was too strict):** the answer said "notify the security team" for the *Alert* step. The pattern now accepts both, because the agent was right.
- **The 2023 question came back "unverified" (a real bug I could reproduce):**
  1. The answer step added a point saying "there is no 2023 edition" and "quoted" the system's version note, which isn't policy text. So the quote check rejected it, twice. The prompt now says the version note gets added automatically.
  2. As a safety net, on the last try any *action* point that fails a check is dropped, and what's left is checked again, fact checker included (status `partial`). The decision itself is never dropped. If it fails, there's no answer.
  3. The fact checker rejected "21 days" because it didn't know 2023 maps to the 2022 version. Now it's told which versions apply.
  4. The version ids shown in the answer prompt got cited as if they were evidence ids, which cost an extra try. Now only the research step sees ids, because its tools need them.
- **Second run (32 of 34):** "follow up" versus "follow-up" was another grading pattern that was too strict. The brief's own example once left out the dispute step (offer a manager, log it), even though earlier runs had it. The answer prompt now asks for the dispute steps whenever the customer insists or the decision is a refusal.
- **Third run (32 of 34):** two cases that had passed before (comparing 2020 with 2024, and a 2022 question with two time limits) came back "unverified". I couldn't reproduce them (4 out of 4 passed), but the audit log showed why. The decision's quote joined bits from two cited chunks with "...", and the check wanted the whole quote to come from a *single* chunk. Now each bit just has to appear word for word in *one of* the cited chunks. It's just as strict about the wording, but it works for statements that combine two sources. (The agent refused instead of answering, which is the safe way to fail.)
- **Fourth run: 33 of 34.** I reproduced the last failure (2022 incident timing, unverified twice) and looked at it. The quote joined two sentences that *aren't* next to each other in the PDF without marking the gap, so the check was right to reject it. But the retry feedback never said how to fix it. Now the answer prompt says to join sentences that aren't next to each other with " ... ", and the feedback says the same.
- **Fifth run:** it hit the free tier's daily quota, so 4 cases couldn't run. Of the 30 that did, 29 passed. The one failure was a correct answer ("Do not check the customer's ID") that a grading pattern missed, and that pattern is fixed now.
- The prompt version is now `2026-12-15.3`.

---

## Task 3: Chat UI

### D44. The UI only talks to the API, over HTTP
- **Decision:** the Streamlit app in `ui/` never imports the backend. It calls the REST API through a small client ([client.py](../ui/policy_ui/client.py)) and ships as its own image ([Dockerfile.ui](../Dockerfile.ui)), with just Streamlit and httpx inside.
- **Why:** that's the split in the architecture diagram. The UI can scale or be swapped (React in production) without touching the backend, and the API stays the one place that enforces the rules.
- **Alternatives:** importing `PolicyAgent` straight into Streamlit. Quicker to write, but then the UI would carry the models, the database and the LLM key.

### D45. Every failure has a "kind", and the kind decides what the user sees
- **Decision:** the client turns every failure into an `ApiError` with a kind: unreachable, timeout, overloaded, quota, invalid, unauthorized, too large or server. [view.py](../ui/policy_ui/view.py) maps each kind to a message and decides if a "Try again" button makes sense. Retrying sends the same question again in the same session.
- **Why:** "try again" is the right answer for an overloaded model or a network blip, and the wrong one for a bad file or a used-up quota. Unexpected errors only show the request id, so the details stay in the logs.

### D46. A used-up daily quota is its own error (HTTP 429), not "overloaded" (503)
- **Decision:** when every model fails with a *per-day* `RESOURCE_EXHAUSTED`, the LLM client raises `LLMQuotaExceededError`. The API answers 429 `llm_quota_exhausted` with `Retry-After` set to the next reset (midnight Pacific time, per [Google's docs](https://ai.google.dev/gemini-api/docs/rate-limits)), and the UI shows that time in the viewer's own time zone. Per-minute limits still count as "overloaded". The eval runner doesn't wait around on a quota error either.
- **Why:** before, a used-up quota said "retry in 30 seconds", which can't work until the next day.

### D47. An offline demo mode (`LLM_PROVIDER=demo`)
- **Decision:** [demo.py](../src/rag/generation/demo.py) is a rule-based stand-in for the LLM. Everything else is real: picking the version, hybrid search, reranking, the citation checks, session memory and the audit log. Its "answers" are the best matching policy sentences, quoted word for word, so they pass the same verification. Putting `[demo:overloaded]` or `[demo:quota]` in a question fakes those errors.
- **Why:** the free tier runs out, and the UI still needs building, testing and showing. The health check and the sidebar say "Demo mode" so nobody takes the extracts for real reasoning, and the audit log records the model as `demo`.

### D48. Conversations survive a page reload
- **Decision:** the session id lives in the URL (`?session=...`). After a reload the page fetches `GET /v1/sessions/{id}/history` and shows the conversation again. "New conversation" starts a fresh id. The greeting is shown by the UI only and is never sent to the agent's memory.

### D49. The look comes from the presentation deck
- **Decision:** the palette, JetBrains Mono for headings and the blurred teal and magenta background all come from the deck's build script, in `.streamlit/config.toml` and [theme.py](../ui/policy_ui/theme.py). Body text is Inter, because the deck's Calibri isn't free to use on the web. Version badges are pills like on the slides, and unusual outcomes (not covered, unverified, a fallback year) get their own banner.

### D50. Uploads are indexed inside the request, for now
- The documents page waits while the API parses, chunks and embeds the PDF. For the policy PDFs here that's a few seconds, so it's fine for the PoC. In production the API would only store the file and queue a job, and the page would poll the job's status, like the ingestion flow in the architecture diagram.

### D51. A wrong document is withdrawn, not deleted
- **Decision:** `DELETE /v1/documents/{id}` (and the "Withdraw" button, and `rag withdraw`) marks the version `withdrawn` in one transaction and recalculates the dates of the others, so withdrawing 2024 makes 2022 current again. Withdrawn versions are never searched. Their passages stay in the database, and uploading the same file again restores the version without parsing or embedding it again.
- **Why:** the audit log points at version and passage ids. Deleting them would leave old answers impossible to explain, which is the opposite of what an auditable system should do.
- **Erasing for real:** `rag withdraw --purge` deletes the version, its passages and embeddings, and the uploaded PDF if it's one of ours (files elsewhere aren't the API's to delete). It asks for confirmation and is CLI only, so nobody does it by accident from the browser.
- **Database upgrade:** the schema adds the `withdrawn` status and a `withdrawn_at` column in a way that also upgrades an existing database at start-up.

### D52. Uploads that can't be a real policy edition are rejected
- A test upload exposed this. A Greek title made an empty document id, because ids only kept ASCII letters, and a 2010 "edition" was accepted with a start date in 2026.
- **Fixes:** ids keep letters from any script (`πολιτική-επιστροφών`), an empty id is rejected, and a start date has to fall in the edition's year or late in the year before (1 December 2023 for a 2024 edition is fine, 2026 for a 2010 edition isn't).

### D53. Showing the agent's steps live is on the roadmap
- For now there's a spinner while the answer is worked out (usually 10 to 20 seconds). Streaming the steps ("finding the 2020 version", "searching", "checking sources") would make the wait feel shorter, but it needs a streaming endpoint, so it waits for later.

## Verification

**Steps 1 to 3**

- 36 unit tests (the parser on generated PDFs, chunking, metadata, version picking, RRF, and the retriever and ingestion with fakes) and 3 integration tests (real Postgres and the 4 PDFs).
- Integration checks: the date ranges line up with no gaps (2020 → 2021 → 2022 → 2024 → now). The 2020 refund question brings back the 2020 §1 Refund Policy chunk with the 7-day rule first. The 2022 bank statement rule is found for 2022.
- `ruff` and `mypy --strict` are clean.

**Steps 4 to 6**

- 20 more unit tests run the whole graph with a scripted LLM and in-memory checkpoints. They cover: year scoping, the tool loop, off-topic and clarify paths, "no such version", the "no 2022 edition" note, abstaining, retrying after a misquote, never returning an unverified answer, dropping an unsupported action, a judge outage, keeping sessions apart, and input validation. There are also tests for the verification functions and the routing limits.
- Live runs on 2026-12-14, with Gemini on the free tier:
  - **2020 refund example:** "Decline the refund request", with the 7-day window, the paper receipt being mandatory (bank transactions don't count), and the instruction to explain politely, offer a manager and log it. Everything is cited to 2020 §1 and verified.
  - **Follow-up "And what would the current policy say?":** answered from 2024. The 30-day window applies, but a bank transaction *isn't* one of the accepted proofs listed.
  - **Comparing 2020 and 2024 theft handling:** cites both versions.
- Totals: 56 unit and 3 integration tests pass, and `ruff` and `mypy --strict` are clean.

**Step 7**

- 17 API tests drive the real app and agent graph with a scripted LLM. They cover a cited answer, follow-ups and history in one session, passing on and cleaning request ids, the 422, 401, 413, 503 and 500 cases (500 without leaking details), listing policies, PDF upload (overrides, duplicates, rejected files, nothing left lying around), health and readiness, and the OpenAPI schema. Another test checks that both answers and failures get audited.
- Live run against Postgres and Gemini: the 2020 example and its follow-up were answered and verified (8 and 18 seconds), the history came back, and both requests are in `audit_event` with their versions and cited chunks. Uploading a PDF that was already indexed returned `skipped_duplicate`.
- Totals: 74 unit and 3 integration tests pass, and `ruff` and `mypy --strict` are clean.

**Step 8**

- 13 unit tests for the evaluation: scoring each check, only counting facts from what the agent itself says, asking the history in the same session, retrying outages, and validating the dataset I ship. 4 more agent and verification tests cover the fixes.
- Five full runs against Gemini (see [evaluation.md](evaluation.md)): 32, 32, 32 and 33 out of 34, then 29 out of 30 scored once the daily quota ran out. Every single run got the policy version right, only cited the right version, and made no forbidden claims.
- Totals: 88 unit and 3 integration tests pass, and `ruff` and `mypy --strict` are clean.

**Task 3**

- 31 UI tests: the client against a mocked API (every error kind, the API key, upload fields, readiness that never throws), the view logic (badges, banners, the quota reset time in Athens and in UTC), and the pages run headless with Streamlit's `AppTest` (greeting, a cited answer, keeping the session, retry after an overload, no retry on quota, restoring a conversation from the URL, "New conversation", the documents table). 5 more backend tests cover the quota error, the reset time and demo mode going through the real agent.
- Live run in the browser against the API in demo mode: the example question, a follow-up that switched to 2024, the sources panel, and both simulated errors (the quota one said 10:00, Athens time). The UI image builds, runs as a non-root user and reports healthy.
- Not tested in the browser: attaching a PDF (the browser tool couldn't attach files). The upload request is covered by the client tests and by the API's own upload tests.
- Totals: 126 unit and 3 integration tests pass, and `ruff` and `mypy --strict` are clean.

**Withdrawing documents**

- 7 more unit tests (restoring by uploading the same file, purge only deleting our own uploads, the DELETE endpoint and its API key, the client call, Greek ids, start dates far from the edition year) and 1 integration test on the real database: withdraw 2024, check that 2022 becomes current and the passages are kept, upload the same PDF to restore it, and leave the database as it was.
- Checked in the browser: the "Withdraw" confirmation dialog.
- Totals: 133 unit and 4 integration tests pass, and `ruff` and `mypy --strict` are clean.

