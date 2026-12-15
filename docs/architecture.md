# Architecture & design choices

Status: **v0.1 draft** (Task 1). Diagrams: [`diagrams/`](diagrams/README.md). The decisions I made while building it: [`decisions.md`](decisions.md).

The assistant answers employees' questions about internal policies (for ApexNova
Commerce Group that's refunds, theft handling, ID checks, talking to customers and
data privacy), and it can answer for a specific policy year or version when asked.
**Getting the facts right is the main goal.** So the design prefers answers that are
grounded, from the right version, cited and checked over answers that just sound good,
and it would rather say "the policy doesn't say" than guess.

---

## 1. Guiding principles

1. **Evidence or nothing.** The LLM only rephrases and organises policy text that was actually found. Every claim in an answer has to cite a chunk that a tool returned *for that same question*. Claims without a citation, or that the citation doesn't back up, fail verification.
2. **Code picks the version, the model doesn't guess it.** "2020 policy", "the policy in March 2022" or "current policy" gets mapped to a real `document_version` by code and a database lookup. Search is then limited to that version, so text from another year can't sneak into the answer.
3. **Always clear about scope.** Every answer says which policy version it's based on. If no year is given, the assistant uses the version in effect today and says so.
4. **"I don't know" beats making things up.** If there still isn't enough evidence after a limited number of tries, the assistant says the policy doesn't cover it and points to who to ask.
5. **Everything is traceable.** Each answer can be rebuilt from its audit record: the question, the version used, the chunks found, the prompt and model versions, and the verification result.
6. **Stateless compute, durable state.** The API pods don't keep any session state, so I can just add more of them. Conversation state lives in a checkpointer.

## 2. Components (production view)

| Component | What it does | Why I picked it |
|---|---|---|
| **Chat UI** | Questions and answers, citations with page links, a version badge, error and retry states, and an admin upload page. | A thin client on top of the REST API, so I can swap it (Streamlit or Chainlit for the PoC, React for production) without touching the backend. |
| **API gateway / ingress** | TLS, checking JWTs against the IdP, rate limits and payload limits. | Keeps the cross-cutting security stuff out of the app code. |
| **Policy Query API** (FastAPI) | `POST /v1/chat`, `GET /v1/sessions/{id}`, health and readiness. It hosts the LangGraph agent. | Python, Pydantic validation and OpenAPI out of the box, and it's the same language as the LangGraph world. |
| **LangGraph agent** | Works step by step: understand the question → pick the version → search with tools → judge the evidence → write the answer → check it → save. | An explicit state graph means nodes you can look at and test, loops with limits, and checkpointing for per-session memory built in. |
| **Reranker** | A cross-encoder that rescores the hybrid search results. | The biggest single boost to search precision. As its own service it can scale separately or sit on a GPU. |
| **Ingestion API + workers** | Upload and validation, then in the background: parse → metadata → chunk → embed → index. | The heavy work stays off the request path, workers scale with the queue length, and the file hash makes reruns safe. |
| **PostgreSQL + pgvector** | The register of documents and versions, chunks, embeddings (HNSW), full-text (GIN), session checkpoints and the audit log. | One transactional store. Version info, vectors and keywords get filtered and joined in one query, and a new version goes live all at once. Read replicas take the search load. |
| **Object storage** | The original PDFs, unchangeable and versioned. | The source of truth for reprocessing and for "open the original page" links. |
| **Queue (+ DLQ)** | Separates uploading from processing. Failed jobs end up in a dead-letter queue. | Handles big batches without overload and makes retries safe. |
| **Redis** | Answer cache (keyed by the normalised question plus the version), embedding cache and rate-limit counters. | Cuts LLM cost and waiting time for questions that come up again and again. |
| **LLM gateway + providers** | The chat model and the embedding model behind one client, with timeouts, retries, a backup model and quotas. | Not tied to one provider, so one vendor's outage doesn't take the whole thing down. |
| **Observability** | OpenTelemetry metrics, logs and traces, plus LLM tracing (Langfuse or LangSmith) for every agent step. | So I can see *why* an answer came out the way it did, not just that a request was slow. |
| **CI/CD** | Lint, type checks, tests, an **offline eval gate** (the build fails if answer accuracy or citation precision on the eval set drops), image build, and IaC deploy. | Changes to prompts and models get treated just like code changes. |

## 3. Version-aware data model (sketch)

```text
policy_family        (family_id, name)                         e.g. "Customer Management Policy"
document_version     (version_id, family_id, version_label, year,
                      effective_from, effective_to NULL,        # when it was in effect
                      source_uri, sha256 UNIQUE, status,        # pending, indexed, failed or needs_review
                      ingested_at, parser_version, embed_model)
chunk                (chunk_id, version_id, section_path,       # "4 Refunds > 4.2 Proof of purchase"
                      page_start, page_end, text, token_count,
                      tsv tsvector,        # GIN index (keywords and exact terms like "7 days")
                      embedding vector(N)) # HNSW index
audit_event          (id, session_id, user_id, question, resolved_version_id,
                      retrieved_chunk_ids[], answer, verification, model, prompt_version, latency_ms, ts)
```

- **Picking a version:** `year = 2020` means the version whose `[effective_from, effective_to)` covers that year (the latest one in that year if there are several). `current` means `effective_to IS NULL`. An explicit label has to match exactly. If nothing covers the period asked about, the agent says which versions exist instead of quietly falling back to something else.
- **Making a new version live** happens in one transaction: insert the chunks, set the previous version's `effective_to`, and switch the status to `indexed`. Nobody ever sees a half-indexed document.
- **Hybrid search:** vector similarity and full-text rank get combined (reciprocal rank fusion), both with `WHERE version_id = :v`, and then reranked. Keyword search matters here because policy answers hang on exact words and numbers ("7 days", "paper receipt").

## 4. Agent design (summary of diagram 2.2)

| Node | Type | What it protects against |
|---|---|---|
| `load_context` | code | losing the thread in follow-ups ("and in 2024?") |
| `understand_query` | LLM, structured output | vague follow-ups and picking up the wrong year |
| `resolve_policy_version` | a tool that's plain code | answering from the wrong year or version |
| `agent` + tools (`search_policy`, `get_section`, `compare_versions`) | LLM calling tools in a loop, N steps at most | a single search missing things, or only half a section |
| `grade_evidence` | LLM judge plus rules | answering from chunks that are irrelevant or from another version |
| `rewrite_query` | LLM | the question using different words than the policy (with a retry limit) |
| `generate_answer` | LLM, structured (decision, actions, citations) | rambling prose with no citations |
| `verify_answer` | code checks plus an LLM judge | made-up citations, misquotes and claims the evidence doesn't back |
| `abstain` / `ask_clarification` | code / LLM | confident wrong answers |
| `persist` | code | losing the memory or the audit trail |

The answer format matches what the brief expects: the **decision** first ("decline the refund"), then the **actions** as bullets, then the **citations** (document, version, section, page) and the version badge.

(This is the Task 1 design. The built graph is very close to it, and [decisions.md](decisions.md#step-5-langgraph-agent) explains where it ended up a bit different, for example evidence grading happening inside the `finish_research` tool.)

## 5. How the design scales

- **More users:** stateless UI and API pods with autoscaling, session state in Postgres through the LangGraph checkpointer, Redis caching and per-user rate limits.
- **More and bigger documents:** ingestion runs in the background and is safe to rerun, parsing goes page batch by page batch and embeddings in batches, workers autoscale with the queue length, and there are HNSW indexes. When the tables get big, `chunk` can be partitioned by policy family or by active versus archived. The retriever sits behind an interface, so pgvector could be swapped for a dedicated vector database without touching the agent.
- **Depending on an LLM:** a gateway with timeouts, retries and a backup model, a token budget per request, and answers streamed to the UI.

## 6. Assumptions (please confirm or correct)

1. **The documents are versions of one policy** (four yearly editions of the same customer management guidelines). The model can handle several policies too.
2. **"Based on the 2020 policy"** means the version that was in effect in 2020. With no year, the assistant uses the current (latest in effect) version and says so.
3. **The PDFs have real text in them.** OCR is planned as a fallback, but it isn't a PoC priority.
4. **I'm planning to deploy to Kubernetes without tying it to one cloud**, using managed services (see the mapping below). The PoC runs locally with `docker-compose` and mirrors the production setup.
5. **Auth:** the PoC uses a simple API key. Production uses OIDC SSO with `employee` and `policy-admin` roles, and only admins can upload.
6. **Session memory** uses LangGraph's Postgres checkpointer, keyed by `session_id`. Long conversations should get summarised past a token budget (that's on the roadmap).

## 7. Cloud mapping (for reference)

| Logical component | Azure | AWS |
|---|---|---|
| Kubernetes | AKS (+ KEDA add-on) | EKS (+ KEDA) |
| Postgres + pgvector | Azure Database for PostgreSQL Flexible Server | RDS / Aurora PostgreSQL |
| Object storage | Blob Storage (versioning, immutability policy) | S3 (versioning, Object Lock) |
| Queue | Service Bus | SQS |
| Redis | Azure Cache for Redis | ElastiCache |
| LLM / embeddings | Azure OpenAI, or Anthropic through a gateway | Bedrock |
| IdP | Entra ID | Cognito / corporate IdP |
| Secrets | Key Vault | Secrets Manager |
| Edge | Front Door + WAF | CloudFront + WAF |

## 8. Decisions for Task 2 and 3

| Decision | Options | Where I landed |
|---|---|---|
| LLM provider | OpenAI / Azure OpenAI, Anthropic (Claude), Gemini, Groq, local (Ollama) | **Decided:** Google Gemini on the free AI Studio tier (it had to cost nothing), behind a client that doesn't care about the provider. Groq and Ollama are free backups. |
| Embeddings | A provider's API or a local model (like `bge` or `e5`) | **Decided:** a local model, switchable in the config. |
| UI | Streamlit, Chainlit, React | **Decided:** Streamlit, with React as the production path. |
| Cloud | Azure, AWS, agnostic | **Decided:** cloud agnostic, with the Azure and AWS mapping kept for reference. |
