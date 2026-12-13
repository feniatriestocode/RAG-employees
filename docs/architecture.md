# Architecture & design choices

Status: **v0.1 draft** (Task 1). Diagrams: [`diagrams/`](diagrams/README.md). Implementation decisions: [`decisions.md`](decisions.md).

The assistant answers employee questions about internal policies (ApexNova
Commerce Group: refunds, theft handling, identity verification, customer
interaction, data privacy), for a specific policy year or version when asked.
**Factual correctness is the primary objective**, so the design favours
answers that are grounded, version-correct, cited and checked over answers
that are merely fluent, and prefers "the policy doesn't say" to a guess.

---

## 1. Guiding principles

1. **Evidence or nothing.** The LLM only rephrases and organises retrieved policy text. Every claim in an answer must cite a chunk returned by a tool *in the same turn*; uncited or unsupported claims fail verification.
2. **Version resolution is deterministic, not generated.** "2020 policy", "the policy in March 2022" or "current policy" is mapped to a concrete `document_version` by code and a database lookup, never by the model guessing. Retrieval is then filtered to that version, so text from another year cannot leak into the answer.
3. **Explicit about scope.** Every answer states which policy version it is based on. With no year given, the assistant uses the version in effect today and says so.
4. **Abstain over hallucinate.** If evidence is insufficient after a bounded number of retries, the assistant says the policy does not cover it and points to escalation.
5. **Auditable.** Each answer is reproducible from its audit record: question, resolved version, retrieved chunk ids, prompt/model versions, verification result.
6. **Stateless compute, durable state.** API pods hold no session state, so they scale horizontally; conversation state lives in a checkpointer.

## 2. Components (production view)

| Component | Responsibility | Why this choice |
|---|---|---|
| **Chat UI** | Conversational Q&A, citations with page links, version badge, error/retry states, admin upload page. | Thin client over the REST API, so it can be swapped (Streamlit/Chainlit for the PoC, React for production) without touching the backend. |
| **API gateway / ingress** | TLS, JWT validation against the IdP, rate limits, payload limits. | Keeps cross-cutting security out of application code. |
| **Policy Query API** (FastAPI) | `POST /v1/chat`, `GET /v1/sessions/{id}`, health/readiness. Hosts the LangGraph agent. | Async Python, Pydantic validation, OpenAPI out of the box; same language as the LangGraph ecosystem. |
| **LangGraph agent** | Step-wise reasoning: understand query → resolve version → tool-driven retrieval → grade evidence → generate → verify → persist. | Explicit state graph = inspectable, testable nodes, bounded loops, built-in checkpointing for per-session memory. |
| **Reranker** | Cross-encoder rescoring of the hybrid-search candidates. | Biggest single precision gain in retrieval; separate service so it can be scaled/placed on GPU independently. |
| **Ingestion API + workers** | Upload, validation, async parse → metadata → chunk → embed → index. | Heavy work off the request path; workers scale on queue depth; idempotent by file hash. |
| **PostgreSQL + pgvector** | Document/version registry, chunks, embeddings (HNSW), full-text (GIN), session checkpoints, audit log. | One transactional store: version metadata, vectors and keywords are filtered/joined in one query, and a new version is activated atomically. Read replicas for retrieval load. |
| **Object storage** | Original PDFs, immutable and versioned. | Source of truth for re-processing and for "open the original page" links. |
| **Queue (+ DLQ)** | Decouples upload from processing; failed jobs land in a dead-letter queue. | Back-pressure and safe retries for large batches. |
| **Redis** | Answer cache (keyed by normalised question + resolved version), embedding cache, rate-limit counters. | Cuts LLM cost/latency for repeated questions. |
| **LLM gateway + providers** | Chat model and embedding model behind one client with timeouts, retries, fallback model, quotas. | Provider-agnostic; isolates the system from a single vendor's outages. |
| **Observability** | OpenTelemetry metrics/logs/traces; LLM tracing (Langfuse or LangSmith) per agent step. | Debug *why* an answer was produced, not just that a request was slow. |
| **CI/CD** | Lint, type-check, tests, **offline eval gate** (fails the build if answer accuracy / citation precision on the eval set drops), image build, IaC deploy. | Prompt and model changes are treated like code changes. |

## 3. Version-aware data model (sketch)

```text
policy_family        (family_id, name)                         e.g. "Customer Management Policy"
document_version     (version_id, family_id, version_label, year,
                      effective_from, effective_to NULL,        -- validity window
                      source_uri, sha256 UNIQUE, status,        -- pending|indexed|failed|needs_review
                      ingested_at, parser_version, embed_model)
chunk                (chunk_id, version_id, section_path,       -- "4 Refunds > 4.2 Proof of purchase"
                      page_start, page_end, text, token_count,
                      tsv tsvector,       -- GIN index (keyword / exact terms like "7 days")
                      embedding vector(N))-- HNSW index
audit_event          (id, session_id, user_id, question, resolved_version_id,
                      retrieved_chunk_ids[], answer, verification, model, prompt_version, latency_ms, ts)
```

- **Resolving a version:** `year = 2020` → the version whose `[effective_from, effective_to)` covers that year (latest in that year if several); `current` → `effective_to IS NULL`; an explicit label → exact match. If nothing covers the requested period, the agent says which versions exist instead of falling back silently.
- **Activating a new version** happens in one transaction: insert chunks, set the previous version's `effective_to`, flip status to `indexed`. Readers never see a half-indexed document.
- **Hybrid retrieval:** vector similarity and full-text rank are fused (reciprocal rank fusion), both with `WHERE version_id = :v`, then reranked. Keyword search matters here because policy answers hinge on exact terms and numbers ("7 days", "paper receipt").

## 4. Agent design (summary of diagram 2.2)

| Node | Type | Guards against |
|---|---|---|
| `load_context` | code | losing follow-up context ("and in 2024?") |
| `understand_query` | LLM, structured output | ambiguous follow-ups; wrong year extraction |
| `resolve_policy_version` | deterministic tool | answering from the wrong year/version |
| `agent` + tools (`search_policy`, `get_section`, `compare_versions`) | LLM tool-calling loop, max N steps | single-shot retrieval misses; partial sections |
| `grade_evidence` | LLM judge + rules | answering from irrelevant or off-version chunks |
| `rewrite_query` | LLM | vocabulary mismatch (bounded retries) |
| `generate_answer` | LLM, structured (decision, actions, citations) | unstructured, uncited prose |
| `verify_answer` | code checks + LLM judge | hallucinated citations, misquotes, unsupported claims |
| `abstain` / `ask_clarification` | code / LLM | confident wrong answers |
| `persist` | code | missing memory or audit trail |

Answer format (matches the expected output in the brief): **decision** first ("decline the refund"), then **actions** as bullets, then **citations** (document, version, section, page) and the version badge.

## 5. How the design scales

- **Users:** stateless UI and API pods behind autoscaling; session state in Postgres via the LangGraph checkpointer; Redis caching; per-user rate limits.
- **Documents (count and size):** async, idempotent ingestion with page-batch parsing and batched embeddings; workers autoscale on queue depth; HNSW indexes; partitioning of `chunk` by family / active-vs-archived when tables grow; retriever behind an interface so pgvector can be replaced by a dedicated vector DB without touching the agent.
- **LLM dependency:** gateway with timeouts, retries, fallback model; token budgets per request; streaming responses to the UI.

## 6. Assumptions (please confirm or correct)

1. **Documents are versions of one policy family** (four yearly editions of the same customer-management guidelines). The model also supports several families.
2. **"Based on the 2020 policy"** means the version in effect in 2020. With no year, the assistant uses the current (latest effective) version and says so.
3. **PDFs are text-based**; OCR is designed in as a fallback but not a PoC priority.
4. **Deployment target is cloud-agnostic Kubernetes** with managed services (mapping below). The PoC runs locally with `docker-compose` (API, worker, Postgres/pgvector, Redis, UI), mirroring production topology.
5. **Auth:** the PoC uses a simple API key / mocked user; production uses OIDC SSO with `employee` and `policy-admin` roles (upload restricted to admins).
6. **Session memory** uses LangGraph's Postgres checkpointer keyed by `session_id`; long conversations are summarised beyond a token budget.

## 7. Cloud mapping (reference)

| Logical component | Azure | AWS |
|---|---|---|
| Kubernetes | AKS (+ KEDA add-on) | EKS (+ KEDA) |
| Postgres + pgvector | Azure Database for PostgreSQL Flexible Server | RDS / Aurora PostgreSQL |
| Object storage | Blob Storage (versioning, immutability policy) | S3 (versioning, Object Lock) |
| Queue | Service Bus | SQS |
| Redis | Azure Cache for Redis | ElastiCache |
| LLM / embeddings | Azure OpenAI, or Anthropic via gateway | Bedrock |
| IdP | Entra ID | Cognito / corporate IdP |
| Secrets | Key Vault | Secrets Manager |
| Edge | Front Door + WAF | CloudFront + WAF |

## 8. Open decisions for Task 2/3

| Decision | Options | Current recommendation |
|---|---|---|
| LLM provider | OpenAI / Azure OpenAI, Anthropic (Claude), Gemini, Groq, local (Ollama) | **Decided:** Google Gemini, AI Studio free tier (no-cost constraint), behind a provider-agnostic client; Groq/Ollama as free fallbacks. |
| Embeddings | Provider API vs local (e.g. `bge`/`e5` via sentence-transformers) | **Decided:** local model, switchable via config. |
| UI | Streamlit, Chainlit, React | **Decided:** Streamlit; React noted as the production path. |
| Cloud | Azure, AWS, agnostic | **Decided:** cloud-agnostic; Azure/AWS mapping kept for reference. |
