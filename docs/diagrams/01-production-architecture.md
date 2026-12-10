# 1. Production architecture

Components, deployment and runtime environment of the Policy Assistant.
The reference deployment is cloud-agnostic (Kubernetes + managed services); a
suggested Azure mapping is in [`../architecture.md`](../architecture.md#7-cloud-mapping-reference).

Two equivalent sources are kept:

- **[`production-architecture.drawio`](production-architecture.drawio)**: the presentation version with a hand-tuned layout (open in draw.io / diagrams.net, or the VS Code draw.io extension). Rendered: [`rendered/production-architecture.png`](rendered/production-architecture.png).
- **Mermaid** (below): the same components and connections as text, so it renders on any Markdown viewer and diffs cleanly in review.

![Production architecture](rendered/production-architecture.png)

### Mermaid source

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "htmlLabels": true}}}%%
flowchart TB
  %% ---------- Clients ----------
  subgraph CLIENTS["Clients"]
    EMP["Store employees<br/>(browser)"]
    ADM["Policy admins<br/>(upload PDFs)"]
  end

  %% ---------- Edge ----------
  subgraph EDGE["Edge & security"]
    WAF["CDN + WAF<br/>TLS termination"]
    GW["API gateway / ingress<br/>authN (JWT), rate limits,<br/>request size limits"]
    IDP["Identity provider<br/>OIDC SSO, roles:<br/>employee / policy-admin"]
  end

  %% ---------- Compute ----------
  subgraph K8S["Kubernetes cluster · multi-AZ · autoscaled"]
    UI["Chat UI<br/>stateless pods (HPA)"]
    API["Policy Query API<br/>FastAPI + LangGraph agent<br/>stateless pods (HPA on RPS/latency)"]
    ING["Ingestion API<br/>upload, job status,<br/>document registry"]
    WRK["Ingestion workers<br/>parse · chunk · embed<br/>(KEDA: scale on queue depth)"]
    RR["Reranker service<br/>cross-encoder<br/>(CPU/GPU node pool)"]
  end

  %% ---------- Data ----------
  subgraph DATA["Managed data services"]
    OBJ[("Object storage<br/>original PDFs<br/>immutable, versioned")]
    Q[["Job queue<br/>+ dead-letter queue"]]
    subgraph PGC["PostgreSQL cluster (HA primary + read replicas)"]
      PG[("Primary<br/>document & version registry<br/>chunks + pgvector HNSW<br/>full-text index (BM25-style)")]
      PGR[("Read replicas<br/>retrieval traffic")]
      MEM[("Session memory<br/>LangGraph checkpointer")]
      AUD[("Audit log<br/>question · evidence ids ·<br/>answer · model & prompt version")]
    end
    REDIS[("Redis<br/>response & embedding cache,<br/>rate-limit counters")]
  end

  %% ---------- Models ----------
  subgraph AI["Model providers (via LLM gateway: retries, fallbacks, quotas)"]
    LLM["Chat LLM<br/>planning, grading,<br/>answer, verification"]
    EMB["Embedding model"]
  end

  %% ---------- Platform ----------
  subgraph OPS["Platform & operations"]
    OBS["OpenTelemetry<br/>metrics · logs · traces"]
    LT["LLM tracing & evals<br/>(Langfuse / LangSmith)"]
    SEC["Secrets manager"]
    CI["CI/CD<br/>tests · offline eval gate ·<br/>image build · IaC"]
  end

  %% ---------- Request path ----------
  EMP --> WAF
  ADM --> WAF
  WAF --> UI
  UI -->|"REST /v1/chat"| GW
  UI -->|"REST /v1/documents"| GW
  GW <-.->|"token validation"| IDP
  GW --> API
  GW --> ING

  %% ---------- Query path ----------
  API -->|"hybrid search<br/>(vector + keyword,<br/>version filters)"| PGR
  API --> RR
  API <-->|"load / save state<br/>per session_id"| MEM
  API -->|"append-only"| AUD
  API <--> REDIS
  API --> LLM
  API -->|"query embedding"| EMB

  %% ---------- Ingestion path ----------
  ING -->|"store PDF"| OBJ
  ING -->|"register version<br/>status = pending"| PG
  ING -->|"enqueue job"| Q
  Q --> WRK
  WRK -->|"read PDF"| OBJ
  WRK -->|"batch embed"| EMB
  WRK -->|"upsert chunks,<br/>activate version"| PG
  PG -.->|"streaming replication"| PGR

  %% ---------- Ops ----------
  K8S -.->|"telemetry"| OBS
  API -.->|"agent traces"| LT
  SEC -.->|"secrets"| K8S
  CI -.->|"deploy"| K8S

  classDef store fill:#eef5ff,stroke:#3b6fb6,color:#0b2545;
  classDef compute fill:#effaf1,stroke:#2f8f46,color:#0d3318;
  classDef ext fill:#fff6e6,stroke:#c07a00,color:#4a2f00;
  classDef edge fill:#f5f0ff,stroke:#6b4bb8,color:#24124d;
  class OBJ,PG,PGR,MEM,AUD,REDIS,Q store;
  class UI,API,ING,WRK,RR compute;
  class LLM,EMB ext;
  class WAF,GW,IDP edge;
```

## How it scales

| Concern | Mechanism |
|---|---|
| Many concurrent users | UI and Query API are stateless; all conversation state lives in the checkpointer, so any pod can serve any turn. HPA scales on RPS / p95 latency. |
| Read-heavy retrieval | Retrieval goes to Postgres read replicas; HNSW index for vectors, GIN index for full text; metadata filters (policy family, version, effective dates) applied in the same query. |
| Many / large PDFs | Ingestion is asynchronous: the API only stores the file and enqueues a job. Workers scale on queue depth, process page-batches, embed in batches, and are idempotent (keyed by file SHA-256), so retries are safe. |
| Slow or failing LLM provider | LLM gateway with timeouts, retries with backoff, fallback model, per-tenant quotas; Redis cache for repeated questions and embeddings. |
| Growth beyond one Postgres | Retriever is behind an interface: chunks table can be partitioned (by policy family / active vs archived), and the vector index can move to a dedicated vector DB without touching the agent. |
| Reliability | Multi-AZ cluster, HA Postgres, dead-letter queue for failed ingestion jobs, readiness/liveness probes, PodDisruptionBudgets. |
