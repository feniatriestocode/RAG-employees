# 2. High-level architectural flow

How the data, the processes and the components fit together, from three angles:

1. **System overview**: the offline ingestion pipeline and the online query path, and the store they share.
2. **Agent flow (LangGraph)**: the step-by-step reasoning graph behind `POST /v1/chat`.
3. **Example sequence**: the "refund without receipt, 2020 policy" question end to end.

## 2.1 System overview

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "htmlLabels": true}}}%%
flowchart TB
  subgraph OFFLINE["Ingestion pipeline (asynchronous)"]
    direction LR
    U["Admin uploads PDF<br/>+ optional metadata<br/>(policy family, version,<br/>effective date)"] --> V{"Validate<br/>type · size · malware scan<br/>SHA-256 duplicate?"}
    V -->|"duplicate"| DUP["Return existing<br/>document version"]
    V -->|"invalid"| REJ["Reject with reason"]
    V -->|"ok"| S["Store original PDF<br/>(object storage)"]
    S --> R["Register version<br/>status = pending"]
    R --> QQ[["Queue job"]]
    QQ --> P["Parse, layout-aware<br/>text, headings, tables, pages<br/>OCR fallback for scans"]
    P --> M["Resolve metadata<br/>year · version · effective_from<br/>(uploader &gt; PDF &gt; extracted,<br/>low confidence → needs review)"]
    M --> C["Structure-aware chunking<br/>by section, keeps section path<br/>+ page numbers"]
    C --> E["Embed in batches"]
    E --> W["Single transaction:<br/>insert chunks · set validity window<br/>(previous version gets effective_to)<br/>status = indexed"]
    W --> SM["Smoke test: retrieve<br/>own sections back"]
  end

  DB[("PostgreSQL + pgvector<br/>documents · versions · chunks<br/>embeddings · full-text")]
  W --> DB

  subgraph ONLINE["Query path (synchronous, per request)"]
    direction LR
    Q1["Employee question<br/>+ session_id"] --> A["Policy Query API<br/>authN, validation,<br/>rate limit"]
    A --> G["LangGraph agent<br/>(see 2.2)"]
    G <--> T["Tools<br/>resolve_policy_version<br/>search_policy · get_section<br/>compare_versions"]
    T --> DB
    G <--> MEMS[("Session memory<br/>checkpointer")]
    G --> ANS["Answer + citations<br/>(doc, version, section, page)<br/>+ policy version used"]
    G --> AUDL[("Audit log")]
  end

  ANS --> UIX["Chat UI renders answer,<br/>citations, version badge"]
```

## 2.2 Agent flow (LangGraph state graph)

The agent never answers from what the model happens to remember. Every statement in the final answer has to be backed by a chunk that a tool returned for this question, and it gets checked before it goes out.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "htmlLabels": true}}}%%
flowchart TB
  START(["START<br/>question, session_id"]) --> LC["load_context<br/>prior turns, active policy year/version,<br/>last cited documents"]
  LC --> UQ["understand_query  (LLM, structured output)<br/>• rewrite follow-up into standalone question<br/>• temporal scope: year | version | date | current | compare<br/>• intent, in-scope?"]

  UQ -->|"out of scope /<br/>not a policy question"| OOS["respond_out_of_scope<br/>say what the assistant covers"]
  UQ -->|"ambiguous<br/>(e.g. unknown year)"| CLAR["ask_clarification"]
  UQ -->|"policy question"| RV["resolve_policy_version  (deterministic tool)<br/>year/date → version in effect then<br/>none given → current version, stated explicitly"]

  RV -->|"requested year not covered"| NOV["Explain which versions exist<br/>and ask which to use"]
  RV --> AG{{"agent  (LLM with tools)<br/>plans and calls tools"}}

  AG -->|"search_policy(query, version_id)"| RET["Hybrid retrieval<br/>vector + full-text, version filter<br/>→ cross-encoder rerank → top-k"]
  AG -->|"get_section(doc, section)"| SEC["Expand to full section<br/>(neighbouring chunks)"]
  AG -->|"compare_versions(topic, v1, v2)"| CMP["Retrieve same topic<br/>in both versions"]
  RET --> AG
  SEC --> AG
  CMP --> AG

  AG -->|"done gathering"| GE{"grade_evidence<br/>relevant? from the requested version?<br/>enough to answer?"}
  GE -->|"insufficient,<br/>retries left"| RW["rewrite_query<br/>synonyms, sub-questions"] --> AG
  GE -->|"insufficient,<br/>retries exhausted"| ABS["abstain<br/>'the policy does not cover this'<br/>+ escalation guidance"]
  GE -->|"sufficient"| GEN["generate_answer  (LLM, structured)<br/>decision · actions · rationale<br/>citations = evidence chunk ids only"]

  GEN --> VER{"verify_answer<br/>• cited ids ∈ retrieved evidence<br/>• quoted text appears verbatim<br/>• each claim supported (LLM judge)<br/>• all citations from resolved version"}
  VER -->|"fails, 1 retry"| GEN
  VER -->|"fails again"| ABS
  VER -->|"passes"| FIN["finalize<br/>format answer, version badge,<br/>note if a newer version differs"]

  OOS --> SAVE
  CLAR --> SAVE
  NOV --> SAVE
  ABS --> SAVE
  FIN --> SAVE["persist<br/>session memory (checkpointer)<br/>audit record"]
  SAVE --> END(["END<br/>response to API"])

  classDef llm fill:#fff6e6,stroke:#c07a00,color:#4a2f00;
  classDef det fill:#eef5ff,stroke:#3b6fb6,color:#0b2545;
  classDef guard fill:#fdecec,stroke:#b83b3b,color:#4d1212;
  class UQ,AG,GEN,RW llm;
  class RV,RET,SEC,CMP,LC,SAVE det;
  class GE,VER,ABS guard;
```

Legend: orange = LLM step, blue = deterministic code / data access, red = correctness guardrail.

## 2.3 Example sequence: "Based on the 2020 policy, can I refund without a receipt after 10 days?"

```mermaid
sequenceDiagram
  autonumber
  actor E as Employee
  participant UI as Chat UI
  participant API as Query API
  participant AG as LangGraph agent
  participant MEM as Session memory
  participant DB as Postgres / pgvector
  participant LLM as LLM

  E->>UI: question (session s-42)
  UI->>API: POST /v1/chat {session_id, message}
  API->>AG: invoke(thread_id = s-42)
  AG->>MEM: load prior state
  AG->>LLM: understand_query
  LLM-->>AG: scope = year 2020, topic = refunds
  AG->>DB: resolve_policy_version(year = 2020)
  DB-->>AG: version_id = apex-cmp-2020
  AG->>DB: search_policy("refund window, receipt requirement", apex-cmp-2020)
  DB-->>AG: top-k chunks: refund window, proof of purchase (illustrative)
  AG->>LLM: grade_evidence
  LLM-->>AG: sufficient
  AG->>LLM: generate_answer(evidence)
  LLM-->>AG: decline · 7-day window · paper receipt required · offer escalation [cites]
  AG->>AG: verify_answer (ids, quotes, version, support)
  AG->>MEM: save turn + active version 2020
  AG->>DB: write audit record
  AG-->>API: answer + citations + version used
  API-->>UI: 200 JSON
  UI-->>E: answer with "2020 policy" badge and page links
```

A follow-up like *"And what does the current policy say?"* picks up the topic from the session memory, turns `current` into the 2024 version, and the agent can call `compare_versions` to point out what changed.
