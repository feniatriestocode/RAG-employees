-- Policy store schema. Idempotent: safe to run on every start-up.
-- {embedding_dim} is substituted from settings (must match the embedding model).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS policy_family (
    family_id     TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    organization  TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per edition/version of a policy document.
-- [effective_from, effective_to) is the validity window; effective_to IS NULL = in effect now.
CREATE TABLE IF NOT EXISTS document_version (
    version_id       TEXT PRIMARY KEY,
    family_id        TEXT NOT NULL REFERENCES policy_family (family_id),
    title            TEXT NOT NULL,
    version_label    TEXT NOT NULL,
    year             INT  NOT NULL,
    effective_from   DATE NOT NULL,
    effective_to     DATE,
    status           TEXT NOT NULL,
    source_uri       TEXT NOT NULL,
    sha256           TEXT NOT NULL UNIQUE,
    page_count       INT  NOT NULL,
    parser_version   TEXT NOT NULL,
    embedding_model  TEXT NOT NULL,
    error            TEXT,
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT valid_window CHECK (effective_to IS NULL OR effective_to > effective_from),
    UNIQUE (family_id, version_label)
);
CREATE INDEX IF NOT EXISTS ix_version_family_effective
    ON document_version (family_id, effective_from);

-- Withdrawing a version (added in Task 3). Written so it also upgrades an existing database.
ALTER TABLE document_version ADD COLUMN IF NOT EXISTS withdrawn_at TIMESTAMPTZ;
ALTER TABLE document_version DROP CONSTRAINT IF EXISTS document_version_status_check;
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'document_version_status') THEN
        ALTER TABLE document_version ADD CONSTRAINT document_version_status
            CHECK (status IN ('pending', 'indexed', 'failed', 'withdrawn'));
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS chunk (
    chunk_id        TEXT PRIMARY KEY,
    version_id      TEXT NOT NULL REFERENCES document_version (version_id) ON DELETE CASCADE,
    section_number  INT,
    section_title   TEXT NOT NULL,
    ordinal         INT  NOT NULL,
    page_start      INT  NOT NULL,
    page_end        INT  NOT NULL,
    text            TEXT NOT NULL,
    embedding       vector({embedding_dim}) NOT NULL,
    tsv             tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', section_title), 'A') ||
                        setweight(to_tsvector('english', text), 'B')
                    ) STORED
);
CREATE INDEX IF NOT EXISTS ix_chunk_version ON chunk (version_id, section_number, ordinal);
CREATE INDEX IF NOT EXISTS ix_chunk_tsv ON chunk USING GIN (tsv);
CREATE INDEX IF NOT EXISTS ix_chunk_embedding_hnsw
    ON chunk USING hnsw (embedding vector_cosine_ops);

-- Append-only audit trail: every answer (and every failed request) can be reviewed and
-- traced back to the exact evidence, policy versions, model and prompts used.
CREATE TABLE IF NOT EXISTS audit_event (
    id                   BIGSERIAL PRIMARY KEY,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id           TEXT,
    session_id           TEXT NOT NULL,
    question             TEXT NOT NULL,
    standalone_question  TEXT,
    status               TEXT NOT NULL,
    verification_status  TEXT NOT NULL,
    verification_issues  JSONB NOT NULL DEFAULT '[]',
    version_ids          TEXT[] NOT NULL DEFAULT '{}',
    cited_chunk_ids      TEXT[] NOT NULL DEFAULT '{}',
    answer               TEXT NOT NULL DEFAULT '',
    llm_model            TEXT NOT NULL,
    prompt_version       TEXT NOT NULL,
    latency_ms           INT NOT NULL,
    error                TEXT
);
CREATE INDEX IF NOT EXISTS ix_audit_session ON audit_event (session_id, created_at);
CREATE INDEX IF NOT EXISTS ix_audit_created ON audit_event (created_at);
