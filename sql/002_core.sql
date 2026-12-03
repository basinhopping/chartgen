-- 002_core.sql
-- Core relational schema. No extension dependencies: the embedding column and
-- its vector index live in 003_embeddings.sql.
--
-- Design note. Numeric facts and narrative text both come from the same 10-K
-- filings, so both sides key on (cik, accession). That shared key is what makes
-- a hybrid answer joinable rather than two unrelated lookups.

-- ---------------------------------------------------------------- companies

CREATE TABLE IF NOT EXISTS companies (
    cik              text PRIMARY KEY,
    ticker           text,
    name             text NOT NULL,
    sic              text,
    sic_description  text,
    ingested_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT companies_cik_format CHECK (cik ~ '^[0-9]{10}$')
);

CREATE INDEX IF NOT EXISTS companies_ticker_idx ON companies (ticker);

COMMENT ON TABLE companies IS
    'One row per filer. cik is the SEC Central Index Key, zero-padded to 10 digits.';

-- ---------------------------------------------------------------- filings

CREATE TABLE IF NOT EXISTS filings (
    accession        text PRIMARY KEY,
    cik              text NOT NULL REFERENCES companies (cik) ON DELETE CASCADE,
    form             text NOT NULL,
    fiscal_year      integer,
    fiscal_period    text,
    period_end       date,
    filed_date       date,
    primary_doc_url  text,
    CONSTRAINT filings_accession_format CHECK (accession ~ '^[0-9]{10}-[0-9]{2}-[0-9]{6}$')
);

CREATE INDEX IF NOT EXISTS filings_cik_year_idx ON filings (cik, fiscal_year);
CREATE INDEX IF NOT EXISTS filings_form_idx      ON filings (form);

COMMENT ON TABLE filings IS
    'One row per filing. accession is the SEC accession number, e.g. 0000320193-24-000123.';

-- ---------------------------------------------------------------- facts

CREATE TABLE IF NOT EXISTS facts (
    id               bigserial PRIMARY KEY,
    cik              text NOT NULL REFERENCES companies (cik) ON DELETE CASCADE,
    accession        text,
    taxonomy         text NOT NULL,
    concept          text NOT NULL,
    label            text,
    unit             text NOT NULL,
    period_start     date,
    period_end       date NOT NULL,
    is_instant       boolean NOT NULL,
    fiscal_year      integer,
    fiscal_period    text,
    form             text,
    filed_date       date,
    value            numeric,

    -- NULLS NOT DISTINCT (PostgreSQL 15+) is required here: period_start is NULL
    -- for instantaneous facts such as Assets, and with default NULL handling the
    -- same instant fact would be insertable repeatedly, defeating ON CONFLICT.
    CONSTRAINT facts_natural_key
        UNIQUE NULLS NOT DISTINCT
        (cik, taxonomy, concept, unit, period_start, period_end, accession)
);

CREATE INDEX IF NOT EXISTS facts_concept_idx    ON facts (taxonomy, concept);
CREATE INDEX IF NOT EXISTS facts_cik_year_idx   ON facts (cik, fiscal_year);
CREATE INDEX IF NOT EXISTS facts_period_end_idx ON facts (period_end);

COMMENT ON TABLE facts IS
    'Normalized XBRL numeric facts from data.sec.gov companyfacts. One row per '
    'concept/unit/period/filing. The same period is reported by several filings, '
    'so read through v_facts_latest rather than querying this table directly.';
COMMENT ON COLUMN facts.is_instant IS
    'True when the fact is a point-in-time value (no period_start), e.g. Assets. '
    'False for duration facts, e.g. Revenues over a fiscal year.';

-- ---------------------------------------------------------------- metric_map

CREATE TABLE IF NOT EXISTS metric_map (
    metric     text    NOT NULL,
    taxonomy   text    NOT NULL,
    concept    text    NOT NULL,
    unit       text    NOT NULL,
    priority   integer NOT NULL DEFAULT 100,
    PRIMARY KEY (metric, taxonomy, concept, unit)
);

COMMENT ON TABLE metric_map IS
    'Curated map from a friendly metric name to the us-gaap concepts that express '
    'it. Several concepts map to one metric because filers change tags over time '
    '(Revenues vs RevenueFromContractWithCustomerExcludingAssessedTax). Lower '
    'priority wins when a company-year has more than one candidate.';

-- ---------------------------------------------------------------- documents

CREATE TABLE IF NOT EXISTS documents (
    id             bigserial PRIMARY KEY,
    accession      text NOT NULL REFERENCES filings (accession) ON DELETE CASCADE,
    cik            text NOT NULL,
    section        text NOT NULL,
    section_title  text,
    fiscal_year    integer,
    char_len       integer,
    CONSTRAINT documents_section_known CHECK (section IN ('item1a', 'item7')),
    CONSTRAINT documents_unique UNIQUE (accession, section)
);

COMMENT ON TABLE documents IS
    'One row per extracted 10-K narrative section. item1a is Risk Factors, '
    'item7 is Management Discussion and Analysis.';

-- ---------------------------------------------------------------- chunks

CREATE TABLE IF NOT EXISTS chunks (
    id            bigserial PRIMARY KEY,
    document_id   bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    cik           text NOT NULL,
    accession     text NOT NULL,
    section       text NOT NULL,
    fiscal_year   integer,
    chunk_index   integer NOT NULL,
    token_count   integer,
    content       text NOT NULL,
    CONSTRAINT chunks_unique UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_cik_section_idx ON chunks (cik, section);
CREATE INDEX IF NOT EXISTS chunks_year_idx        ON chunks (fiscal_year);

COMMENT ON TABLE chunks IS
    'Narrative text split to the embedding model context (512 tokens, 64 overlap). '
    'The embedding column is added by 003_embeddings.sql.';
