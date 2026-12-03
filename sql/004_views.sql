-- 004_views.sql
-- The surface the SQL specialist is allowed to see.
--
-- Why views and not the raw tables. Text-to-SQL accuracy falls off a cliff when
-- the model has to guess exact us-gaap concept strings
-- ("RevenueFromContractWithCustomerExcludingAssessedTax") and has to know that
-- the same fiscal year appears in several filings. Both problems are schema
-- problems, so they are solved in the schema: the model queries a small view
-- with friendly metric names and exactly one row per company-year-metric.
-- Everything the model needs to know then fits in the prompt.

-- ---------------------------------------------------------------- dedup layer
-- The same (concept, period) is restated across filings. Keep the most recently
-- filed value. DISTINCT ON treats NULLs as equal, which is what we want here:
-- instantaneous facts have period_start IS NULL and must still collapse.

CREATE OR REPLACE VIEW v_facts_latest AS
SELECT DISTINCT ON (cik, taxonomy, concept, unit, period_start, period_end)
       id, cik, accession, taxonomy, concept, label, unit,
       period_start, period_end, is_instant,
       fiscal_year, fiscal_period, form, filed_date, value
FROM   facts
ORDER  BY cik, taxonomy, concept, unit, period_start, period_end,
          filed_date DESC NULLS LAST, accession DESC;

COMMENT ON VIEW v_facts_latest IS
    'facts with restatements collapsed to the most recently filed value.';

-- ---------------------------------------------------------------- annual metrics
-- One row per company, fiscal year and friendly metric name. This is the table
-- the generated SQL should target for numeric questions.

CREATE OR REPLACE VIEW v_annual_metrics AS
SELECT DISTINCT ON (f.cik, f.fiscal_year, m.metric)
       c.ticker,
       c.name          AS company,
       f.cik,
       f.fiscal_year,
       m.metric,
       f.unit,
       f.value,
       f.period_end
FROM   v_facts_latest f
JOIN   companies  c ON c.cik      = f.cik
JOIN   metric_map m ON m.taxonomy = f.taxonomy
                   AND m.concept  = f.concept
                   AND m.unit     = f.unit
WHERE  f.form          = '10-K'
  AND  f.fiscal_period = 'FY'
ORDER  BY f.cik, f.fiscal_year, m.metric,
          m.priority ASC, f.filed_date DESC NULLS LAST;

COMMENT ON VIEW v_annual_metrics IS
    'Annual 10-K values by friendly metric name. Exactly one row per '
    '(cik, fiscal_year, metric). Columns: ticker, company, cik, fiscal_year, '
    'metric, unit, value, period_end.';

-- ---------------------------------------------------------------- text surface

CREATE OR REPLACE VIEW v_chunks AS
SELECT ch.id,
       ch.cik,
       c.ticker,
       c.name        AS company,
       ch.accession,
       ch.section,
       ch.fiscal_year,
       ch.chunk_index,
       ch.token_count,
       ch.content
FROM   chunks ch
JOIN   companies c ON c.cik = ch.cik;

COMMENT ON VIEW v_chunks IS
    'Narrative chunks with company identity joined on. Retrieval filters here; '
    'the vector search itself runs against chunks.embedding.';

-- ---------------------------------------------------------------- coverage
-- Used by the ingestion report and by the data-health notebook. Answers
-- "what do I actually have?" without a hand-written query each time.

CREATE OR REPLACE VIEW v_coverage AS
SELECT c.cik,
       c.ticker,
       c.name AS company,
       (SELECT count(*)            FROM filings  f WHERE f.cik = c.cik AND f.form = '10-K') AS filings_10k,
       (SELECT count(DISTINCT m.metric)
          FROM v_annual_metrics m WHERE m.cik = c.cik)                                      AS metrics_available,
       (SELECT min(m.fiscal_year)  FROM v_annual_metrics m WHERE m.cik = c.cik)             AS first_year,
       (SELECT max(m.fiscal_year)  FROM v_annual_metrics m WHERE m.cik = c.cik)             AS last_year,
       (SELECT count(*)            FROM chunks   ch WHERE ch.cik = c.cik AND ch.section = 'item1a') AS chunks_item1a,
       (SELECT count(*)            FROM chunks   ch WHERE ch.cik = c.cik AND ch.section = 'item7')  AS chunks_item7
FROM   companies c
ORDER  BY c.ticker NULLS LAST, c.cik;

COMMENT ON VIEW v_coverage IS
    'Per-company ingestion coverage: filings, metrics, year range, chunk counts.';
