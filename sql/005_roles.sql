-- 005_roles.sql
-- The role the SQL specialist connects as.
--
-- The generated SQL is written by a language model, so it is treated as hostile
-- input and constrained in three independent places:
--   1. this role, which holds SELECT and nothing else
--   2. default_transaction_read_only, so a write is refused by the server even
--      if a grant were ever added by mistake
--   3. statement_timeout, so a runaway join cannot hold the demo open
-- The Python-side validator in chartgen.db.safe_sql is a fourth layer, and the
-- only one an attacker could hope to talk their way past. Defence in depth here
-- is deliberate: a single regex blocklist is not a security boundary.
--
-- Usage (the migration runner supplies both):
--   psql -v ro_user=chartgen_ro -v ro_password=secret -f sql/005_roles.sql
-- Run bare and it falls back to the development defaults below.

\if :{?ro_user}
\else
  \set ro_user chartgen_ro
\endif

\if :{?ro_password}
\else
  \set ro_password chartgen_ro
\endif

-- Idempotent role creation. \gexec runs the generated statement only when the
-- role is absent, which plain CREATE ROLE cannot express.
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'ro_user', :'ro_password')
WHERE  NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'ro_user')
\gexec

-- Start from nothing, then grant only reads.
SELECT format('REVOKE ALL ON SCHEMA public FROM %I', :'ro_user') \gexec
SELECT format('REVOKE ALL ON ALL TABLES IN SCHEMA public FROM %I', :'ro_user') \gexec

SELECT format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), :'ro_user') \gexec
SELECT format('GRANT USAGE  ON SCHEMA public TO %I', :'ro_user') \gexec
SELECT format('GRANT SELECT ON ALL TABLES IN SCHEMA public TO %I', :'ro_user') \gexec

-- Tables and views created later are covered too, so re-running migrations does
-- not silently leave the specialist unable to read a new view.
SELECT format('ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO %I', :'ro_user') \gexec

-- Sequences stay unreadable: the specialist has no business reading them and
-- nextval() would be a write.
SELECT format('REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM %I', :'ro_user') \gexec

-- Server-enforced guardrails, independent of grants.
SELECT format('ALTER ROLE %I SET default_transaction_read_only = on', :'ro_user') \gexec
SELECT format('ALTER ROLE %I SET statement_timeout = ''15s''', :'ro_user') \gexec
SELECT format('ALTER ROLE %I SET idle_in_transaction_session_timeout = ''30s''', :'ro_user') \gexec
-- Keep the planner from choosing a parallel plan that pins several cores during
-- the demo; these queries are small and latency is being measured.
SELECT format('ALTER ROLE %I SET max_parallel_workers_per_gather = 0', :'ro_user') \gexec
