-- 001_extensions.sql
-- Requires the pgvector extension to be available in the server.
-- The docker-compose service uses the pgvector/pgvector image, which ships it.
-- Run order: 001 -> 002 -> 003 -> 004 -> 005
--
-- This file is separated from the rest of the schema on purpose: everything in
-- 002/004/005 is plain PostgreSQL and can be validated against a stock server
-- with no extensions, which is how the schema tests run in CI.

CREATE EXTENSION IF NOT EXISTS vector;
