-- 003_embeddings.sql
-- Requires 001_extensions.sql (pgvector).
--
-- Dimension note. 768 matches BAAI/bge-base-en-v1.5. If you change
-- CHARTGEN_EMBED_MODEL to a model with a different width, change it here too;
-- pgvector fixes the dimension in the column type. `make db-check` compares the
-- column's dimension against the configured model and fails loudly on a mismatch,
-- which is the failure this comment exists to prevent: a silent dimension
-- mismatch surfaces much later as nonsense retrieval rather than as an error.

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS embedding vector(768);

-- Cosine distance (<=>) is the operator bge is trained for, and the embeddings
-- are L2-normalized at write time, so cosine and inner product rank identically.
-- m=16 / ef_construction=64 are pgvector's defaults and are the right starting
-- point at this corpus size; raise ef_construction before m if recall is short.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

COMMENT ON COLUMN chunks.embedding IS
    'L2-normalized bge-base-en-v1.5 embedding, 768 dimensions. Query with <=>.';
