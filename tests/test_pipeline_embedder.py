"""The query embedder must be choosable independently of the LLM backend.

Retrieval is nearest-neighbour search. The chunks in the database were embedded
by one model, and the query has to be embedded by that same model or the search
compares vectors from two unrelated spaces. The result is not an error: it is a
confident ranking of the wrong passages, which reads exactly like retrieval
working.

``_build_pipeline`` originally derived the embedder from its ``offline`` flag,
which also selects the stub generation backend. That made two unrelated things
share one switch, so the sensible combination -- real embeddings with stubbed
generation, which is what a database smoke test wants -- was unreachable, and
asking a question with ``--offline`` against a bge-embedded corpus silently
searched with hash vectors.

The dimension check in ``db.engine.health_check`` cannot catch this, because the
hash stand-in is configured to the same 768 dimensions as bge. Nothing catches
it. Hence a test.
"""

from __future__ import annotations

import pytest

from chartgen.cli import _build_pipeline
from chartgen.config import Settings
from chartgen.ingest.embed import HashEmbedder


@pytest.fixture()
def settings():
    # llm_backend defaults to "stub", so from_settings needs no weights and the
    # offline flag can be exercised in both positions without a GPU.
    return Settings()


def _embedder_of(pipeline):
    return pipeline.retrieval_specialist.embedder


def test_hash_embedder_can_be_requested_with_a_real_backend(settings):
    """offline=False must not force bge; that is the combination that needs weights."""
    pipeline = _build_pipeline(settings, offline=False, embedder_kind="hash")
    assert isinstance(_embedder_of(pipeline), HashEmbedder)


def test_hash_embedder_still_the_default_when_offline(settings):
    """The historical behaviour of auto is preserved, so existing callers are safe."""
    for kind in (None, "auto"):
        pipeline = _build_pipeline(settings, offline=True, embedder_kind=kind)
        assert isinstance(_embedder_of(pipeline), HashEmbedder)


def test_unknown_embedder_is_rejected_loudly(settings):
    """A typo must not fall through to a default and mismatch the corpus."""
    with pytest.raises(ValueError) as excinfo:
        _build_pipeline(settings, offline=True, embedder_kind="bge-base")
    assert "bge|hash|auto" in str(excinfo.value)


def test_default_signature_is_unchanged(settings):
    """_build_pipeline(settings) alone must still work; the CLI relies on it."""
    pipeline = _build_pipeline(settings, offline=True)
    assert pipeline.retrieval_specialist is not None
    assert pipeline.sql_specialist is not None
    assert isinstance(_embedder_of(pipeline), HashEmbedder)


def test_ask_exposes_the_embedder_choice():
    """The flag has to reach the user, or the parameter is unreachable in practice."""
    from chartgen.cli import build_parser

    args = build_parser().parse_args(["ask", "a question", "--embedder", "bge"])
    assert args.embedder == "bge"
    # And auto remains the default so no existing invocation changes behaviour.
    assert build_parser().parse_args(["ask", "q"]).embedder == "auto"
