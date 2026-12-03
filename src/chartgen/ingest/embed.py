"""Text embedding for the retrieval corpus and for queries.

Separate from ``chartgen.router.features`` on purpose. That module extracts
features from *questions* for classification and offers a layer sweep; this one
embeds *passages and queries* for retrieval and must be identical on both sides.
Sharing one class would mean one config controlling both, and a layer sweep on
the router would silently change how the corpus was embedded.

bge-base-en-v1.5 specifics, from the model card:

* CLS pooling, not mean pooling
* L2-normalise, so cosine and inner product rank identically
* 512-token limit, which is why chunking targets 512
* the retrieval instruction is **not** required for v1.5 and costs only a slight
  drop when omitted. It is therefore off by default and exposed as a setting to
  be measured rather than assumed. Passages never take an instruction, only
  queries, and applying it to both would be worse than applying it to neither.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from chartgen.compat import from_pretrained as compat_from_pretrained

#: From the bge model card. Applied to queries only, and only when enabled.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@runtime_checkable
class TextEmbedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


@dataclass
class BgeEmbedder:
    model_name: str = "BAAI/bge-base-en-v1.5"
    device: str = "cpu"
    batch_size: int = 32
    max_length: int = 512
    normalize: bool = True
    use_query_instruction: bool = False
    _model: object | None = field(default=None, repr=False, compare=False)
    _tokenizer: object | None = field(default=None, repr=False, compare=False)
    _dim: int | None = field(default=None, repr=False, compare=False)

    @property
    def name(self) -> str:
        return f"bge:{self.model_name}"

    @property
    def dim(self) -> int:
        self._load()
        return int(self._dim)

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "BgeEmbedder needs the models extra: pip install -e '.[models]'"
            ) from exc
        tok = AutoTokenizer.from_pretrained(self.model_name)
        tok.padding_side = "right"  # CLS pooling reads position 0
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        model = compat_from_pretrained(AutoModel, self.model_name, dtype=dtype)
        model.eval().to(self.device)
        for p in model.parameters():
            p.requires_grad_(False)
        self._tokenizer, self._model = tok, model
        self._dim = int(model.config.hidden_size)

    def _encode(self, texts: list[str]) -> np.ndarray:
        import torch

        self._load()
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            enc = self._tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                res = self._model(**enc)
            # CLS token, per the model card.
            pooled = res.last_hidden_state[:, 0, :].to(torch.float32).cpu().numpy()
            out[start : start + len(batch)] = pooled
        if self.normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            out = out / norms
        return out

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        prepared = (
            BGE_QUERY_INSTRUCTION + text if self.use_query_instruction else text
        )
        return self._encode([prepared])[0]


@dataclass
class HashEmbedder:
    """Deterministic hashing embedder. No weights, no network.

    Used by the test suite and by ``make demo-offline`` so retrieval, the
    pgvector round-trip and the orchestrator are all exercisable without model
    weights. Retrieval quality is poor by design -- it has no semantics -- so it
    is never used for a reported number.
    """

    dim: int = 768
    normalize: bool = True

    @property
    def name(self) -> str:
        return f"hash:{self.dim}"

    def _vec(self, text: str) -> np.ndarray:
        import hashlib

        vec = np.zeros(self.dim, dtype=np.float32)
        words = text.lower().split()
        for n in (1, 2):
            for i in range(max(0, len(words) - n + 1)):
                gram = " ".join(words[i : i + n])
                digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                vec[idx] += 1.0 if digest[4] & 1 else -1.0
        if self.normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
        return vec

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def build_embedder(kind: str = "bge", **kwargs) -> TextEmbedder:
    kind = kind.lower()
    if kind in {"bge", "transformers"}:
        return BgeEmbedder(**kwargs)
    if kind in {"hash", "stub"}:
        return HashEmbedder(**kwargs)
    raise ValueError(f"unknown embedder {kind!r}; expected bge|hash")
