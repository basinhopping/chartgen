"""Turning a question into a feature vector.

Three extractors, one interface, so the arms in ``chartgen.router.arms`` differ
only in which extractor they hold:

``DecoderFeatures``   frozen hidden states from a causal LM (the centrepiece)
``EncoderFeatures``   frozen embeddings from a bidirectional encoder (the control)
``HashedFeatures``    deterministic hashing, no weights (the offline stand-in)

The one design decision worth defending
---------------------------------------
``DecoderFeatures.encode_all_layers`` returns every layer from a single forward
pass, shaped ``(n_layers + 1, n_texts, hidden)``. The layer sweep then slices
that array instead of re-running the model once per layer. For Qwen2.5-1.5B over
600 questions that is 29 layers for the price of one pass, about 110 MB in
float32, and it turns the layer sweep from the most expensive experiment in the
project into the cheapest. Everything downstream -- standardiser, head, metrics,
calibration -- reads from the cache, so a full sweep over layers x training-set
sizes x seeds costs one GPU pass in total.

Padding, which is where this silently goes wrong
------------------------------------------------
A causal LM's sentence representation is conventionally the hidden state of the
*last real token*. With right padding that is not index -1, it is
``attention_mask.sum(1) - 1``. Taking index -1 under right padding reads a pad
position and yields a representation of the padding, which does not error, does
not produce NaNs, and quietly costs most of the accuracy. This module therefore
forces right padding and gathers by mask, and asserts the padding side rather
than trusting the tokenizer default.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from chartgen.compat import from_pretrained as compat_from_pretrained

#: Which layer(s) to read.
#:   int        -> index into hidden_states; -1 is the final layer, 0 the embeddings
#:   "mean"     -> mean over all transformer layers (excludes the embedding output)
#:   list[int]  -> mean over exactly those indices
LayerSpec = int | str | list[int]

POOLINGS = ("last", "mean", "max", "cls")


@runtime_checkable
class FeatureExtractor(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return ``(len(texts), dim)`` float32 features."""
        ...


# ---------------------------------------------------------------------------
# Pooling, shared by both model-backed extractors
# ---------------------------------------------------------------------------


def pool_hidden(
    hidden: np.ndarray,
    attention_mask: np.ndarray,
    pooling: str,
) -> np.ndarray:
    """Pool ``(batch, seq, dim)`` down to ``(batch, dim)`` honouring the mask.

    ``hidden`` and ``attention_mask`` are numpy so this is testable without
    torch, which is the point: pooling is the step most likely to be subtly wrong
    and it should be checkable on a laptop.
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be (batch, seq, dim), got {hidden.shape}")
    if attention_mask.shape != hidden.shape[:2]:
        raise ValueError(
            f"mask shape {attention_mask.shape} does not match hidden {hidden.shape[:2]}"
        )

    mask = attention_mask.astype(bool)
    if not mask.any(axis=1).all():
        raise ValueError("every sequence must have at least one unmasked token")

    if pooling == "cls":
        # Encoders put the sentence representation at position 0. Only valid
        # under right padding, which is asserted by the callers.
        return hidden[:, 0, :]

    if pooling == "last":
        # Index of the final real token per row. Under right padding this is
        # count-1; under left padding it would be seq-1, which is why the
        # extractors force right padding instead of inferring it.
        last_idx = attention_mask.sum(axis=1).astype(int) - 1
        return hidden[np.arange(hidden.shape[0]), last_idx, :]

    m = mask[:, :, None]
    if pooling == "mean":
        counts = mask.sum(axis=1, keepdims=True).astype(hidden.dtype)
        return (hidden * m).sum(axis=1) / counts
    # max
    neg_inf = np.finfo(hidden.dtype).min if hidden.dtype.kind == "f" else -np.inf
    return np.where(m, hidden, neg_inf).max(axis=1)


def select_layers(all_layers: np.ndarray, layer: LayerSpec) -> np.ndarray:
    """Slice ``(n_layers+1, n, dim)`` down to ``(n, dim)`` per ``layer``."""
    if all_layers.ndim != 3:
        raise ValueError(f"expected (n_layers+1, n, dim), got {all_layers.shape}")
    n_entries = all_layers.shape[0]

    if isinstance(layer, str):
        if layer != "mean":
            raise ValueError(f"string layer spec must be 'mean', got {layer!r}")
        # Index 0 is the embedding output, not a transformer layer; averaging it
        # in would mix an un-contextualised representation into the mean.
        return all_layers[1:].mean(axis=0)
    def check(i: int) -> int:
        # Negative indices wrap, which is idiomatic and is how -1 means "final
        # layer" across models of different depth. Out-of-range POSITIVE indices
        # must raise rather than wrap: asking a 12-layer encoder for layer 28
        # would otherwise resolve to 28 % 13 == 2 and silently compare the
        # decoder's final layer against the encoder's second, both labelled 28.
        if i < -n_entries or i >= n_entries:
            raise IndexError(
                f"layer {i} is out of range for a model with {n_entries} "
                f"hidden_states entries ({n_entries - 1} transformer layers). "
                f"Absolute layer indices are not comparable across models of "
                f"different depth; use -1 for the final layer or 'mean'."
            )
        return i

    if isinstance(layer, list):
        if not layer:
            raise ValueError("layer list must not be empty")
        return all_layers[[check(i) for i in layer]].mean(axis=0)
    return all_layers[check(int(layer))]


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


@dataclass
class DecoderFeatureConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B"
    layer: LayerSpec = -1
    pooling: str = "last"
    batch_size: int = 16
    max_length: int = 128
    device: str = "cpu"
    #: bfloat16 roughly halves memory and is numerically fine for frozen
    #: features. Forced to float32 on CPU, where bf16 matmuls are slow.
    dtype: str = "auto"
    #: L2-normalise the pooled vector. Off by default for the decoder: the
    #: magnitude of a hidden state carries information the head can use, and the
    #: standardiser in the head handles scale.
    normalize: bool = False
    trust_remote_code: bool = False


class DecoderFeatures:
    """Frozen hidden states from a causal LM.

    The model is never trained here. ``encode_all_layers`` is the method the
    sweep uses; ``encode`` is the single-layer convenience wrapper that satisfies
    the ``FeatureExtractor`` protocol.
    """

    def __init__(self, config: DecoderFeatureConfig | None = None):
        self.config = config or DecoderFeatureConfig()
        self._model = None
        self._tokenizer = None
        self._dim: int | None = None
        self._n_layers: int | None = None

    # ------------------------------------------------------------- loading
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - runs on the node
            raise ImportError(
                "DecoderFeatures needs the models extra: pip install -e '.[models]'"
            ) from exc

        cfg = self.config
        tok = AutoTokenizer.from_pretrained(
            cfg.model_name, trust_remote_code=cfg.trust_remote_code
        )
        # Many causal LMs ship no pad token. Reusing EOS is safe because the
        # attention mask excludes pads and we never read a pad position.
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        # Right padding, asserted rather than assumed: see the module docstring.
        tok.padding_side = "right"

        if cfg.dtype == "auto":
            torch_dtype = torch.bfloat16 if cfg.device.startswith("cuda") else torch.float32
        else:
            torch_dtype = getattr(torch, cfg.dtype)

        # AutoModel, not AutoModelForCausalLM: the LM head is dead weight here
        # and skipping it saves the vocabulary-sized output projection.
        # from_pretrained via compat: transformers 5.x renamed torch_dtype to
        # dtype, and passing the wrong one either raises or is silently ignored.
        model = compat_from_pretrained(
            AutoModel,
            cfg.model_name,
            dtype=torch_dtype,
            trust_remote_code=cfg.trust_remote_code,
        )
        model.eval()
        model.to(cfg.device)
        for p in model.parameters():
            p.requires_grad_(False)

        self._tokenizer = tok
        self._model = model
        self._dim = int(model.config.hidden_size)
        self._n_layers = int(model.config.num_hidden_layers)

    # ------------------------------------------------------------ properties
    @property
    def name(self) -> str:
        layer = self.config.layer
        tag = layer if isinstance(layer, (str, int)) else "+".join(map(str, layer))
        # NOTE: this L{tag} is misleading and is kept deliberately.
        #
        # The bank built from this extractor holds EVERY layer -- encode_all_layers
        # returns (n_layers+1, n_questions, hidden) from one forward pass, and the
        # head slices whichever layer it wants. So a name reading "L-1" sits on a
        # bank containing all 29, which looks like a contradiction in the logs.
        #
        # It is not renamed to something honest like "Lall" because this string
        # IS the feature-cache key. Changing it invalidates every cached bank and
        # costs a full forward pass per (arm, pooling) combination -- real GPU
        # time on a shared node -- to fix a log line. The confusion is cheaper
        # than the recompute, so it is documented instead.
        #
        # The upside of the current key is correctness: because the layer tag
        # never varies for a given config, a layer sweep correctly shares ONE
        # bank across all its layers (test_layer_sweep_reuses_one_feature_bank).
        return f"decoder:{self.config.model_name}:L{tag}:{self.config.pooling}"

    @property
    def dim(self) -> int:
        self._load()
        return int(self._dim)

    @property
    def n_layers(self) -> int:
        self._load()
        return int(self._n_layers)

    @property
    def n_hidden_entries(self) -> int:
        """``num_hidden_layers + 1``: transformers prepends the embedding output."""
        return self.n_layers + 1

    # -------------------------------------------------------------- encoding
    def encode_all_layers(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Pool every layer in one pass. Returns ``(n_layers+1, n_texts, dim)``.

        This is the method that makes the layer sweep cheap. Call it once, cache
        the result, then slice with ``select_layers``.
        """
        import torch

        self._load()
        cfg = self.config
        assert self._tokenizer.padding_side == "right", "right padding is required"

        n_entries = self.n_hidden_entries
        out = np.empty((n_entries, len(texts), self.dim), dtype=np.float32)

        for start in range(0, len(texts), cfg.batch_size):
            batch = texts[start : start + cfg.batch_size]
            enc = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            ).to(cfg.device)

            with torch.no_grad():
                res = self._model(**enc, output_hidden_states=True)

            mask = enc["attention_mask"].detach().cpu().numpy()
            for li in range(n_entries):
                # float32 before numpy: bfloat16 has no numpy equivalent.
                h = res.hidden_states[li].detach().to(torch.float32).cpu().numpy()
                pooled = pool_hidden(h, mask, cfg.pooling)
                if cfg.normalize:
                    pooled = _l2(pooled)
                out[li, start : start + len(batch), :] = pooled

            if show_progress:
                print(f"  decoder features {start + len(batch)}/{len(texts)}", flush=True)
            del res
        return out

    def encode(self, texts: list[str]) -> np.ndarray:
        return select_layers(self.encode_all_layers(texts), self.config.layer)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


@dataclass
class EncoderFeatureConfig:
    model_name: str = "BAAI/bge-base-en-v1.5"
    #: bge is trained with CLS pooling; changing this without a reason degrades it.
    pooling: str = "cls"
    layer: LayerSpec = -1
    batch_size: int = 32
    max_length: int = 512
    device: str = "cpu"
    #: bge expects L2-normalised embeddings. On by default, unlike the decoder.
    normalize: bool = True
    #: bge-*-v1.5 does not require the retrieval instruction; the model card
    #: reports only a slight drop without it. Left empty, and swept rather than
    #: assumed. Passages never take an instruction.
    query_instruction: str = ""


class EncoderFeatures:
    """Frozen embeddings from a bidirectional encoder. The control arm."""

    def __init__(self, config: EncoderFeatureConfig | None = None):
        self.config = config or EncoderFeatureConfig()
        self._model = None
        self._tokenizer = None
        self._dim: int | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "EncoderFeatures needs the models extra: pip install -e '.[models]'"
            ) from exc

        cfg = self.config
        tok = AutoTokenizer.from_pretrained(cfg.model_name)
        tok.padding_side = "right"
        dtype = torch.float32 if cfg.device == "cpu" else torch.float16
        model = compat_from_pretrained(AutoModel, cfg.model_name, dtype=dtype)
        model.eval()
        model.to(cfg.device)
        for p in model.parameters():
            p.requires_grad_(False)
        self._tokenizer = tok
        self._model = model
        self._dim = int(model.config.hidden_size)

    @property
    def name(self) -> str:
        return f"encoder:{self.config.model_name}:{self.config.pooling}"

    @property
    def dim(self) -> int:
        self._load()
        return int(self._dim)

    def encode_all_layers(self, texts: list[str]) -> np.ndarray:
        import torch

        self._load()
        cfg = self.config
        prepared = [cfg.query_instruction + t for t in texts] if cfg.query_instruction else texts
        n_entries = int(self._model.config.num_hidden_layers) + 1
        out = np.empty((n_entries, len(texts), self.dim), dtype=np.float32)

        for start in range(0, len(prepared), cfg.batch_size):
            batch = prepared[start : start + cfg.batch_size]
            enc = self._tokenizer(
                batch, padding=True, truncation=True,
                max_length=cfg.max_length, return_tensors="pt",
            ).to(cfg.device)
            with torch.no_grad():
                res = self._model(**enc, output_hidden_states=True)
            mask = enc["attention_mask"].detach().cpu().numpy()
            for li in range(n_entries):
                h = res.hidden_states[li].detach().to(torch.float32).cpu().numpy()
                pooled = pool_hidden(h, mask, cfg.pooling)
                if cfg.normalize:
                    pooled = _l2(pooled)
                out[li, start : start + len(batch), :] = pooled
            del res
        return out

    def encode(self, texts: list[str]) -> np.ndarray:
        return select_layers(self.encode_all_layers(texts), self.config.layer)


# ---------------------------------------------------------------------------
# Hashed features: no weights, no network
# ---------------------------------------------------------------------------


@dataclass
class HashedFeatureConfig:
    dim: int = 1536
    ngram_range: tuple[int, int] = (1, 2)
    seed: int = 0
    normalize: bool = True
    #: When set, emit this many entries so the shape matches a real decoder and
    #: the layer-sweep plumbing can be exercised without weights.
    n_layers: int = 0


class HashedFeatures:
    """Deterministic hashed character/word n-grams.

    Not a research arm: a stand-in with the same interface and the same output
    shape as ``DecoderFeatures``, so every downstream component -- cache,
    standardiser, head, calibration, sweep, results doc -- can be tested end to
    end on a machine with no GPU, no weights and no network. Its accuracy is not
    reported anywhere.
    """

    def __init__(self, config: HashedFeatureConfig | None = None):
        self.config = config or HashedFeatureConfig()

    @property
    def name(self) -> str:
        return f"hashed:d{self.config.dim}"

    @property
    def dim(self) -> int:
        return self.config.dim

    def _vector(self, text: str, salt: str = "") -> np.ndarray:
        cfg = self.config
        vec = np.zeros(cfg.dim, dtype=np.float32)
        words = text.lower().split()
        lo, hi = cfg.ngram_range
        for n in range(lo, hi + 1):
            for i in range(max(0, len(words) - n + 1)):
                gram = " ".join(words[i : i + n])
                digest = hashlib.blake2b(
                    f"{salt}|{cfg.seed}|{gram}".encode(), digest_size=8
                ).digest()
                idx = int.from_bytes(digest[:4], "little") % cfg.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[idx] += sign
        if cfg.normalize:
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts]).astype(np.float32)

    def encode_all_layers(self, texts: list[str]) -> np.ndarray:
        """Shape-compatible with ``DecoderFeatures.encode_all_layers``.

        Each pseudo-layer is salted differently so layers are distinguishable and
        the sweep machinery has something to actually choose between.
        """
        n = max(1, self.config.n_layers) + 1
        return np.stack(
            [np.vstack([self._vector(t, salt=f"L{li}") for t in texts]) for li in range(n)]
        ).astype(np.float32)


def _l2(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    norm[norm == 0] = 1.0
    return x / norm


def build_extractor(kind: str, **kwargs) -> FeatureExtractor:
    """Factory used by the config files and the sweep runner."""
    kind = kind.lower()
    if kind == "decoder":
        return DecoderFeatures(DecoderFeatureConfig(**kwargs))
    if kind == "encoder":
        return EncoderFeatures(EncoderFeatureConfig(**kwargs))
    if kind in {"hashed", "stub"}:
        return HashedFeatures(HashedFeatureConfig(**kwargs))
    raise ValueError(f"unknown extractor kind {kind!r}; expected decoder|encoder|hashed")
