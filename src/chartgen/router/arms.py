"""The router arms being compared.

Four arms, same interface, so the evaluation harness treats them identically and
differences in the results table are differences in the approach rather than in
the measurement:

``TfidfArm``        TF-IDF + logistic regression. No weights, no GPU.
``FeatureHeadArm``  frozen features + the trained linear head. Decoder or encoder.
``PromptedArm``     the decoder prompted zero-shot. No training.
``OracleArm``       routes on the gold label. Not a method; the ablation's ceiling.

Why TfidfArm is here
--------------------
It is not padding. It is the control that decides whether the rest of the
experiment means anything. If TF-IDF already scores near ceiling on the
contrastive subset, the routing task is solvable by keyword matching and no
finding about decoder representations survives. Reporting "the decoder head hits
94%" without this number next to it would be the single easiest way to draw a
confident wrong conclusion from this project, so the cheap arm runs first and its
score is reported alongside every other arm.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from chartgen.router.datagen import Example
from chartgen.router.features import FeatureExtractor, select_layers
from chartgen.router.head import HeadConfig, LinearHead
from chartgen.router.labels import LABEL_NAMES, LABEL_ORDER, NUM_LABELS, RouteLabel


def labels_to_indices(examples: list[Example]) -> np.ndarray:
    return np.array([RouteLabel(e.label).index for e in examples], dtype=np.int64)


@runtime_checkable
class RouterArm(Protocol):
    name: str
    needs_training: bool

    def fit(self, train: list[Example], dev: list[Example] | None = None) -> dict[str, Any]: ...
    def predict_proba(self, questions: list[str]) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# TF-IDF control
# ---------------------------------------------------------------------------


@dataclass
class TfidfConfig:
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    sublinear_tf: bool = True
    #: Inverse regularisation strength for the logistic model.
    C: float = 1.0
    max_iter: int = 2000
    #: Character n-grams catch morphology the word model misses. Off by default
    #: so the control stays a plain bag of words.
    analyzer: str = "word"
    seed: int = 0


class TfidfArm:
    needs_training = True

    def __init__(self, config: TfidfConfig | None = None):
        self.config = config or TfidfConfig()
        self._pipeline = None

    @property
    def name(self) -> str:
        return f"tfidf:{self.config.analyzer}:ng{self.config.ngram_range[0]}-{self.config.ngram_range[1]}"

    def fit(self, train: list[Example], dev: list[Example] | None = None) -> dict[str, Any]:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        cfg = self.config
        started = time.perf_counter()
        self._pipeline = make_pipeline(
            TfidfVectorizer(
                ngram_range=cfg.ngram_range,
                min_df=cfg.min_df,
                sublinear_tf=cfg.sublinear_tf,
                analyzer=cfg.analyzer,
                lowercase=True,
            ),
            LogisticRegression(
                C=cfg.C, max_iter=cfg.max_iter, random_state=cfg.seed
            ),
        )
        self._pipeline.fit([e.question for e in train], labels_to_indices(train))
        elapsed = time.perf_counter() - started

        hist: dict[str, Any] = {
            "arm": self.name,
            "backend": "sklearn",
            "n_train": len(train),
            "fit_seconds": elapsed,
            "vocab_size": len(self._pipeline[0].vocabulary_),
            "config": vars(cfg),
        }
        if dev:
            probs = self.predict_proba([e.question for e in dev])
            pred = probs.argmax(axis=1)
            hist["dev_acc"] = float(np.mean(pred == labels_to_indices(dev)))
        return hist

    def predict_proba(self, questions: list[str]) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("TfidfArm is not fitted")
        probs = self._pipeline.predict_proba(questions)
        # sklearn orders columns by the classes it saw. If a class is absent from
        # training, reindex into canonical LABEL_ORDER rather than returning a
        # silently misaligned matrix.
        classes = list(self._pipeline[-1].classes_)
        if classes == list(range(NUM_LABELS)):
            return probs
        out = np.zeros((len(questions), NUM_LABELS))
        for col, cls in enumerate(classes):
            out[:, int(cls)] = probs[:, col]
        return out

    def top_features(self, k: int = 12) -> dict[str, list[tuple[str, float]]]:
        """Highest-weight n-grams per class.

        Diagnostic, not decoration: if the top features for HYBRID are
        conjunctions, or for NUMERIC are metric names, the dataset is leaking the
        label through vocabulary and the templates need another pass.
        """
        if self._pipeline is None:
            raise RuntimeError("TfidfArm is not fitted")
        vocab = self._pipeline[0].get_feature_names_out()
        coefs = self._pipeline[-1].coef_
        out: dict[str, list[tuple[str, float]]] = {}
        for i, cls in enumerate(self._pipeline[-1].classes_):
            order = np.argsort(coefs[i])[::-1][:k]
            out[LABEL_NAMES[int(cls)]] = [
                (str(vocab[j]), round(float(coefs[i][j]), 4)) for j in order
            ]
        return out


# ---------------------------------------------------------------------------
# Frozen features + trained head
# ---------------------------------------------------------------------------


@dataclass
class FeatureBank:
    """Cached features for a fixed list of questions.

    Holds every layer so the sweep slices instead of re-running the model. The
    question list is kept alongside so a stale bank cannot be silently paired
    with a different dataset.
    """

    questions: list[str]
    all_layers: np.ndarray  # (n_layers+1, n, dim)
    extractor_name: str

    def __post_init__(self) -> None:
        if self.all_layers.ndim != 3:
            raise ValueError(f"expected 3-D features, got {self.all_layers.shape}")
        if self.all_layers.shape[1] != len(self.questions):
            raise ValueError(
                f"feature bank has {self.all_layers.shape[1]} rows but "
                f"{len(self.questions)} questions"
            )

    @property
    def n_entries(self) -> int:
        return int(self.all_layers.shape[0])

    def layer(self, spec) -> np.ndarray:
        return select_layers(self.all_layers, spec)

    def subset(self, questions: list[str]) -> np.ndarray:
        """Rows for ``questions``, in the order given.

        Raises on an unknown question rather than returning zeros, because a
        missing feature row means the bank and the dataset have drifted apart.
        """
        index = {q: i for i, q in enumerate(self.questions)}
        try:
            rows = [index[q] for q in questions]
        except KeyError as exc:
            raise KeyError(
                f"question not in feature bank: {exc.args[0]!r}. The bank was built "
                f"for a different dataset or seed."
            ) from None
        return self.all_layers[:, rows, :]


@dataclass
class FeatureHeadConfig:
    layer: Any = -1
    head: HeadConfig = field(default_factory=HeadConfig)


class FeatureHeadArm:
    """Frozen features into the trained linear head.

    Either holds an extractor and computes features itself, or is handed a
    prebuilt ``FeatureBank``. The sweep always uses the bank.
    """

    needs_training = True

    def __init__(
        self,
        extractor: FeatureExtractor | None = None,
        config: FeatureHeadConfig | None = None,
        bank: FeatureBank | None = None,
        label: str | None = None,
    ):
        if extractor is None and bank is None:
            raise ValueError("FeatureHeadArm needs either an extractor or a bank")
        self.extractor = extractor
        self.bank = bank
        self.config = config or FeatureHeadConfig()
        self.head = LinearHead(self.config.head)
        self._label = label

    @property
    def name(self) -> str:
        if self._label:
            return self._label
        base = self.bank.extractor_name if self.bank else self.extractor.name
        return f"head[{base}|L{self.config.layer}]"

    def _features(self, questions: list[str]) -> np.ndarray:
        if self.bank is not None:
            return select_layers(self.bank.subset(questions), self.config.layer)
        extractor = self.extractor
        if hasattr(extractor, "encode_all_layers"):
            return select_layers(extractor.encode_all_layers(questions), self.config.layer)
        return extractor.encode(questions)

    def fit(self, train: list[Example], dev: list[Example] | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        X = self._features([e.question for e in train])
        y = labels_to_indices(train)
        X_dev = y_dev = None
        if dev:
            X_dev = self._features([e.question for e in dev])
            y_dev = labels_to_indices(dev)
        feature_seconds = time.perf_counter() - started

        fit_started = time.perf_counter()
        hist = self.head.fit(X, y, X_dev, y_dev)
        hist.update(
            arm=self.name,
            feature_seconds=feature_seconds,
            fit_seconds=time.perf_counter() - fit_started,
            layer=str(self.config.layer),
        )
        return hist

    def predict_proba(self, questions: list[str]) -> np.ndarray:
        return self.head.predict_proba(self._features(questions))


# ---------------------------------------------------------------------------
# Prompted, zero-shot
# ---------------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT = """You classify a question about SEC 10-K filings into exactly one route.

numeric  - answerable from reported financial figures alone
textual  - answerable from the narrative sections (Risk Factors, MD&A) alone
hybrid   - needs both the figures and the narrative; neither alone is an answer

Decide by what evidence answers the question, not by which words it contains.
A question that mentions a narrative subject is still numeric if a figure answers
it. A question that mentions a financial metric is still textual if the answer is
prose.

Reply with one word: numeric, textual, or hybrid."""


@dataclass
class PromptedConfig:
    #: Few-shot examples are drawn from the training set when > 0. Zero is the
    #: baseline reported in the comparison.
    n_shots: int = 0
    shot_seed: int = 0
    temperature: float = 0.0


class PromptedArm:
    """The decoder asked to classify directly.

    Takes a ``generate_fn`` rather than a model so the arm is testable with a
    deterministic stub and so swapping transformers for Ollama changes nothing
    here. Probabilities are one-hot: a text-generating model gives a decision,
    not a distribution, which is exactly why this arm cannot support a confidence
    threshold and why its calibration error is reported as the degenerate case it
    is rather than quietly omitted.
    """

    needs_training = False

    def __init__(
        self,
        generate_fn: Callable[[str, str], str],
        config: PromptedConfig | None = None,
        name: str = "prompted",
    ):
        self.generate_fn = generate_fn
        self.config = config or PromptedConfig()
        self._name = name
        self._shots: list[Example] = []
        self.parse_failures = 0

    @property
    def name(self) -> str:
        return f"{self._name}:{self.config.n_shots}shot"

    def fit(self, train: list[Example], dev: list[Example] | None = None) -> dict[str, Any]:
        """No training. Only selects few-shot exemplars when configured."""
        import random

        if self.config.n_shots > 0 and train:
            rng = random.Random(self.config.shot_seed)
            by_label: dict[str, list[Example]] = {}
            for ex in train:
                by_label.setdefault(ex.label, []).append(ex)
            shots: list[Example] = []
            per = max(1, self.config.n_shots // max(1, len(by_label)))
            for label in sorted(by_label):
                pool = by_label[label][:]
                rng.shuffle(pool)
                shots.extend(pool[:per])
            rng.shuffle(shots)
            self._shots = shots[: self.config.n_shots]
        return {
            "arm": self.name,
            "trained": False,
            "n_shots": len(self._shots),
            "note": "zero-shot baseline; no parameters are fitted",
        }

    def _user_prompt(self, question: str) -> str:
        parts = []
        for shot in self._shots:
            parts.append(f"Question: {shot.question}\nRoute: {shot.label}")
        parts.append(f"Question: {question}\nRoute:")
        return "\n\n".join(parts)

    def predict_proba(self, questions: list[str]) -> np.ndarray:
        out = np.zeros((len(questions), NUM_LABELS))
        for i, q in enumerate(questions):
            raw = self.generate_fn(ROUTER_SYSTEM_PROMPT, self._user_prompt(q))
            label = parse_route(raw)
            if label is None:
                self.parse_failures += 1
                # An unparseable reply is a real failure mode of this arm, so it
                # is recorded as a uniform distribution rather than retried or
                # defaulted to a class, which would flatter the arm.
                out[i, :] = 1.0 / NUM_LABELS
            else:
                out[i, label.index] = 1.0
        return out


_ROUTE_RE = re.compile(r"\b(numeric|textual|hybrid)\b", re.IGNORECASE)


def parse_route(raw: str) -> RouteLabel | None:
    """Pull a route out of free text.

    Takes the first match, so "numeric, because..." parses. Returns None when the
    reply contains no route word; the caller decides what that means rather than
    this function guessing a default.
    """
    if not raw:
        return None
    match = _ROUTE_RE.search(raw)
    if not match:
        return None
    return RouteLabel(match.group(1).lower())


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------


class OracleArm:
    """Returns the gold label. The ablation's upper bound.

    Its purpose is to separate routing error from specialist error: if the full
    system scores well below the oracle, routing is the bottleneck; if they are
    close, the specialists are. Without this row, a disappointing end-to-end
    number has no diagnosis.
    """

    needs_training = False
    name = "oracle"

    def __init__(self, truth: dict[str, str] | None = None):
        self._truth: dict[str, str] = dict(truth or {})

    def fit(self, train: list[Example], dev: list[Example] | None = None) -> dict[str, Any]:
        for ex in list(train) + list(dev or []):
            self._truth[ex.question] = ex.label
        return {"arm": self.name, "trained": False, "n_known": len(self._truth)}

    def learn(self, examples: list[Example]) -> None:
        for ex in examples:
            self._truth[ex.question] = ex.label

    def predict_proba(self, questions: list[str]) -> np.ndarray:
        out = np.zeros((len(questions), NUM_LABELS))
        for i, q in enumerate(questions):
            label = self._truth.get(q)
            if label is None:
                raise KeyError(
                    f"oracle has no gold label for {q!r}; call learn() with the "
                    f"evaluation set first"
                )
            out[i, RouteLabel(label).index] = 1.0
        return out


def build_arm(kind: str, **kwargs) -> RouterArm:
    kind = kind.lower()
    if kind == "tfidf":
        return TfidfArm(TfidfConfig(**kwargs))
    if kind in {"decoder", "encoder", "hashed", "head"}:
        return FeatureHeadArm(**kwargs)
    if kind == "prompted":
        return PromptedArm(**kwargs)
    if kind == "oracle":
        return OracleArm(**kwargs)
    raise ValueError(f"unknown arm {kind!r}")


__all__ = [
    "FeatureBank", "FeatureHeadArm", "FeatureHeadConfig", "OracleArm",
    "PromptedArm", "PromptedConfig", "ROUTER_SYSTEM_PROMPT", "RouterArm",
    "TfidfArm", "TfidfConfig", "build_arm", "labels_to_indices", "parse_route",
    "LABEL_ORDER",
]
