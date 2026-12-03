"""Persist a trained router arm, and load it back for the live demo.

The probe trains an adapter, measures it across a hundred seeds, and discards
each one. That is correct for an experiment: the quantity of interest is the
distribution over seeds, not any single fitted object. It is wrong for a demo,
which has to run the arm the results describe rather than a cheaper stand-in
that happens to be easy to construct. This module is the bridge between the
two, and it exists because ``FinetuneConfig.keep_adapter`` has been declared
since the trainer was written with nothing reading it.

The manifest records every setting that changes what the arm predicts, and the
loader refuses to build an arm when one is missing or disagrees. The failure
being guarded against is quiet rather than loud: an adapter loaded onto a
backbone that differs from the one it was trained on still returns a
well-formed probability vector over three classes, and that vector is
indistinguishable from a working router until someone checks the accuracy.

``n_layers`` is the sharpest case and the reason this is not three lines of
``save_pretrained``. Training may truncate the backbone to its first N
transformer blocks, and LoRA weight keys are named per layer, so loading an
adapter trained on 26 layers onto a full 28-layer model attaches it to a stack
it never saw. Depending on the key names that is either an error or a partial
load, and a partial load is the bad case.

Two checks follow from that, both cheap:

1. ``save_trained`` reloads what it just wrote, in a fresh object, and compares
   probabilities against the in-memory trainer before it returns. A save that
   cannot be read back the same way is not a save.
2. ``load_arm`` compares the manifest's label order against ``LABEL_NAMES``.
   ``labels.py`` warns that reordering invalidates every cached head; this is
   where that warning is enforced for heads on disk.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from chartgen.router.labels import LABEL_NAMES, NUM_LABELS

#: Bumped when the on-disk layout changes in a way an older loader would read
#: wrongly rather than fail on. A loader that does not recognise the version
#: refuses rather than guessing.
MANIFEST_VERSION = 1

MANIFEST_NAME = "manifest.json"
ADAPTER_DIR = "adapter"

#: Probabilities from a reload are compared against the trainer's own at this
#: tolerance. Not zero: the reload builds the backbone in a separate
#: ``from_pretrained`` call, and bf16 accumulation is not bit-reproducible
#: across two instantiations. Loose enough to pass on the same weights, far too
#: tight to pass on a differently assembled model, which is what it is for.
ROUNDTRIP_TOLERANCE = 5e-3


class SavedRouterError(RuntimeError):
    """Raised when a saved router cannot be written, read or trusted."""


@dataclass(frozen=True)
class RouterManifest:
    """Everything needed to rebuild the arm, plus provenance for the write-up.

    Split deliberately into two kinds of field. The first group changes what
    the arm predicts and the loader uses all of it. The second group is
    provenance: what the thing scored, when it was made, what it trained on.
    That group is never read back into the model, only printed, so a change
    there can never silently alter a prediction.
    """

    # -- reconstruction: every one of these is read by the loader ----------
    manifest_version: int
    model_name: str
    mode: str
    n_layers: int | None
    max_length: int
    dtype: str
    label_order: list[str]

    #: Relative directories of the adapters this arm averages, when it is an
    #: ensemble. One shared frozen backbone carries all of them, so N members
    #: cost N times 35 MB rather than N times 3 GB.
    members: list[str] | None = None

    # -- provenance: printed, never fed back into the model ---------------
    config_tag: str = ""
    lora_r: int | None = None
    lora_alpha: int | None = None
    lora_targets: list[str] | None = None
    lr: float | None = None
    epochs: int | None = None
    batch_size: int | None = None
    seed: int | None = None
    trained_on: str = ""
    n_train: int = 0
    metrics: dict[str, Any] | None = None
    created: str = ""
    host: str = ""
    note: str = ""

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        trained_on: str,
        n_train: int,
        metrics: dict[str, Any] | None = None,
        note: str = "",
    ) -> "RouterManifest":
        return cls(
            manifest_version=MANIFEST_VERSION,
            model_name=config.model_name,
            mode=config.mode,
            n_layers=config.n_layers,
            max_length=config.max_length,
            dtype=config.dtype,
            label_order=list(LABEL_NAMES),
            config_tag=config.tag(),
            lora_r=config.lora_r if config.mode == "lora" else None,
            lora_alpha=config.lora_alpha if config.mode == "lora" else None,
            lora_targets=(list(config.lora_targets)
                          if config.mode == "lora" else None),
            lr=config.lr,
            epochs=config.epochs,
            batch_size=config.batch_size,
            seed=config.seed,
            trained_on=trained_on,
            n_train=int(n_train),
            metrics=metrics or {},
            created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            host=platform.node(),
            note=note,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RouterManifest":
        version = raw.get("manifest_version")
        if version != MANIFEST_VERSION:
            raise SavedRouterError(
                f"manifest version {version!r} is not {MANIFEST_VERSION}; this "
                f"adapter was written by a different layout and the loader will "
                f"not guess at it"
            )
        required = ("model_name", "mode", "max_length", "dtype", "label_order")
        missing = [k for k in required if raw.get(k) in (None, "")]
        if missing:
            raise SavedRouterError(
                f"manifest is missing {missing}; every one of these changes "
                f"what the arm predicts, so none of them has a safe default"
            )
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def check_labels(self) -> None:
        if list(self.label_order) != list(LABEL_NAMES):
            raise SavedRouterError(
                f"saved label order {self.label_order} does not match the "
                f"current {list(LABEL_NAMES)}; logit column i no longer means "
                f"the same class, so every probability this head returns would "
                f"be mislabelled"
            )

    def describe(self) -> str:
        bits = [self.model_name, self.config_tag or self.mode]
        if self.n_layers is not None:
            bits.append(f"L{self.n_layers}")
        if self.trained_on:
            bits.append(f"train={self.trained_on}")
        return " ".join(bits)


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------
def save_trained(
    trainer: Any,
    directory: str | Path,
    *,
    config: Any,
    trained_on: str,
    n_train: int,
    metrics: dict[str, Any] | None = None,
    note: str = "",
    verify_on: Sequence[str] | None = None,
    load: Callable[..., "SavedFinetunedArm"] | None = None,
) -> RouterManifest:
    """Write a trained trainer's weights and manifest, then read them back.

    ``verify_on`` is a handful of questions used for the round-trip check. The
    default is a small fixed set covering all three classes, which is enough:
    the check is for a misassembled model, and a misassembled model is wrong
    everywhere rather than on hard cases only.

    Returns the manifest it wrote. Raises if the reload disagrees, leaving the
    directory in place for inspection rather than deleting the evidence.
    """
    if getattr(trainer, "model", None) is None:
        raise SavedRouterError("trainer has no model; call train first")

    directory = Path(directory)
    adapter = directory / ADAPTER_DIR
    adapter.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(str(adapter))
    tokenizer = getattr(trainer, "tokenizer", None)
    if tokenizer is None:
        raise SavedRouterError(
            "trainer has no tokenizer; the arm cannot tokenise at inference "
            "the way it did at training, and a different tokenisation is a "
            "different model"
        )
    tokenizer.save_pretrained(str(adapter))

    manifest = RouterManifest.from_config(
        config, trained_on=trained_on, n_train=n_train,
        metrics=metrics, note=note,
    )
    (directory / MANIFEST_NAME).write_text(manifest.to_json(), encoding="utf-8")

    questions = list(verify_on) if verify_on else list(VERIFY_QUESTIONS)
    reference = np.asarray(trainer.predict_proba(questions), dtype=float)
    loader = load or load_arm
    reloaded = loader(directory)
    check = verify_roundtrip(reference, reloaded, questions)
    if not check["ok"]:
        raise SavedRouterError(
            f"saved adapter does not reload to the same predictions: max "
            f"absolute difference {check['max_abs_diff']:.6f} over "
            f"{len(questions)} questions, tolerance {check['tolerance']}. The "
            f"files are left at {directory} for inspection. The usual cause is "
            f"a backbone assembled differently on load, n_layers first."
        )
    return manifest


#: Three questions, one per class, phrased the way the hand-written free half
#: is phrased. Fixed rather than sampled so the round-trip check is the same
#: check every time.
VERIFY_QUESTIONS: tuple[str, ...] = (
    "Looking at Apple's 2024 10-K, what was total revenue?",
    "Looking at Apple's 2024 10-K, what do they say about supply chain risk?",
    "Looking at Apple's 2024 10-K, how does the revenue trend line up with "
    "what management says drove it?",
)


def verify_roundtrip(
    reference: np.ndarray,
    arm: "SavedFinetunedArm",
    questions: Sequence[str],
    tolerance: float = ROUNDTRIP_TOLERANCE,
) -> dict[str, Any]:
    """Compare a reloaded arm against the probabilities it should reproduce."""
    got = np.asarray(arm.predict_proba(list(questions)), dtype=float)
    reference = np.asarray(reference, dtype=float)
    if got.shape != reference.shape:
        return {
            "ok": False, "tolerance": tolerance,
            "max_abs_diff": float("inf"),
            "reason": f"shape {got.shape} against reference {reference.shape}",
        }
    diff = float(np.max(np.abs(got - reference))) if got.size else 0.0
    same_argmax = bool(np.all(got.argmax(axis=1) == reference.argmax(axis=1)))
    return {
        "ok": diff <= tolerance and same_argmax,
        "tolerance": tolerance,
        "max_abs_diff": diff,
        "same_argmax": same_argmax,
        "n": len(questions),
    }


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
class SavedFinetunedArm:
    """A trained adapter read from disk, behind the ``RouterArm`` interface.

    ``needs_training`` is False and ``fit`` is a no-op, matching ``PromptedArm``
    and ``OracleArm``, so the pipeline and the sweep runner can hold any arm
    without asking what kind it is. The no-op returns a dict saying it did
    nothing, rather than an empty one, so a caller that logs fit history gets
    something honest in the record instead of silence that reads like a
    successful training run.
    """

    needs_training = False

    def __init__(
        self,
        manifest: RouterManifest,
        predict: Callable[[list[str]], np.ndarray],
        directory: Path | None = None,
        device: str = "cpu",
    ):
        self.manifest = manifest
        self._predict = predict
        self.directory = directory
        self.device = device

    @property
    def name(self) -> str:
        tag = self.manifest.config_tag or self.manifest.mode
        short = self.manifest.model_name.rsplit("/", 1)[-1]
        if self.manifest.members:
            return f"ensemble[{short}|{tag}|x{len(self.manifest.members)}]"
        return f"saved[{short}|{tag}]"

    def fit(self, train: Sequence[Any], dev: Sequence[Any] | None = None
            ) -> dict[str, Any]:
        return {
            "arm": self.name,
            "fit": "no-op",
            "reason": "weights were trained offline and loaded from disk",
            "source": str(self.directory) if self.directory else "",
            "n_train_ignored": len(train) if train else 0,
        }

    def predict_proba(self, questions: Sequence[str]) -> np.ndarray:
        questions = list(questions)
        if not questions:
            return np.empty((0, NUM_LABELS), dtype=float)
        probs = np.asarray(self._predict(questions), dtype=float)
        if probs.shape != (len(questions), NUM_LABELS):
            raise SavedRouterError(
                f"saved arm returned {probs.shape}, expected "
                f"{(len(questions), NUM_LABELS)}"
            )
        if not np.all(np.isfinite(probs)):
            raise SavedRouterError("saved arm returned non-finite probabilities")
        sums = probs.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return probs / sums


def read_manifest(directory: str | Path) -> RouterManifest:
    directory = Path(directory)
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise SavedRouterError(
            f"no {MANIFEST_NAME} in {directory}; train one with "
            f"scripts/train_demo_router.py"
        )
    manifest = RouterManifest.from_dict(json.loads(path.read_text()))
    manifest.check_labels()
    return manifest


def load_arm(
    directory: str | Path,
    device: str | None = None,
    build: Callable[..., tuple[Callable[[list[str]], np.ndarray], str]] | None = None,
) -> SavedFinetunedArm:
    """Rebuild the arm from a directory written by ``save_trained``.

    ``build`` is the seam the tests use. The default loads real weights; a test
    passes a stub and exercises the manifest handling, the shape and finiteness
    checks and the label-order guard without a GPU or a 3 GB download.
    """
    directory = Path(directory)
    manifest = read_manifest(directory)

    if manifest.members:
        missing = [m for m in manifest.members
                   if not (directory / m / ADAPTER_DIR).exists()]
        if missing:
            raise SavedRouterError(
                f"ensemble manifest lists members with no {ADAPTER_DIR}/: "
                f"{missing}")
        builder = build or _build_torch_ensemble_predictor
        predict, resolved_device = builder(manifest, directory, device)
        return SavedFinetunedArm(
            manifest=manifest, predict=predict,
            directory=directory, device=resolved_device,
        )

    adapter = directory / ADAPTER_DIR
    if not adapter.exists():
        raise SavedRouterError(f"no {ADAPTER_DIR}/ in {directory}")

    builder = build or _build_torch_predictor
    predict, resolved_device = builder(manifest, adapter, device)
    return SavedFinetunedArm(
        manifest=manifest, predict=predict,
        directory=directory, device=resolved_device,
    )


#: Where a demo adapter lives by default, relative to ``settings.artifact_dir``.
DEFAULT_DEMO_SUBDIR = "demo_router"

#: Printed when the live system falls back to the control. Worth the noise: the
#: control is the weakest arm in the record on naturally phrased questions, and
#: a demo quietly running it looks identical to a demo running the real thing
#: until someone counts the misroutes.
FALLBACK_WARNING = (
    "  router: NO SAVED ADAPTER FOUND, falling back to the TF-IDF control.\n"
    "          On naturally phrased questions the control scores 0.6942 free\n"
    "          accuracy against 0.8392 for the trained arm, and 0.6042 on\n"
    "          textual questions. Train one with:\n"
    "            python scripts/train_demo_router.py --out {path}"
)


def build_live_router(
    settings: Any,
    kind: str = "auto",
    path: str | Path | None = None,
    verbose: bool = True,
    build: Callable[..., tuple[Callable[[list[str]], np.ndarray], str]] | None = None,
) -> Any:
    """The router the live system should use, by name.

    Shared by the CLI and the demo server so the two cannot disagree about
    which arm is answering. They did disagree implicitly before this existed:
    both constructed a TF-IDF control inline, which is the right default for a
    unit test and the wrong one for anything a person watches.

    ``auto`` prefers a saved adapter and falls back to the control with a
    printed warning. ``saved`` refuses to fall back, which is what a demo
    should pass: a silent downgrade on stage is worse than a failure at
    startup.
    """
    if kind not in ("auto", "saved", "tfidf"):
        raise ValueError(f"router kind must be auto|saved|tfidf, got {kind!r}")

    directory = Path(path) if path else Path(
        getattr(settings, "artifact_dir", ".")) / DEFAULT_DEMO_SUBDIR

    if kind in ("auto", "saved"):
        have = (directory / MANIFEST_NAME).exists()
        if not have and kind == "saved":
            raise SavedRouterError(
                f"--router saved asked for a trained adapter and there is none "
                f"at {directory}. Train one with:\n"
                f"  python scripts/train_demo_router.py --out {directory}"
            )
        if have:
            arm = load_arm(directory, build=build)
            if verbose:
                print(f"  router: {arm.name} from {directory}")
                metrics = arm.manifest.metrics or {}
                if metrics.get("free") is not None:
                    print(f"          free {metrics['free']} / frame "
                          f"{metrics.get('frame')} on the hand-written "
                          f"{metrics.get('split', '?')} half, one fit")
            return arm
        if verbose:
            print(FALLBACK_WARNING.format(path=directory))

    from chartgen.router.arms import TfidfArm, TfidfConfig
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    examples = generate(n_per_class=200, seed=0)
    split = make_split(examples, "template_disjoint", 0.25, 0)
    router = TfidfArm(TfidfConfig())
    router.fit(split.train)
    return router


def _load_backbone(manifest: RouterManifest, tokenizer_dir: Path, device: str | None):
    """The frozen base model and its tokenizer, assembled as training did.

    Shared by the single-adapter and ensemble loaders so the two cannot drift.
    Every step mirrors ``PeftTrainer._build`` deliberately, including the three
    details its docstring names: the pad token on both the tokenizer and the
    config, right padding, and the pinned ``id2label``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16,
              "float32": torch.float32}
    if manifest.dtype not in dtypes:
        raise SavedRouterError(f"unsupported dtype {manifest.dtype!r}")

    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # The tokenizer comes from the adapter directory, not from the hub. It was
    # saved alongside the weights precisely so a later hub change cannot alter
    # how questions are tokenised at inference.
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        manifest.model_name,
        num_labels=NUM_LABELS,
        dtype=dtypes[manifest.dtype],
        id2label={i: name for i, name in enumerate(LABEL_NAMES)},
        label2id={name: i for i, name in enumerate(LABEL_NAMES)},
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if manifest.n_layers is not None:
        layers = model.model.layers
        if manifest.n_layers > len(layers):
            raise SavedRouterError(
                f"manifest says n_layers={manifest.n_layers} but the backbone "
                f"has {len(layers)}")
        model.model.layers = layers[: manifest.n_layers]
        model.config.num_hidden_layers = manifest.n_layers

    return model, tokenizer, resolved


def _forward_probs(model, tokenizer, questions, max_length, device) -> np.ndarray:
    import torch

    out = np.empty((len(questions), NUM_LABELS), dtype=float)
    batch = 32
    with torch.no_grad():
        for start in range(0, len(questions), batch):
            chunk = questions[start : start + batch]
            encoded = tokenizer(
                chunk, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            logits = model(**encoded).logits.float()
            out[start : start + len(chunk)] = (
                torch.softmax(logits, dim=-1).cpu().numpy())
    return out


def _build_torch_ensemble_predictor(
    manifest: RouterManifest,
    directory: Path,
    device: str | None,
) -> tuple[Callable[[list[str]], np.ndarray], str]:
    """Average several adapters that share one frozen backbone.

    Why this exists. A single fit of the reported configuration is wildly
    variable on 36 held-out questions: across five fits trained on identical
    settings, free accuracy ranged 0.7222 to 0.9167 and one cell went from
    0.5833 to 1.0000. Dev selection does not reliably find a good one either,
    because dev is just as small and just as noisy. Averaging the members
    removes exactly that variance, and it matches the headline figure better
    than any single fit does: the reported number describes a distribution of
    fits, so the demo may as well run the distribution.

    The cost is small because the members are LoRA adapters over the SAME
    frozen backbone. PEFT holds them all on one base model and switches with
    ``set_adapter``, so five members cost one 3 GB backbone plus five 35 MB
    adapters, and inference is five short forward passes rather than five
    model loads.
    """
    from peft import PeftModel

    members = list(manifest.members or [])
    if not members:
        raise SavedRouterError("ensemble manifest lists no members")

    first = directory / members[0] / ADAPTER_DIR
    model, tokenizer, resolved = _load_backbone(manifest, first, device)

    names: list[str] = []
    model = PeftModel.from_pretrained(model, str(first), adapter_name="m0")
    names.append("m0")
    for i, member in enumerate(members[1:], start=1):
        model.load_adapter(str(directory / member / ADAPTER_DIR),
                           adapter_name=f"m{i}")
        names.append(f"m{i}")

    model.to(resolved).eval()
    max_length = manifest.max_length

    def predict(questions: list[str]) -> np.ndarray:
        total = np.zeros((len(questions), NUM_LABELS), dtype=float)
        for name in names:
            # Switches the LoRA weights AND the classifier head, which PEFT
            # keeps per adapter for a sequence-classification task. If it ever
            # stopped switching the head, every member would return the same
            # vector; verify_ensemble_members is the check for that.
            model.set_adapter(name)
            total += _forward_probs(model, tokenizer, questions,
                                    max_length, resolved)
        return total / len(names)

    return predict, resolved


def member_predictors(
    manifest: RouterManifest, directory: Path, device: str | None = None
) -> dict[str, Callable[[list[str]], np.ndarray]]:
    """One predictor per member, through the shared backbone.

    Used to verify that the members actually differ. If ``set_adapter`` were
    not switching the classifier head, every member would score identically and
    the ensemble would be one fit wearing five hats, which is a failure that
    looks exactly like success.
    """
    from peft import PeftModel

    members = list(manifest.members or [])
    first = directory / members[0] / ADAPTER_DIR
    model, tokenizer, resolved = _load_backbone(manifest, first, device)
    model = PeftModel.from_pretrained(model, str(first), adapter_name="m0")
    for i, member in enumerate(members[1:], start=1):
        model.load_adapter(str(directory / member / ADAPTER_DIR),
                           adapter_name=f"m{i}")
    model.to(resolved).eval()

    def make(name: str):
        def predict(questions: list[str]) -> np.ndarray:
            model.set_adapter(name)
            return _forward_probs(model, tokenizer, questions,
                                  manifest.max_length, resolved)
        return predict

    return {member: make(f"m{i}") for i, member in enumerate(members)}


def verify_ensemble_members(
    manifest: RouterManifest,
    directory: Path,
    questions: Sequence[str],
    device: str | None = None,
) -> dict[str, Any]:
    """Confirm the members are genuinely different models.

    Returns the largest disagreement between any two members. Near zero means
    adapter switching is not working and the ensemble is a single fit counted
    N times.
    """
    preds = {name: fn(list(questions))
             for name, fn in member_predictors(manifest, directory, device).items()}
    names = list(preds)
    worst = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            worst = max(worst, float(np.max(np.abs(preds[a] - preds[b]))))
    return {
        "members": names,
        "max_disagreement": worst,
        "distinct": worst > 1e-4,
    }


def _build_torch_predictor(
    manifest: RouterManifest,
    adapter: Path,
    device: str | None,
) -> tuple[Callable[[list[str]], np.ndarray], str]:
    """Load the backbone, attach one adapter, return a predictor."""
    model, tokenizer, resolved = _load_backbone(manifest, adapter, device)

    if manifest.mode == "lora":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    else:
        # head_only and full fine-tunes save the whole model, so the directory
        # is loadable directly and the backbone built above is discarded.
        import torch
        from transformers import AutoModelForSequenceClassification

        dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                  "float32": torch.float32}
        model = AutoModelForSequenceClassification.from_pretrained(
            str(adapter), dtype=dtypes[manifest.dtype])
        model.config.pad_token_id = tokenizer.pad_token_id

    model.to(resolved).eval()
    max_length = manifest.max_length

    def predict(questions: list[str]) -> np.ndarray:
        return _forward_probs(model, tokenizer, questions, max_length, resolved)

    return predict, resolved
