"""A fine-tuned decoder as a fourth router arm.

Why this exists
---------------
Every arm measured so far reads a **frozen** model. ``findings/007`` and ``008``
compare a linear head on frozen decoder states against a linear head on frozen
encoder states against a bag of words. None of them answer the question a
reader asks first: *what if you just fine-tuned it?*

That gap matters more than it looks, because the project's architectural claim
is "one decoder, two roles" -- one frozen model supplying both router features
and narration. If fine-tuning the backbone is worth a lot, the claim costs
something real and the write-up has to say so. If it is worth little, the frozen
design is vindicated rather than merely convenient. Either answer is a result,
and right now there is no answer.

The comparison is deliberately narrow
-------------------------------------
``AutoModelForSequenceClassification`` puts a linear head on the last token's
hidden state, which is exactly what ``FeatureHeadArm`` does with ``pooling
="last"``. So the only difference between the two arms is **whether the backbone
adapts**. Not the readout position, not the head shape, not the pooling. That
makes the difference interpretable instead of a bundle of confounds.

``n_layers`` truncates the backbone, which connects this directly to
``findings/008``: the decoder's best frozen readout is mid-stack, around layer
15 of 28, not at the end. Whether that also holds when the backbone can adapt is
the most interesting thing this arm can be asked, and it costs one config value.

Testability
-----------
Training needs torch, transformers and peft. Everything *around* training --
label mapping, text preparation, config validation, the convergence gate,
history recording, protocol conformance -- does not, and is the part most likely
to be wrong. So training sits behind the ``ClassifierTrainer`` protocol, with a
real implementation and a torch-free fake that the test suite drives. What stays
unverified until a GPU is in the room is whether peft behaves as documented,
which is a small surface and is what ``scripts/finetune_smoke.py`` exists to
settle in under a minute.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from chartgen.router.labels import LABEL_NAMES, LABEL_ORDER, NUM_LABELS

#: Attention and MLP projections LoRA adapts by default. Attention-only is the
#: common choice and the cheaper one; including the MLP projections roughly
#: triples the adapter and is worth having as a sweep axis rather than a
#: hardcoded decision.
ATTENTION_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

MODES = ("lora", "full", "head_only")


class ConfigError(ValueError):
    """A configuration that cannot work, caught before a GPU is claimed."""


class ConvergenceFailure(RuntimeError):
    """Training ran but did not learn. Raised rather than returned.

    A sweep of 200 runs with a bad learning rate otherwise produces 200 rows of
    chance-level accuracy that look like a finding about the model.
    """


@dataclass(frozen=True)
class FinetuneConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B"
    mode: str = "lora"
    #: LoRA rank, scaling and dropout. alpha/r is the effective multiplier, so
    #: sweeping r alone changes two things at once unless alpha moves with it.
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ATTENTION_TARGETS
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 8
    #: Questions are one sentence. 64 tokens covers the corpus with room to
    #: spare, and a larger value costs attention time for padding.
    max_length: int = 64
    weight_decay: float = 0.0
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    seed: int = 0
    #: Truncate the backbone to its first N transformer layers. None keeps all
    #: of them. See the module docstring on findings/008.
    n_layers: int | None = None
    #: Writing an adapter per run is 35MB x 450 runs for nothing. The sweep
    #: wants the metrics; keep one adapter deliberately, not by default.
    keep_adapter: bool = False
    #: Minimum dev accuracy over chance required before a run is accepted.
    gate_margin: float = 0.05
    #: Require the final training loss to be below the first epoch's by at least
    #: this fraction. Catches a learning rate that does nothing.
    gate_loss_drop: float = 0.05

    def validate(self) -> "FinetuneConfig":
        """Reject what cannot work. Called before any weight is loaded."""
        if self.mode not in MODES:
            raise ConfigError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not self.model_name or "/" not in self.model_name:
            raise ConfigError(f"model_name looks wrong: {self.model_name!r}")
        if self.lr <= 0:
            raise ConfigError(f"lr must be positive, got {self.lr}")
        if self.lr > 1.0:
            raise ConfigError(
                f"lr {self.lr} is implausible for fine-tuning; a typo of this "
                f"kind wastes a whole sweep producing chance-level rows"
            )
        if self.epochs < 1:
            raise ConfigError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ConfigError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_length < 8:
            raise ConfigError(f"max_length {self.max_length} would truncate questions")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ConfigError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ConfigError(f"lora_dropout must be in [0, 1), got {self.lora_dropout}")
        if self.n_layers is not None and self.n_layers < 1:
            raise ConfigError(f"n_layers must be >= 1 or None, got {self.n_layers}")
        if self.mode == "lora":
            if self.lora_r < 1:
                raise ConfigError(f"lora_r must be >= 1, got {self.lora_r}")
            if not self.lora_targets:
                raise ConfigError("lora mode needs at least one target module")
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ConfigError(f"unsupported dtype {self.dtype!r}")
        return self

    def tag(self) -> str:
        """Short identifier for the run record and log lines."""
        parts = [self.mode]
        if self.mode == "lora":
            parts.append(f"r{self.lora_r}a{self.lora_alpha}")
            if tuple(self.lora_targets) != ATTENTION_TARGETS:
                parts.append(f"t{len(self.lora_targets)}")
        parts.append(f"lr{self.lr:g}")
        parts.append(f"e{self.epochs}")
        if self.n_layers is not None:
            parts.append(f"L{self.n_layers}")
        return "-".join(parts)


# ---------------------------------------------------------------------------
# the seam
# ---------------------------------------------------------------------------
@runtime_checkable
class ClassifierTrainer(Protocol):
    """Trains a 3-way text classifier and scores new text.

    One instance per ``fit``. Stateful by design: ``train`` leaves a fitted
    model behind that ``predict_proba`` uses.
    """

    def train(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        dev_texts: Sequence[str],
        dev_labels: Sequence[int],
        config: FinetuneConfig,
    ) -> dict[str, Any]:
        """Fit, and return a history dict. Keys used downstream:

        ``epoch_losses``, ``epoch_dev_accuracy``, ``n_params_total``,
        ``n_params_trainable``, ``train_seconds``.
        """
        ...

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """``(len(texts), 3)`` probabilities in ``LABEL_ORDER``."""
        ...


def labels_to_indices(examples: Sequence[Any]) -> list[int]:
    """Example labels to indices in ``LABEL_ORDER``.

    Local rather than imported so this module does not depend on ``arms``, which
    pulls in the whole feature stack.
    """
    order = {label.value: i for i, label in enumerate(LABEL_ORDER)}
    out = []
    for example in examples:
        key = str(getattr(example, "label", example)).strip().lower()
        if key not in order:
            raise ValueError(f"unknown label {key!r}; expected one of {LABEL_NAMES}")
        out.append(order[key])
    return out


def question_texts(examples: Sequence[Any]) -> list[str]:
    """The text the model sees.

    Verbatim questions, with no instruction prefix. The frozen-feature arms see
    the question verbatim too, and adding a prefix here would mean the two arms
    differ in their input as well as in whether the backbone adapts, which is
    the confound this arm exists to avoid.
    """
    return [str(getattr(e, "question", e)) for e in examples]


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------
def check_convergence(history: dict[str, Any], config: FinetuneConfig) -> dict[str, Any]:
    """Did training actually learn? Returns a verdict; the caller decides.

    Two independent checks, because they fail for different reasons. A loss that
    never drops means the optimiser is not moving the weights, usually a learning
    rate or a frozen-parameter mistake. A loss that drops while dev accuracy
    stays at chance means it is learning something that does not generalise,
    usually too high a rate or too few examples.
    """
    losses = [float(x) for x in history.get("epoch_losses") or []]
    dev = [float(x) for x in history.get("epoch_dev_accuracy") or []]
    chance = 1.0 / NUM_LABELS

    verdict: dict[str, Any] = {"passed": True, "reasons": []}
    if not losses:
        verdict["passed"] = False
        verdict["reasons"].append("no training loss was recorded")
        return verdict

    first, last = losses[0], min(losses)
    drop = (first - last) / first if first > 0 else 0.0
    verdict["loss_first"] = first
    verdict["loss_best"] = last
    verdict["loss_drop_fraction"] = drop
    if not math.isfinite(first) or not math.isfinite(last):
        verdict["passed"] = False
        verdict["reasons"].append(f"training loss is not finite ({first}, {last})")
    elif drop < config.gate_loss_drop:
        verdict["passed"] = False
        verdict["reasons"].append(
            f"training loss fell only {drop:.3%}, below the required "
            f"{config.gate_loss_drop:.1%}; the optimiser is barely moving"
        )

    if dev:
        best = max(dev)
        verdict["dev_best"] = best
        verdict["dev_margin_over_chance"] = best - chance
        if best < chance + config.gate_margin:
            verdict["passed"] = False
            verdict["reasons"].append(
                f"best dev accuracy {best:.4f} is within {config.gate_margin:.2f} "
                f"of chance ({chance:.4f}); it learned the training set, not the task"
            )
    return verdict


# ---------------------------------------------------------------------------
# the arm
# ---------------------------------------------------------------------------
class FinetunedArm:
    """A fine-tuned decoder behind the ``RouterArm`` interface.

    Conforms to the same protocol as ``TfidfArm`` and ``FeatureHeadArm``, so the
    sweep runner, registry and seed harness take it unchanged.
    """

    needs_training = True

    def __init__(
        self,
        config: FinetuneConfig | None = None,
        trainer_factory: Callable[[], ClassifierTrainer] | None = None,
        label: str | None = None,
        strict_gate: bool = True,
    ):
        self.config = (config or FinetuneConfig()).validate()
        self._factory = trainer_factory or default_trainer_factory
        self._label = label
        self.strict_gate = strict_gate
        self.trainer: ClassifierTrainer | None = None
        self.history: dict[str, Any] = {}

    @property
    def name(self) -> str:
        if self._label:
            return self._label
        short = self.config.model_name.rsplit("/", 1)[-1]
        return f"finetune[{short}|{self.config.tag()}]"

    def fit(self, train: Sequence[Any], dev: Sequence[Any] | None = None) -> dict[str, Any]:
        if not train:
            raise ValueError("FinetunedArm.fit needs at least one training example")
        started = time.perf_counter()
        texts = question_texts(train)
        labels = labels_to_indices(train)
        dev_texts = question_texts(dev) if dev else []
        dev_labels = labels_to_indices(dev) if dev else []

        present = sorted(set(labels))
        if len(present) < NUM_LABELS:
            missing = [LABEL_NAMES[i] for i in range(NUM_LABELS) if i not in present]
            raise ValueError(
                f"the training split is missing label(s) {missing}; a classifier "
                f"head cannot learn a class it never sees"
            )

        self.trainer = self._factory()
        history = dict(self.trainer.train(
            texts, labels, dev_texts, dev_labels, self.config))

        gate = check_convergence(history, self.config)
        history.update(
            arm=self.name,
            mode=self.config.mode,
            model_name=self.config.model_name,
            n_train=len(texts),
            n_dev=len(dev_texts),
            config_tag=self.config.tag(),
            gate=gate,
            fit_seconds=time.perf_counter() - started,
        )
        self.history = history
        if self.strict_gate and not gate["passed"]:
            raise ConvergenceFailure(
                f"{self.name} did not converge: {'; '.join(gate['reasons'])}"
            )
        return history

    def predict_proba(self, questions: Sequence[str]) -> np.ndarray:
        if self.trainer is None:
            raise RuntimeError("predict_proba called before fit")
        probs = np.asarray(self.trainer.predict_proba(list(questions)), dtype=float)
        if probs.shape != (len(questions), NUM_LABELS):
            raise ValueError(
                f"trainer returned {probs.shape}, expected "
                f"{(len(questions), NUM_LABELS)}"
            )
        if not np.all(np.isfinite(probs)):
            raise ValueError("trainer returned non-finite probabilities")
        # Normalise defensively rather than trusting the trainer's softmax; a
        # row that does not sum to one silently corrupts the clarification
        # threshold, which compares against an absolute number.
        sums = probs.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return probs / sums


# ---------------------------------------------------------------------------
# the real trainer
# ---------------------------------------------------------------------------
class PeftTrainer:
    """``AutoModelForSequenceClassification`` plus LoRA, trained in a plain loop.

    A hand-written loop rather than ``transformers.Trainer`` because the whole
    body fits on a screen, the loss and dev accuracy per epoch are what the
    convergence gate needs, and ``Trainer``'s defaults (its own seeding, its own
    checkpointing, its own logging directory) would each need overriding anyway.

    Three details that are easy to get wrong and silently costly:

    1. **Qwen has no pad token.** It must be set on both the tokenizer and
       ``model.config.pad_token_id``, or sequence classification raises when it
       looks for the last non-pad position.
    2. **Padding side must be right.** ``Qwen2ForSequenceClassification`` finds
       the last non-pad token by scanning for ``pad_token_id``; left-padding
       makes it read a pad position.
    3. **The label order is pinned.** ``id2label`` is set from ``LABEL_ORDER``
       so logit column *i* is that label, which is what ``predict_proba``
       promises and what every confusion matrix in the project assumes.
    """

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self._device = "cpu"
        #: Kept so predict_proba tokenizes exactly as training did. Reading a
        #: different max_length at inference silently truncates differently.
        self._max_length = FinetuneConfig.max_length

    # -- setup ------------------------------------------------------------
    def _build(self, config: FinetuneConfig):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                  "float32": torch.float32}
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=NUM_LABELS,
            dtype=dtypes[config.dtype],
            id2label={i: name for i, name in enumerate(LABEL_NAMES)},
            label2id={name: i for i, name in enumerate(LABEL_NAMES)},
        )
        model.config.pad_token_id = tokenizer.pad_token_id

        if config.n_layers is not None:
            layers = model.model.layers
            if config.n_layers > len(layers):
                raise ConfigError(
                    f"n_layers={config.n_layers} exceeds the model's "
                    f"{len(layers)} layers"
                )
            model.model.layers = layers[: config.n_layers]
            model.config.num_hidden_layers = config.n_layers

        if config.mode == "lora":
            from peft import LoraConfig, TaskType, get_peft_model

            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=list(config.lora_targets),
                bias="none",
            ))
        elif config.mode == "head_only":
            for name, param in model.named_parameters():
                param.requires_grad_("score" in name or "classifier" in name)

        return model, tokenizer

    # -- train ------------------------------------------------------------
    def train(self, texts, labels, dev_texts, dev_labels, config):
        import torch

        config.validate()
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        model, tokenizer = self._build(config)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).train()
        self.model, self.tokenizer, self._device = model, tokenizer, device
        self._max_length = config.max_length

        n_total = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        encoded = tokenizer(
            list(texts), padding=True, truncation=True,
            max_length=config.max_length, return_tensors="pt",
        )
        y = torch.tensor(list(labels), dtype=torch.long)
        n = len(texts)
        steps_per_epoch = max(1, math.ceil(n / config.batch_size))
        total_steps = steps_per_epoch * config.epochs

        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ConfigError(
                f"mode={config.mode!r} left no trainable parameters; nothing "
                f"would happen"
            )
        optimizer = torch.optim.AdamW(
            trainable, lr=config.lr, weight_decay=config.weight_decay)
        warmup = max(1, int(total_steps * config.warmup_ratio))

        def lr_at(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
        generator = torch.Generator().manual_seed(config.seed)

        started = time.perf_counter()
        epoch_losses: list[float] = []
        epoch_dev: list[float] = []
        for _ in range(config.epochs):
            model.train()
            order = torch.randperm(n, generator=generator)
            total = 0.0
            for start in range(0, n, config.batch_size):
                index = order[start : start + config.batch_size]
                batch = {k: v[index].to(device) for k, v in encoded.items()}
                out = model(**batch, labels=y[index].to(device))
                out.loss.backward()
                if config.grad_clip:
                    torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                total += float(out.loss.detach()) * len(index)
            epoch_losses.append(total / n)
            if dev_texts:
                # Per epoch, because the convergence gate needs the curve and
                # not just the final number: a loss that falls while dev
                # accuracy stays flat is a different failure from a loss that
                # never falls.
                predicted = self.predict_proba(dev_texts).argmax(axis=1)
                epoch_dev.append(float(np.mean(predicted == np.asarray(dev_labels))))

        return {
            "epoch_losses": epoch_losses,
            "epoch_dev_accuracy": epoch_dev,
            "n_params_total": int(n_total),
            "n_params_trainable": int(n_trainable),
            "trainable_fraction": float(n_trainable / n_total) if n_total else 0.0,
            "device": device,
            "steps": int(total_steps),
            "train_seconds": time.perf_counter() - started,
        }

    # -- predict ----------------------------------------------------------
    def predict_proba(self, texts):
        import torch

        if self.model is None:
            raise RuntimeError("predict_proba called before train")
        self.model.eval()
        out = np.empty((len(texts), NUM_LABELS), dtype=float)
        batch = 32
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                chunk = list(texts)[start : start + batch]
                encoded = self.tokenizer(
                    chunk, padding=True, truncation=True,
                    max_length=self._max_length, return_tensors="pt",
                ).to(self._device)
                logits = self.model(**encoded).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                out[start : start + len(chunk)] = probs
        return out


def default_trainer_factory() -> ClassifierTrainer:
    return PeftTrainer()


# ---------------------------------------------------------------------------
# sweep helper
# ---------------------------------------------------------------------------
def config_grid(base: FinetuneConfig | None = None, **axes) -> list[FinetuneConfig]:
    """Cartesian product over named axes, validated up front.

    Validating the whole grid before anything runs is the point: a typo in the
    eighth config should not surface after seven hours of GPU time.
    """
    import itertools

    base = (base or FinetuneConfig())
    if not axes:
        return [base.validate()]
    keys = sorted(axes)
    out: list[FinetuneConfig] = []
    for values in itertools.product(*(axes[k] for k in keys)):
        out.append(replace(base, **dict(zip(keys, values))).validate())
    return out
