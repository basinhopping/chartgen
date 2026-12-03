"""The fine-tuned arm, everything except the torch calls.

This suite exists because the sandbox it was written in has no network and
therefore no torch, transformers or peft. That is a real constraint, not a
preference, and the response to it is to make the untestable surface as small as
possible rather than to ship 400 unverified lines.

So training sits behind the ``ClassifierTrainer`` protocol and this suite drives
a torch-free fake through it. What gets tested here:

* config validation, including the typos that would otherwise waste a sweep
* label mapping and its pinned order
* the text the model is given
* the convergence gate, both of its failure modes
* protocol conformance against the other arms
* probability-shape and normalisation guarantees
* the grid helper's up-front validation

What is **not** tested here, and is the whole reason
``scripts/finetune_smoke.py`` exists: whether peft and transformers behave as
documented. Specifically the pad-token setup, the padding side, and whether
``get_peft_model`` leaves the classification head trainable. Those are three
assertions a GPU settles in under a minute.
"""

from __future__ import annotations

import numpy as np
import pytest

from chartgen.router.finetune import (
    ATTENTION_TARGETS,
    MLP_TARGETS,
    ClassifierTrainer,
    ConfigError,
    ConvergenceFailure,
    FinetuneConfig,
    FinetunedArm,
    check_convergence,
    config_grid,
    labels_to_indices,
    question_texts,
)
from chartgen.router.labels import LABEL_NAMES, NUM_LABELS


class Ex:
    """Minimal stand-in for datagen.Example."""

    def __init__(self, question: str, label: str):
        self.question = question
        self.label = label


def corpus(n_per_class: int = 8) -> list[Ex]:
    """A separable toy set, so the fake trainer can actually learn it.

    The cue words are deliberate: the fake is a bag of words, so it needs
    lexical signal. The point of these tests is the machinery around training,
    not the difficulty of the task.
    """
    out = []
    for i in range(n_per_class):
        out.append(Ex(f"what was revenue in 20{20 + i % 5}", "numeric"))
        out.append(Ex(f"what does the filing say about risk {i}", "textual"))
        out.append(Ex(f"revenue and what they say about it {i}", "hybrid"))
    return out


class FakeTrainer:
    """A torch-free trainer: multinomial logistic regression on word counts.

    Implements the same protocol as PeftTrainer and reports the same history
    keys, including a loss curve that actually descends, so the convergence gate
    is exercised against a realistic shape rather than a constant.
    """

    def __init__(self, *, learn: bool = True, bad_shape: bool = False,
                 non_finite: bool = False, unnormalised: bool = False):
        self.learn = learn
        self.bad_shape = bad_shape
        self.non_finite = non_finite
        self.unnormalised = unnormalised
        self.vocab: dict[str, int] = {}
        self.weights: np.ndarray | None = None
        self.seen_config: FinetuneConfig | None = None
        self.seen_texts: list[str] = []

    # -- features ---------------------------------------------------------
    def _fit_vocab(self, texts):
        for text in texts:
            for token in text.lower().split():
                self.vocab.setdefault(token, len(self.vocab))

    def _features(self, texts):
        x = np.zeros((len(texts), len(self.vocab) + 1), dtype=float)
        x[:, -1] = 1.0
        for row, text in enumerate(texts):
            for token in text.lower().split():
                column = self.vocab.get(token)
                if column is not None:
                    x[row, column] += 1.0
        return x

    # -- protocol ---------------------------------------------------------
    def train(self, texts, labels, dev_texts, dev_labels, config):
        config.validate()
        self.seen_config = config
        self.seen_texts = list(texts)
        self._fit_vocab(texts)
        x = self._features(texts)
        y = np.asarray(labels, dtype=int)
        self.weights = np.zeros((x.shape[1], NUM_LABELS))

        losses, dev_acc = [], []
        rate = config.lr * 50 if self.learn else 0.0
        for _ in range(config.epochs):
            logits = x @ self.weights
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            loss = float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())
            losses.append(loss)
            onehot = np.zeros_like(probs)
            onehot[np.arange(len(y)), y] = 1.0
            self.weights -= rate * (x.T @ (probs - onehot)) / len(y)
            if dev_texts:
                predicted = self.predict_proba(dev_texts).argmax(axis=1)
                dev_acc.append(float(np.mean(predicted == np.asarray(dev_labels))))
        return {
            "epoch_losses": losses,
            "epoch_dev_accuracy": dev_acc,
            "n_params_total": int(self.weights.size),
            "n_params_trainable": int(self.weights.size),
            "trainable_fraction": 1.0,
            "device": "cpu",
            "steps": config.epochs,
            "train_seconds": 0.0,
        }

    def predict_proba(self, texts):
        if self.bad_shape:
            return np.zeros((len(texts), NUM_LABELS + 1))
        if self.non_finite:
            return np.full((len(texts), NUM_LABELS), np.nan)
        logits = self._features(texts) @ self.weights
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        if self.unnormalised:
            return probs * 7.0
        return probs


def arm(**kw) -> FinetunedArm:
    trainer_kw = {k: kw.pop(k) for k in list(kw)
                  if k in {"learn", "bad_shape", "non_finite", "unnormalised"}}
    strict = kw.pop("strict_gate", True)
    return FinetunedArm(
        config=FinetuneConfig(epochs=kw.pop("epochs", 40), lr=kw.pop("lr", 2e-4), **kw),
        trainer_factory=lambda: FakeTrainer(**trainer_kw),
        strict_gate=strict,
    )


# ---------------------------------------------------------------------------
# protocol conformance
# ---------------------------------------------------------------------------
def test_it_satisfies_the_same_interface_as_the_other_arms():
    a = arm()
    assert a.needs_training is True
    assert isinstance(a.name, str) and a.name
    assert callable(a.fit) and callable(a.predict_proba)


def test_the_fake_trainer_satisfies_the_trainer_protocol():
    assert isinstance(FakeTrainer(), ClassifierTrainer)


def test_fit_then_predict_returns_a_proper_distribution():
    data = corpus()
    a = arm()
    a.fit(data[:18], data[18:])
    probs = a.predict_proba(["what was revenue in 2024", "what do they say about risk"])
    assert probs.shape == (2, NUM_LABELS)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs >= 0).all()


def test_predict_before_fit_is_an_error_not_a_guess():
    with pytest.raises(RuntimeError):
        arm().predict_proba(["anything"])


def test_the_name_encodes_the_configuration():
    a = FinetunedArm(
        config=FinetuneConfig(lora_r=32, lora_alpha=64, lr=1e-4, epochs=6, n_layers=15),
        trainer_factory=FakeTrainer)
    assert "lora" in a.name
    assert "r32a64" in a.name
    assert "L15" in a.name
    assert "Qwen2.5-1.5B" in a.name


# ---------------------------------------------------------------------------
# data handling
# ---------------------------------------------------------------------------
def test_label_order_is_pinned_to_label_order():
    examples = [Ex("a", "numeric"), Ex("b", "textual"), Ex("c", "hybrid")]
    assert labels_to_indices(examples) == [0, 1, 2]
    assert LABEL_NAMES == ("numeric", "textual", "hybrid")


def test_labels_are_case_and_whitespace_tolerant():
    assert labels_to_indices([Ex("a", " Numeric "), Ex("b", "HYBRID")]) == [0, 2]


def test_an_unknown_label_is_rejected():
    with pytest.raises(ValueError) as excinfo:
        labels_to_indices([Ex("a", "both")])
    assert "both" in str(excinfo.value)


def test_the_model_sees_the_question_verbatim():
    """No instruction prefix, or this arm differs from the frozen arms in two
    ways at once and the comparison stops meaning anything."""
    examples = [Ex("What was Apple revenue?", "numeric")]
    assert question_texts(examples) == ["What was Apple revenue?"]

    a = arm()
    data = corpus()
    a.fit(data[:18], data[18:])
    assert a.trainer.seen_texts[0] == data[0].question


def test_a_split_missing_a_class_is_refused():
    """A head cannot learn a class it never sees, and silently training on two
    of three classes produces a confusion matrix that looks merely bad."""
    only_two = [Ex("a", "numeric"), Ex("b", "textual")] * 5
    with pytest.raises(ValueError) as excinfo:
        arm().fit(only_two)
    assert "hybrid" in str(excinfo.value)


def test_empty_training_data_is_refused():
    with pytest.raises(ValueError):
        arm().fit([])


# ---------------------------------------------------------------------------
# config validation: the typos that waste a sweep
# ---------------------------------------------------------------------------
def test_an_implausible_learning_rate_is_caught_before_the_gpu():
    with pytest.raises(ConfigError) as excinfo:
        FinetuneConfig(lr=2.0).validate()
    assert "implausible" in str(excinfo.value)


def test_each_invalid_field_is_rejected():
    bad = [
        {"mode": "finetune"}, {"lr": 0.0}, {"lr": -1e-4}, {"epochs": 0},
        {"batch_size": 0}, {"max_length": 4}, {"warmup_ratio": 1.0},
        {"warmup_ratio": -0.1}, {"lora_dropout": 1.0}, {"n_layers": 0},
        {"lora_r": 0}, {"lora_targets": ()}, {"dtype": "int8"},
        {"model_name": "qwen"},
    ]
    for kwargs in bad:
        with pytest.raises(ConfigError):
            FinetuneConfig(**kwargs).validate()


def test_a_valid_config_validates_and_returns_itself():
    config = FinetuneConfig()
    assert config.validate() is config


def test_lora_only_checks_apply_only_to_lora():
    """lora_r is irrelevant in full or head_only mode and must not block it."""
    FinetuneConfig(mode="full", lora_r=0, lora_targets=()).validate()
    FinetuneConfig(mode="head_only", lora_r=0, lora_targets=()).validate()


def test_the_arm_validates_at_construction_not_at_fit():
    """Finding a bad config after an hour of queueing is avoidable."""
    with pytest.raises(ConfigError):
        FinetunedArm(config=FinetuneConfig(epochs=0), trainer_factory=FakeTrainer)


# ---------------------------------------------------------------------------
# the convergence gate
# ---------------------------------------------------------------------------
def test_a_flat_loss_fails_the_gate():
    """The optimiser is not moving the weights. Usually the learning rate."""
    verdict = check_convergence(
        {"epoch_losses": [1.0986, 1.0986, 1.0986], "epoch_dev_accuracy": [0.33, 0.33, 0.34]},
        FinetuneConfig())
    assert not verdict["passed"]
    assert any("barely moving" in r for r in verdict["reasons"])


def test_a_falling_loss_with_chance_dev_accuracy_fails_the_gate():
    """A different failure: it learned the training set, not the task."""
    verdict = check_convergence(
        {"epoch_losses": [1.10, 0.40, 0.05], "epoch_dev_accuracy": [0.33, 0.34, 0.33]},
        FinetuneConfig())
    assert not verdict["passed"]
    assert any("within" in r and "chance" in r for r in verdict["reasons"])


def test_a_healthy_run_passes():
    verdict = check_convergence(
        {"epoch_losses": [1.10, 0.62, 0.31], "epoch_dev_accuracy": [0.52, 0.78, 0.86]},
        FinetuneConfig())
    assert verdict["passed"], verdict["reasons"]
    assert verdict["loss_drop_fraction"] > 0.5
    assert verdict["dev_margin_over_chance"] > 0.5


def test_a_non_finite_loss_fails_rather_than_propagating():
    verdict = check_convergence(
        {"epoch_losses": [float("nan"), float("nan")]}, FinetuneConfig())
    assert not verdict["passed"]
    assert any("not finite" in r for r in verdict["reasons"])


def test_no_loss_recorded_fails():
    verdict = check_convergence({}, FinetuneConfig())
    assert not verdict["passed"]


def test_the_gate_raises_during_fit_when_strict():
    """Default behaviour: a sweep must not accumulate rows from runs that did
    not learn, because they look like a finding about the model."""
    data = corpus()
    with pytest.raises(ConvergenceFailure):
        arm(learn=False, epochs=5).fit(data[:18], data[18:])


def test_the_gate_can_be_observed_without_raising():
    """For a deliberate exploration of configs expected to fail."""
    data = corpus()
    a = arm(learn=False, epochs=5, strict_gate=False)
    history = a.fit(data[:18], data[18:])
    assert history["gate"]["passed"] is False
    assert history["gate"]["reasons"]


# ---------------------------------------------------------------------------
# history, for the registry
# ---------------------------------------------------------------------------
def test_history_carries_what_the_run_record_needs():
    data = corpus()
    a = arm()
    history = a.fit(data[:18], data[18:])
    for key in ("arm", "mode", "model_name", "n_train", "n_dev", "config_tag",
                "gate", "fit_seconds", "epoch_losses", "epoch_dev_accuracy",
                "n_params_total", "n_params_trainable", "trainable_fraction"):
        assert key in history, key
    assert history["n_train"] == 18
    assert history["n_dev"] == len(data) - 18
    assert len(history["epoch_losses"]) == a.config.epochs


def test_the_config_reaches_the_trainer_unchanged():
    data = corpus()
    a = arm(epochs=12, lr=3e-4)
    a.fit(data[:18], data[18:])
    assert a.trainer.seen_config.epochs == 12
    assert a.trainer.seen_config.lr == 3e-4


# ---------------------------------------------------------------------------
# defensive guarantees about what the trainer returns
# ---------------------------------------------------------------------------
def test_a_wrong_probability_shape_is_caught():
    data = corpus()
    a = arm(bad_shape=True, strict_gate=False)
    a.fit(data[:18], data[18:])
    with pytest.raises(ValueError) as excinfo:
        a.predict_proba(["anything"])
    assert "expected" in str(excinfo.value)


def test_non_finite_probabilities_are_caught():
    data = corpus()
    a = arm(non_finite=True, strict_gate=False)
    a.fit(data[:18], data[18:])
    with pytest.raises(ValueError) as excinfo:
        a.predict_proba(["anything"])
    assert "non-finite" in str(excinfo.value)


def test_unnormalised_rows_are_renormalised():
    """The clarification threshold compares confidence against an absolute
    number, so a row summing to seven would silently answer everything."""
    data = corpus()
    a = arm(unnormalised=True)
    a.fit(data[:18], data[18:])
    probs = a.predict_proba(["what was revenue in 2024"])
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs.max() <= 1.0


# ---------------------------------------------------------------------------
# the sweep grid
# ---------------------------------------------------------------------------
def test_the_grid_is_the_cartesian_product():
    grid = config_grid(lora_r=[8, 16], lr=[1e-4, 2e-4], epochs=[3])
    assert len(grid) == 4
    assert {(c.lora_r, c.lr) for c in grid} == {
        (8, 1e-4), (8, 2e-4), (16, 1e-4), (16, 2e-4)}


def test_the_whole_grid_is_validated_before_anything_runs():
    """A typo in the eighth config must not surface after seven GPU hours."""
    with pytest.raises(ConfigError):
        config_grid(lr=[2e-4, 1e-4, 9.0])


def test_an_empty_grid_is_the_base_config():
    grid = config_grid()
    assert len(grid) == 1
    assert grid[0] == FinetuneConfig()


def test_the_grid_can_sweep_the_layer_count():
    """The experiment findings/008 points at: does the mid-stack optimum hold
    when the backbone can adapt?"""
    grid = config_grid(n_layers=[11, 15, 19, None])
    assert [c.n_layers for c in grid] == [11, 15, 19, None]


def test_target_module_sets_are_distinct_and_non_empty():
    assert set(ATTENTION_TARGETS).isdisjoint(MLP_TARGETS)
    assert len(ATTENTION_TARGETS) == 4
    assert len(MLP_TARGETS) == 3
    config_grid(lora_targets=[ATTENTION_TARGETS,
                              ATTENTION_TARGETS + MLP_TARGETS])
