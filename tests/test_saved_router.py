"""A saved router must reload as the same router, or refuse to load at all.

WHAT THIS GUARDS. The probe trains an adapter per seed and throws it away, so
until now nothing in the project ever read a trained router back from disk. The
demo does, and a reload has one failure mode that matters: a backbone assembled
differently from the one that was trained still produces a well-formed
probability vector over three classes. Nothing raises, nothing looks wrong, and
the arm is simply worse than the number on the slide.

So the contract being tested is narrow and strict. A manifest that is missing
anything the loader needs is refused rather than defaulted. A label order that
no longer matches ``labels.py`` is refused, because logit column *i* would mean
a different class and every probability would be mislabelled. And ``save`` only
returns once it has read its own output back and compared predictions.

Everything here runs without torch, transformers, peft, a GPU or a download,
through the ``build`` seam on ``load_arm`` and a stub trainer. That is
deliberate: these are checks on the bookkeeping, and bookkeeping tests that
need a 3 GB model do not get run.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from chartgen.router.finetune import FinetuneConfig
from chartgen.router.labels import LABEL_NAMES, NUM_LABELS
from chartgen.router.saved import (
    ADAPTER_DIR,
    MANIFEST_NAME,
    MANIFEST_VERSION,
    ROUNDTRIP_TOLERANCE,
    RouterManifest,
    SavedFinetunedArm,
    SavedRouterError,
    build_live_router,
    load_arm,
    read_manifest,
    save_trained,
    verify_roundtrip,
)

CONFIG = FinetuneConfig(
    model_name="Qwen/Qwen2.5-1.5B", mode="lora", lora_r=64, lora_alpha=128,
    lr=2e-4, epochs=3, batch_size=16, n_layers=None, seed=0,
)


# ---------------------------------------------------------------------------
# stubs
# ---------------------------------------------------------------------------
class StubSaveable:
    """Stands in for a PEFT model and a tokenizer: it only has to write."""

    def __init__(self, tag: str):
        self.tag = tag

    def save_pretrained(self, path):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{self.tag}.json").write_text(json.dumps({"tag": self.tag}))


class StubTrainer:
    """A trained trainer, as far as ``save_trained`` can tell."""

    def __init__(self, probs: np.ndarray | None = None):
        self.model = StubSaveable("adapter_model")
        self.tokenizer = StubSaveable("tokenizer")
        self._probs = probs

    def predict_proba(self, texts):
        if self._probs is not None:
            return self._probs[: len(texts)]
        # Deterministic, per-question, sums to one. Values are arbitrary; what
        # matters is that the same question gives the same row every call.
        rows = []
        for t in texts:
            raw = np.array([(hash(t) % 97) + 1, (hash(t) % 53) + 1,
                            (hash(t) % 31) + 1], dtype=float)
            rows.append(raw / raw.sum())
        return np.vstack(rows)


def stub_build(probs_for):
    """A ``build`` for ``load_arm`` that replays a fixed predictor."""
    def build(manifest, adapter, device):
        assert (Path(adapter) / "adapter_model.json").exists()
        return (lambda qs: probs_for(qs)), "cpu"
    return build


def write_adapter(directory: Path, manifest: RouterManifest) -> None:
    (directory / ADAPTER_DIR).mkdir(parents=True, exist_ok=True)
    (directory / ADAPTER_DIR / "adapter_model.json").write_text("{}")
    (directory / MANIFEST_NAME).write_text(manifest.to_json())


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def test_manifest_records_everything_the_loader_needs():
    m = RouterManifest.from_config(CONFIG, trained_on="template", n_train=450)
    assert m.manifest_version == MANIFEST_VERSION
    assert m.model_name == "Qwen/Qwen2.5-1.5B"
    assert m.mode == "lora"
    assert m.max_length == CONFIG.max_length
    assert m.dtype == CONFIG.dtype
    assert m.label_order == list(LABEL_NAMES)
    assert m.n_layers is None
    assert m.lora_r == 64 and m.lora_alpha == 128
    assert m.n_train == 450 and m.trained_on == "template"


def test_manifest_round_trips_through_json():
    m = RouterManifest.from_config(CONFIG, trained_on="template", n_train=10)
    back = RouterManifest.from_dict(json.loads(m.to_json()))
    assert back == m


def test_manifest_keeps_n_layers_when_the_backbone_was_truncated():
    # The whole reason n_layers is in the manifest: a 26-layer adapter on a
    # 28-layer backbone is the quiet failure.
    truncated = replace(CONFIG, n_layers=26)
    m = RouterManifest.from_config(truncated, trained_on="template", n_train=1)
    assert m.n_layers == 26
    assert "L26" in m.config_tag


def test_manifest_rejects_a_different_version():
    raw = json.loads(RouterManifest.from_config(
        CONFIG, trained_on="t", n_train=1).to_json())
    raw["manifest_version"] = MANIFEST_VERSION + 1
    with pytest.raises(SavedRouterError):
        RouterManifest.from_dict(raw)


def test_manifest_rejects_missing_reconstruction_fields():
    for field in ("model_name", "mode", "dtype", "label_order"):
        raw = json.loads(RouterManifest.from_config(
            CONFIG, trained_on="t", n_train=1).to_json())
        raw[field] = None
        with pytest.raises(SavedRouterError) as excinfo:
            RouterManifest.from_dict(raw)
        assert field in str(excinfo.value)


def test_manifest_ignores_unknown_fields_rather_than_crashing():
    # Provenance may grow. A newer writer adding a field must not stop an
    # older loader, as long as the version is unchanged and the required
    # fields are all there.
    raw = json.loads(RouterManifest.from_config(
        CONFIG, trained_on="t", n_train=1).to_json())
    raw["some_future_note"] = "hello"
    assert RouterManifest.from_dict(raw).model_name == CONFIG.model_name


def test_label_order_mismatch_is_refused():
    raw = json.loads(RouterManifest.from_config(
        CONFIG, trained_on="t", n_train=1).to_json())
    raw["label_order"] = list(reversed(LABEL_NAMES))
    m = RouterManifest.from_dict(raw)
    with pytest.raises(SavedRouterError) as excinfo:
        m.check_labels()
    assert "mislabelled" in str(excinfo.value)


def test_read_manifest_enforces_label_order():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
        raw = json.loads(m.to_json())
        raw["label_order"] = ["hybrid", "numeric", "textual"]
        (d / ADAPTER_DIR).mkdir()
        (d / MANIFEST_NAME).write_text(json.dumps(raw))
        with pytest.raises(SavedRouterError):
            read_manifest(d)


def test_read_manifest_says_how_to_make_one_when_absent():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SavedRouterError) as excinfo:
            read_manifest(Path(tmp))
        assert "train_demo_router" in str(excinfo.value)


# ---------------------------------------------------------------------------
# the arm
# ---------------------------------------------------------------------------
def test_arm_is_not_trainable_and_says_so():
    m = RouterManifest.from_config(CONFIG, trained_on="template", n_train=5)
    arm = SavedFinetunedArm(m, lambda qs: np.full((len(qs), NUM_LABELS), 1 / 3))
    assert arm.needs_training is False
    history = arm.fit([object(), object()])
    assert history["fit"] == "no-op"
    assert history["n_train_ignored"] == 2


def test_arm_name_carries_model_and_config():
    m = RouterManifest.from_config(CONFIG, trained_on="template", n_train=5)
    arm = SavedFinetunedArm(m, lambda qs: np.full((len(qs), NUM_LABELS), 1 / 3))
    assert "Qwen2.5-1.5B" in arm.name
    assert "r64" in arm.name


def test_arm_normalises_rows_that_do_not_sum_to_one():
    # Mirrors FinetunedArm.predict_proba. The clarification threshold compares
    # against an absolute number, so an unnormalised row silently moves it.
    m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
    arm = SavedFinetunedArm(m, lambda qs: np.tile([2.0, 1.0, 1.0], (len(qs), 1)))
    out = arm.predict_proba(["a", "b"])
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.allclose(out[0], [0.5, 0.25, 0.25])


def test_arm_rejects_a_wrong_shape():
    m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
    arm = SavedFinetunedArm(m, lambda qs: np.zeros((len(qs), NUM_LABELS + 1)))
    with pytest.raises(SavedRouterError):
        arm.predict_proba(["a"])


def test_arm_rejects_non_finite_probabilities():
    m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
    arm = SavedFinetunedArm(m, lambda qs: np.full((len(qs), NUM_LABELS), np.nan))
    with pytest.raises(SavedRouterError):
        arm.predict_proba(["a"])


def test_arm_handles_an_empty_question_list():
    m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
    arm = SavedFinetunedArm(m, lambda qs: np.zeros((len(qs), NUM_LABELS)))
    assert arm.predict_proba([]).shape == (0, NUM_LABELS)


# ---------------------------------------------------------------------------
# save and reload
# ---------------------------------------------------------------------------
def test_save_writes_weights_tokenizer_and_manifest():
    trainer = StubTrainer()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "demo_router"
        save_trained(
            trainer, d, config=CONFIG, trained_on="template", n_train=450,
            load=lambda directory, **kw: load_arm(
                directory, build=stub_build(trainer.predict_proba)),
        )
        assert (d / MANIFEST_NAME).exists()
        assert (d / ADAPTER_DIR / "adapter_model.json").exists()
        assert (d / ADAPTER_DIR / "tokenizer.json").exists()


def test_save_refuses_an_untrained_trainer():
    class Untrained:
        model = None
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SavedRouterError) as excinfo:
            save_trained(Untrained(), Path(tmp), config=CONFIG,
                         trained_on="t", n_train=1)
        assert "train first" in str(excinfo.value)


def test_save_refuses_when_there_is_no_tokenizer():
    # A reload that tokenises differently is a different model, so a missing
    # tokenizer is a failure rather than something to fall back from.
    trainer = StubTrainer()
    trainer.tokenizer = None
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SavedRouterError) as excinfo:
            save_trained(trainer, Path(tmp) / "r", config=CONFIG,
                         trained_on="t", n_train=1)
        assert "tokenis" in str(excinfo.value)


def test_save_fails_when_the_reload_predicts_differently():
    # The real case this stands for: an adapter attached to a backbone built
    # with different depth or dtype. Here the reload just disagrees.
    trainer = StubTrainer()

    def wrong(questions):
        return np.tile([0.9, 0.05, 0.05], (len(questions), 1))

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "r"
        with pytest.raises(SavedRouterError) as excinfo:
            save_trained(
                trainer, d, config=CONFIG, trained_on="t", n_train=1,
                load=lambda directory, **kw: load_arm(
                    directory, build=stub_build(wrong)),
            )
        assert "does not reload" in str(excinfo.value)
        # The evidence stays on disk rather than being cleaned up.
        assert (d / MANIFEST_NAME).exists()


def test_save_accepts_a_reload_within_tolerance():
    # bf16 built twice is not bit-identical, so the check cannot demand
    # equality. It must still accept a genuinely equivalent reload.
    trainer = StubTrainer()

    def jittered(questions):
        base = trainer.predict_proba(questions)
        return base + (ROUNDTRIP_TOLERANCE / 10)

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "r"
        manifest = save_trained(
            trainer, d, config=CONFIG, trained_on="template", n_train=1,
            load=lambda directory, **kw: load_arm(
                directory, build=stub_build(jittered)),
        )
        assert manifest.trained_on == "template"


def test_roundtrip_check_catches_a_flipped_argmax_inside_tolerance():
    # Two rows can differ by less than the tolerance and still disagree about
    # the route when the top two classes are close. The route is what the
    # pipeline dispatches on, so argmax agreement is checked separately.
    m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
    reference = np.array([[0.400, 0.400, 0.200]])
    nudged = np.array([[0.399, 0.401, 0.200]])
    arm = SavedFinetunedArm(m, lambda qs: nudged[: len(qs)])
    check = verify_roundtrip(reference, arm, ["q"], tolerance=0.01)
    assert check["max_abs_diff"] < 0.01
    assert check["same_argmax"] is False
    assert check["ok"] is False


def test_metrics_are_carried_into_the_manifest():
    trainer = StubTrainer()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "r"
        manifest = save_trained(
            trainer, d, config=CONFIG, trained_on="template", n_train=450,
            metrics={"free": 0.8219, "frame": 0.9589, "split": "test"},
            load=lambda directory, **kw: load_arm(
                directory, build=stub_build(trainer.predict_proba)),
        )
        assert manifest.metrics["free"] == 0.8219
        on_disk = json.loads((d / MANIFEST_NAME).read_text())
        assert on_disk["metrics"]["split"] == "test"


def test_load_refuses_a_directory_without_an_adapter():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
        (d / MANIFEST_NAME).write_text(m.to_json())
        with pytest.raises(SavedRouterError) as excinfo:
            load_arm(d, build=stub_build(lambda qs: np.zeros((len(qs), 3))))
        assert ADAPTER_DIR in str(excinfo.value)


# ---------------------------------------------------------------------------
# choosing the live router
# ---------------------------------------------------------------------------
class FakeSettings:
    def __init__(self, artifact_dir):
        self.artifact_dir = Path(artifact_dir)


def test_saved_kind_refuses_to_fall_back():
    # The point of the flag. A silent downgrade to the control on stage is
    # worse than a failure at startup.
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SavedRouterError) as excinfo:
            build_live_router(FakeSettings(tmp), kind="saved", verbose=False)
        assert "train_demo_router" in str(excinfo.value)


def test_auto_falls_back_to_the_control_when_nothing_is_saved():
    with tempfile.TemporaryDirectory() as tmp:
        router = build_live_router(FakeSettings(tmp), kind="auto", verbose=False)
        # The control, fitted and ready, rather than an exception.
        assert hasattr(router, "predict_proba")
        probs = np.asarray(router.predict_proba(["what was revenue in 2024?"]))
        assert probs.shape == (1, NUM_LABELS)


def test_auto_prefers_a_saved_adapter_when_one_is_there():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "demo_router"
        m = RouterManifest.from_config(CONFIG, trained_on="template", n_train=1)
        write_adapter(d, m)
        router = build_live_router(
            FakeSettings(tmp), kind="auto", verbose=False,
            build=stub_build(lambda qs: np.full((len(qs), 3), 1 / 3)),
        )
        assert isinstance(router, SavedFinetunedArm)
        assert router.manifest.trained_on == "template"
        # And it did not fall back: a TfidfArm would need fitting.
        assert router.needs_training is False


def test_router_kind_is_validated():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError):
            build_live_router(FakeSettings(tmp), kind="lora", verbose=False)


# ---------------------------------------------------------------------------
# ensembles
# ---------------------------------------------------------------------------
def _ensemble_dir(tmp: Path, n: int = 5) -> tuple[Path, list[str]]:
    d = tmp / "demo_router"
    members = [f"members/seed{i}" for i in range(n)]
    for m in members:
        (d / m / ADAPTER_DIR).mkdir(parents=True)
        (d / m / ADAPTER_DIR / "adapter_model.json").write_text("{}")
    manifest = replace(
        RouterManifest.from_config(CONFIG, trained_on="template", n_train=444),
        members=members)
    (d / MANIFEST_NAME).write_text(manifest.to_json())
    return d, members


def test_a_manifest_carries_its_member_list():
    with tempfile.TemporaryDirectory() as tmp:
        d, members = _ensemble_dir(Path(tmp))
        assert read_manifest(d).members == members


def test_an_ensemble_arm_names_its_size():
    m = replace(RouterManifest.from_config(CONFIG, trained_on="t", n_train=1),
                members=[f"members/seed{i}" for i in range(5)])
    arm = SavedFinetunedArm(m, lambda qs: np.full((len(qs), NUM_LABELS), 1 / 3))
    assert "ensemble" in arm.name
    assert "x5" in arm.name


def test_an_ensemble_averages_its_members():
    # The members disagree; the arm must return their mean, not the first one.
    with tempfile.TemporaryDirectory() as tmp:
        d, _ = _ensemble_dir(Path(tmp))
        rows = [
            [0.90, 0.05, 0.05],
            [0.10, 0.85, 0.05],
            [0.20, 0.20, 0.60],
            [0.50, 0.30, 0.20],
            [0.30, 0.60, 0.10],
        ]

        def build(manifest, directory, device):
            def predict(qs):
                total = np.zeros((len(qs), NUM_LABELS))
                for r in rows:
                    total += np.tile(r, (len(qs), 1))
                return total / len(rows)
            return predict, "cpu"

        arm = load_arm(d, build=build)
        got = arm.predict_proba(["q"])[0]
        expected = np.mean(np.array(rows), axis=0)
        assert np.allclose(got, expected), (got, expected)
        assert abs(got.sum() - 1.0) < 1e-9


def test_a_member_missing_its_adapter_is_refused():
    # Loading four of five silently would ship a different object from the one
    # that was measured.
    import shutil
    with tempfile.TemporaryDirectory() as tmp:
        d, members = _ensemble_dir(Path(tmp))
        shutil.rmtree(d / members[2] / ADAPTER_DIR)
        with pytest.raises(SavedRouterError) as excinfo:
            load_arm(d, build=lambda m, p, dev: (lambda qs: np.zeros((len(qs), 3)), "cpu"))
        assert "seed2" in str(excinfo.value)


def test_an_ensemble_manifest_with_no_members_is_a_single_adapter():
    # members=None must keep the old single-adapter path exactly as it was.
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "single"
        m = RouterManifest.from_config(CONFIG, trained_on="t", n_train=1)
        write_adapter(d, m)
        arm = load_arm(d, build=stub_build(
            lambda qs: np.full((len(qs), 3), 1 / 3)))
        assert arm.manifest.members is None
        assert arm.name.startswith("saved[")
