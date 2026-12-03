"""Train/dev/test splitting.

Three strategies, and which one is used changes what a score means.

``random``
    Stratified by label. The default for carving a dev set out of training data.
    On a templated corpus it is *optimistic*: the same template appears on both
    sides, so a model can score well by recognising the template rather than the
    question type.

``template_disjoint``
    No template id appears on both sides, held out per label. The honest proxy
    for generalisation while the hand-written test set is still being built, and
    the gap against ``random`` measures how much of the score is template
    memorisation.

``template_disjoint_balanced``
    The same, but holding out templates per (label, difficulty) cell rather than
    per label. Prefer this one for anything whose per-difficulty numbers get
    reported. See below.

The reason this module exists at all is that a templated training set plus a
random split is the standard way to accidentally report a meaningless 99%. The
hand-written 150-question test set remains the number that goes in the write-up;
template-disjoint splitting is what makes the weeks before it exists useful
rather than self-congratulatory.

WHY THE BALANCED VARIANT EXISTS
-------------------------------
``template_disjoint`` stratifies by label only, so how many *contrastive*
templates land in dev is luck. Measured over five seeds, the contrastive dev
subset came out at 60, 17, 59, 33 and 59 examples. On seed 1 the contrastive
accuracy is therefore measured on 17 examples, where one example moves the score
by 5.9 points.

The damage is quantitative. ``scripts/eval_sizes.py`` compares the observed
per-seed sd against the binomial floor for that subset size:

    contrastive: observed sd 0.1150 vs binomial floor 0.0390 (ratio 2.95)

Nearly three times the irreducible noise, all of it from split composition. That
is why every paired comparison on the contrastive subset came back spanning
zero -- the effect was being measured against variance that had nothing to do
with the thing under test.

The cause is visible in the template counts. There are 25 contrastive templates
in uneven cells -- 13 hybrid, 6 numeric, 6 textual -- so holding out a fifth of
each *label's* templates can easily hold out none of a label's contrastive ones.
Holding out a fifth of each (label, difficulty) cell instead puts 3 + 1 + 1
contrastive templates in dev on every seed, by construction.

This is a separate strategy rather than a fix to the existing one on purpose.
Changing ``template_disjoint`` in place would silently invalidate every record
already in ``artifacts/runs/`` and make the registry's history meaningless.
Keeping both means the variance reduction is itself measurable.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from chartgen.router.datagen import Example


@dataclass
class Split:
    train: list[Example]
    dev: list[Example]
    strategy: str
    seed: int

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "dev": len(self.dev)}

    def label_balance(self) -> dict[str, dict[str, int]]:
        def counts(rows: list[Example]) -> dict[str, int]:
            out: dict[str, int] = defaultdict(int)
            for r in rows:
                out[r.label] += 1
            return dict(sorted(out.items()))

        return {"train": counts(self.train), "dev": counts(self.dev)}


def stratified_split(
    examples: list[Example], dev_fraction: float = 0.2, seed: int = 0
) -> Split:
    """Stratified by label so both sides keep the class balance."""
    rng = random.Random(seed)
    by_label: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(ex)

    train: list[Example] = []
    dev: list[Example] = []
    for label in sorted(by_label):
        rows = by_label[label][:]
        rng.shuffle(rows)
        n_dev = max(1, round(len(rows) * dev_fraction)) if rows else 0
        dev.extend(rows[:n_dev])
        train.extend(rows[n_dev:])
    rng.shuffle(train)
    rng.shuffle(dev)
    return Split(train=train, dev=dev, strategy="random", seed=seed)


def _template_holdout_split(
    examples: list[Example],
    dev_fraction: float,
    seed: int,
    strategy: str,
    cell_of,
) -> Split:
    """Hold out whole templates, a fraction of each stratification cell.

    ``cell_of`` maps an Example to the cell its template belongs to. Templates
    are held out within cells rather than globally so that an unlucky draw
    cannot empty a cell out of dev entirely.

    The rng is consumed in a fixed order -- cells in sorted order, each
    ``sorted()`` then shuffled, then train and dev -- so a given (strategy,
    seed) always produces the same split. The label-only strategy's draw order
    is unchanged from before this helper was factored out, which is what keeps
    records already in ``artifacts/runs/`` reproducible.
    """
    rng = random.Random(seed)

    templates_by_cell: dict[object, list[str]] = defaultdict(list)
    for ex in examples:
        cell = cell_of(ex)
        if ex.template_id not in templates_by_cell[cell]:
            templates_by_cell[cell].append(ex.template_id)

    held_out: set[str] = set()
    for cell in sorted(templates_by_cell, key=lambda c: str(c)):
        tpls = sorted(templates_by_cell[cell])
        rng.shuffle(tpls)
        n_hold = max(1, round(len(tpls) * dev_fraction))
        if n_hold >= len(tpls):
            raise ValueError(
                f"cell {cell!r} has only {len(tpls)} templates; "
                f"dev_fraction={dev_fraction} would hold out all of them"
            )
        held_out.update(tpls[:n_hold])

    train = [e for e in examples if e.template_id not in held_out]
    dev = [e for e in examples if e.template_id in held_out]
    rng.shuffle(train)
    rng.shuffle(dev)
    split = Split(train=train, dev=dev, strategy=strategy, seed=seed)
    # Guard the invariant rather than trusting the construction above.
    overlap = {e.template_id for e in train} & {e.template_id for e in dev}
    if overlap:
        raise AssertionError(f"template leak across split: {sorted(overlap)}")
    if not dev or not train:
        raise ValueError(
            f"{strategy} with dev_fraction={dev_fraction} produced "
            f"train={len(train)} dev={len(dev)}; one side is empty"
        )
    return split


def template_disjoint_split(
    examples: list[Example], dev_fraction: float = 0.25, seed: int = 0
) -> Split:
    """Hold out whole templates, per label, so neither side shares a template.

    Stratified by label only, which means the difficulty mix in dev is left to
    chance. Prefer ``template_disjoint_balanced_split`` for anything that
    reports per-difficulty numbers; this one is kept so existing run records
    stay reproducible and comparable.
    """
    return _template_holdout_split(
        examples, dev_fraction, seed, "template_disjoint",
        cell_of=lambda e: e.label,
    )


def template_disjoint_balanced_split(
    examples: list[Example], dev_fraction: float = 0.25, seed: int = 0
) -> Split:
    """Template-disjoint, stratified by (label, difficulty).

    Difficulty is a property of the template, not of the instance, so holding
    out a fraction of each (label, difficulty) cell makes the dev set's
    difficulty mix identical on every seed instead of leaving it to the draw.
    That removes the composition variance documented in the module docstring,
    which was ~3x the irreducible binomial noise on the contrastive subset.

    Note this is NOT comparable with ``template_disjoint`` records: it is a
    different dev set. Run it as its own experiment.
    """
    return _template_holdout_split(
        examples, dev_fraction, seed, "template_disjoint_balanced",
        cell_of=lambda e: (e.label, e.difficulty),
    )


def make_split(
    examples: list[Example],
    strategy: str = "random",
    dev_fraction: float = 0.2,
    seed: int = 0,
) -> Split:
    if strategy == "random":
        return stratified_split(examples, dev_fraction, seed)
    if strategy == "template_disjoint":
        return template_disjoint_split(examples, dev_fraction, seed)
    if strategy == "template_disjoint_balanced":
        return template_disjoint_balanced_split(examples, dev_fraction, seed)
    raise ValueError(
        f"unknown split strategy {strategy!r}; expected "
        f"random|template_disjoint|template_disjoint_balanced"
    )


def subsample(
    examples: list[Example], n: int, seed: int = 0, stratified: bool = True
) -> list[Example]:
    """Take ``n`` examples for the training-set-size sweep.

    Stratified by default: an unstratified subsample at n=50 can skew the class
    balance badly enough to dominate the result being measured.
    """
    if n >= len(examples):
        return list(examples)
    rng = random.Random(seed)
    if not stratified:
        rows = list(examples)
        rng.shuffle(rows)
        return rows[:n]

    by_label: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(ex)
    labels = sorted(by_label)
    per = n // len(labels)
    remainder = n - per * len(labels)

    out: list[Example] = []
    for i, label in enumerate(labels):
        rows = by_label[label][:]
        rng.shuffle(rows)
        take = per + (1 if i < remainder else 0)
        out.extend(rows[:take])
    rng.shuffle(out)
    return out
