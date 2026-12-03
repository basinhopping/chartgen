"""The three route classes.

These definitions are the contract the whole system hangs off: the dataset
generator assigns them, the router predicts them, the orchestrator dispatches on
them, and the oracle ablation substitutes the true one. They are written out in
prose here because the hand-labelled test set has to be annotated against the
same rule a human would apply, and "I'll know it when I see it" does not survive
150 questions.

The deciding question is *what evidence answers this*, not what the question is
about:

    NUMERIC  -- answerable from the reported figures alone.
    TEXTUAL  -- answerable from the narrative sections alone.
    HYBRID   -- needs both, and neither half alone is an answer.

A question that merely mentions a number ("what did they say about the 3% dip")
is TEXTUAL if the narrative contains the answer. A question that mentions a
narrative topic ("what was their R&D expense") is NUMERIC if a figure answers it.
That asymmetry is the whole point of the task and is why keyword matching is not
a solution.
"""

from __future__ import annotations

from enum import Enum


class RouteLabel(str, Enum):
    NUMERIC = "numeric"
    TEXTUAL = "textual"
    HYBRID = "hybrid"

    @property
    def index(self) -> int:
        return LABEL_ORDER.index(self)


#: Fixed order. Every confusion matrix, probability vector and saved head depends
#: on this never being reordered; appending would invalidate every cached head.
LABEL_ORDER: tuple[RouteLabel, ...] = (
    RouteLabel.NUMERIC,
    RouteLabel.TEXTUAL,
    RouteLabel.HYBRID,
)

LABEL_NAMES: tuple[str, ...] = tuple(label.value for label in LABEL_ORDER)

NUM_LABELS = len(LABEL_ORDER)


DEFINITIONS: dict[RouteLabel, str] = {
    RouteLabel.NUMERIC: (
        "Answerable entirely from reported figures. Single values, time series, "
        "cross-company comparisons, growth rates, rankings and anything else that "
        "resolves to a query over the annual metrics. Mentioning a narrative "
        "subject does not make it textual if a figure is the answer."
    ),
    RouteLabel.TEXTUAL: (
        "Answerable entirely from the narrative sections (Risk Factors, MD&A). "
        "What the company says, claims, warns about, attributes something to, or "
        "how it characterises its position. Mentioning a metric name does not make "
        "it numeric if the answer is prose."
    ),
    RouteLabel.HYBRID: (
        "Needs both sources, and neither alone is a complete answer. Typically a "
        "figure that has to be explained, a narrative claim that has to be checked "
        "against the numbers, or a trend paired with management's account of it."
    ),
}


def label_from_str(value: str) -> RouteLabel:
    """Parse a label, tolerating case and surrounding whitespace.

    Used for the hand-annotated test set and for parsing the prompted arm's
    free-text answer, where the model may reply ``"Numeric"`` or ``" hybrid\\n"``.
    """
    key = value.strip().lower()
    for label in LABEL_ORDER:
        if key == label.value:
            return label
    raise ValueError(f"unknown route label {value!r}; expected one of {LABEL_NAMES}")
