"""Turn template questions into naturally phrased ones, with the label kept.

WHY
---
Every result in this project is shadowed by one number. A question phrased the
way the generator phrases it routes about 23 points better than the same
question phrased the way a person would type it (``findings/009``:
frame 0.9387, free 0.7072, gap +0.2315, 25 of 25 seeds). Four arms and a LoRA
grid later, nothing has closed it. The best configuration narrowed it from
0.2315 to 0.2091.

The reason is a domain shift, not a weak model. The router trains on 93
templates and is tested on natural phrasing, so it learns whatever separates the
templates, and ``findings/003`` showed what that is: the syntactic frame, not
the content. Quadrupling the content vocabulary did not move a bag-of-words
control, because the control was never using content words.

Which says what more data would and would not buy. More 10-K filings give more
companies, metrics and risk topics, meaning more *fill values* for the same 93
frames. That feeds the part already shown not to matter. What the router has
never seen is **variety of phrasing**, and that is what this module makes.

HOW
---
An instruction-tuned model rewrites each generated question several times "the
way a person would type it", keeping what the question asks for identical. The
rewrites become training examples with ``source="natural"`` and the original's
label.

THE OBVIOUS RISK, AND WHAT IS DONE ABOUT IT
-------------------------------------------
A generated corpus can trade one leak for another. If the rewriter opens every
numeric question with "How much" and every textual one with "What does", the
natural corpus has its own frame leak and training on it teaches a new shortcut
rather than removing the old one. So:

1. ``audit`` measures how much the opening predicts the label, as the
   normalised mutual information between a question's opening signature and its
   label. Template corpora score high. A natural corpus that also scores high
   has not solved anything, and the audit says so before any GPU time is spent
   training on it.
2. ``rebalance`` caps how often any one opening signature may appear under a
   single label, which removes the leak mechanically rather than by trusting the
   prompt. The hand-written test set gets this property by construction, each
   opening appearing exactly once per label; this is the same idea applied to a
   corpus too large to curate by hand.
3. ``is_acceptable`` rejects rewrites that kept the template's frame, so a
   rewrite that changed nothing cannot be counted as variety.

Label preservation cannot be checked mechanically here, and pretending
otherwise would be worse than admitting it. The experiment is its own check: if
the rewriter corrupted labels, training on natural phrasing makes accuracy on
the hand-written set go DOWN, not up. That is a falsifiable prediction, and it
is the point of running the three training conditions rather than assuming this
works.

The generator is behind a protocol with a torch-free fake, so the filtering,
dedup, rebalancing and audit logic is all testable without a GPU. Only
``LocalParaphraser`` needs the node.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol, Sequence

from chartgen.router.datagen import Example
from chartgen.router.labels import LABEL_NAMES

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParaphraseConfig:
    """Settings for one paraphrasing pass.

    Frozen and validated, for the same reason ``FinetuneConfig`` is: a run that
    takes hours should refuse an impossible setting in the first second rather
    than at the end.
    """

    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    #: Rewrites requested per source question.
    n_per_example: int = 5
    #: Higher than a typical generation temperature on purpose. The product
    #: here is variety; a low temperature returns five near-identical rewrites
    #: and the dedup pass then throws four of them away.
    temperature: float = 0.95
    top_p: float = 0.95
    max_new_tokens: int = 96
    batch_size: int = 32
    #: Cap on how often one opening signature may appear under a single label.
    #: See ``rebalance``.
    max_per_signature_label: int = 12
    #: Tokens of the question used as its opening signature.
    signature_tokens: int = 3
    #: An opening must appear under at least this many labels to be kept, and
    #: is then equalised across them. 3 drives the opening/label leak to zero
    #: by construction. See ``rebalance``.
    require_labels: int = 3
    seed: int = 0

    def validate(self) -> ParaphraseConfig:
        if self.n_per_example < 1:
            raise ValueError(f"n_per_example must be >= 1, got {self.n_per_example}")
        if not 0.0 < self.temperature <= 2.0:
            raise ValueError(f"temperature out of range: {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p out of range: {self.top_p}")
        if self.max_new_tokens < 16:
            raise ValueError(
                f"max_new_tokens={self.max_new_tokens} truncates mid-question"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_per_signature_label < 1:
            raise ValueError("max_per_signature_label must be >= 1")
        if self.signature_tokens < 1:
            raise ValueError("signature_tokens must be >= 1")
        if not 1 <= self.require_labels <= 3:
            raise ValueError(
                f"require_labels must be 1, 2 or 3, got {self.require_labels}"
            )
        return self

    def tag(self) -> str:
        return (f"{self.model_name.split('/')[-1]}|n{self.n_per_example}"
                f"-t{self.temperature}-cap{self.max_per_signature_label}"
                f"-req{self.require_labels}")


# ---------------------------------------------------------------------------
# the prompt
# ---------------------------------------------------------------------------

PARAPHRASE_SYSTEM = """\
You are a person typing a question into a search box about a company's annual \
report. You are not an assistant and you are not being polite. You are in a \
hurry.

Write the question the way you would actually type it. Lowercase is fine. \
Dropping the question mark is fine. Abbreviations are fine. Sentence fragments \
are fine.

NEVER start with any of these:
  "Can you provide"      "Could you please"     "Could you provide"
  "Can you tell me"      "I would like to"      "Would you be able to"
  "Please provide"       "I am interested in"   "May I ask"
Those are how an assistant writes, not how a person types. A rewrite that \
starts with one of them is wrong even if everything else is right.

Start instead with things like: "ok so", "whats", "hows", "any idea", "need", \
"quick q", "wondering", "trying to find", "cant find", "do they", "did they", \
"how come", "where does it say", "looking at", "for <company>", or just launch \
straight into the question with no opening at all.

Two rules you must not break:

1. KEEP WHAT IS BEING ASKED FOR IDENTICAL. If the original asks only for \
figures, the rewrite asks only for figures. If it asks what the filing says or \
how management describes something, the rewrite asks only that. If it asks for \
both a figure and an explanation, the rewrite asks for both. Never add a \
request for numbers to a question that did not want numbers, and never drop \
the numbers from one that did.

2. DO NOT REUSE THE ORIGINAL'S WORDING OR SHAPE. Change the opening, the word \
order and the register. Keep the company, metric, year and topic names.

Make every rewrite start differently from the others. Output one rewrite per \
line, nothing else: no numbering, no quotes, no commentary.

Example. Original: "What was Apple's revenue in 2024?"
Good rewrites:
whats apple revenue for 2024
apple 2024 top line, how much
need apple's 2024 revenue number
ok so how much did apple bring in during 2024
2024 revenue for apple?"""


def build_prompt(example: Example, n: int) -> list[dict[str, str]]:
    """Chat messages asking for ``n`` rewrites of one question."""
    return [
        {"role": "system", "content": PARAPHRASE_SYSTEM},
        {"role": "user", "content":
            f"Rewrite this question {n} different ways:\n\n{example.question}"},
    ]


# ---------------------------------------------------------------------------
# the generator, behind a protocol
# ---------------------------------------------------------------------------


class Paraphraser(Protocol):
    """Anything that turns chat message lists into completion strings.

    A protocol so the whole pipeline around it is testable with no torch, no
    weights and no network. ``findings`` has three entries caused by code that
    could only be exercised on the node, which is a bad place to find a bug.
    """

    def complete(self, batches: Sequence[list[dict[str, str]]]) -> list[str]:
        ...


@dataclass
class FakeParaphraser:
    """Deterministic stand-in. Returns canned rewrites built from the input.

    Used by the tests and by ``--dry-run``, so a pipeline change can be
    verified end to end in a second without a GPU.
    """

    n_per_example: int = 5
    #: Set to simulate a rewriter that leaks the label through its opening, so
    #: the audit and rebalance paths can be tested against the failure they
    #: exist to catch.
    leak_label: bool = False
    calls: int = 0

    def complete(self, batches: Sequence[list[dict[str, str]]]) -> list[str]:
        out = []
        for msgs in batches:
            self.calls += 1
            src = msgs[-1]["content"].split("\n\n", 1)[-1].strip()
            lines = []
            for i in range(self.n_per_example):
                if self.leak_label:
                    # One opening per label: exactly the leak to detect.
                    low = src.lower()
                    if "what does" in low or "describe" in low or "risks" in low:
                        lines.append(f"what does the filing say about {src} v{i}")
                    else:
                        lines.append(f"how much was {src} v{i}")
                else:
                    openers = ["ok so", "quick q", "do you know", "i need", "any idea"]
                    lines.append(f"{openers[i % len(openers)]} {src.lower()} v{i}")
            out.append("\n".join(lines))
        return out


class LocalParaphraser:
    """Real generator, on the node. Imports torch lazily.

    Left deliberately thin: batching, chat templating and decoding, and nothing
    else. Every decision worth testing lives in the pure functions below.
    """

    def __init__(self, config: ParaphraseConfig):
        self.config = config.validate()
        self._model = None
        self._tok = None

    def _build(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.config.model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        # Left padding for generation. With right padding a batched generate
        # continues from pad tokens for every sequence shorter than the longest
        # and returns fluent nonsense, which is the kind of bug that produces a
        # corpus rather than an error.
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        self._tok, self._model = tok, model

    def complete(self, batches: Sequence[list[dict[str, str]]]) -> list[str]:
        import torch

        self._build()
        tok, model, cfg = self._tok, self._model, self.config
        texts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in batches
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=512)
        if torch.cuda.is_available():
            enc = {k: v.cuda() for k, v in enc.items()}
        # Seed the sampler. Without this, generation is non-deterministic and a
        # corpus cannot be rebuilt, which matters more than it sounds: when the
        # leaky control corpus was lost on 2026-11-27, it could not be
        # regenerated identically, so the fine-tuned arm measured on a rebuild
        # would not have been comparable to the frozen arms measured on the
        # original. A corpus that costs GPU time to make should be
        # reproducible from its config.
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_new_tokens=cfg.max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        # Slice off the prompt by length, which is safe only because padding is
        # on the left and every row therefore shares one prompt width.
        width = enc["input_ids"].shape[1]
        return [tok.decode(row[width:], skip_special_tokens=True) for row in out]


# ---------------------------------------------------------------------------
# cleaning and acceptance
# ---------------------------------------------------------------------------

#: Shapes a model reaches for when asked for a list, none of which belong in a
#: question. Stripped rather than rejected: the rewrite after the bullet is
#: usually fine.
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*")
_WRAPPING_QUOTES = re.compile(r'^["\'“‘]+|["\'”’]+$')

#: Frames lifted straight from the generator's templates. A "rewrite" that
#: still opens this way is the template, so counting it as natural phrasing
#: would inflate the variety this module exists to create.
TEMPLATE_FRAMES = (
    r"^what was .+'s .+ in \d{4}\??$",
    r"^show .+ from \d{4} to \d{4}$",
    r"^plot .+ over the last \d+ years$",
    r"^summarize .+'s main risk factors$",
    r"^what risks does .+ cite about",
    r"^how does .+ describe its competitive position",
    r"^compare .+ between .+ and .+ in \d{4}$",
    r"^rank companies by",
    r"^give me a bar chart of",
    r"^year over year change in",
)
_TEMPLATE_FRAME_RES = tuple(re.compile(p, re.IGNORECASE) for p in TEMPLATE_FRAMES)

#: Phrases a chat model emits around its answer rather than as the answer.
_META_MARKERS = (
    "here are", "here's", "sure,", "sure!", "certainly", "rewrite", "rewritten",
    "version 1", "as requested", "i hope", "let me know", "note that",
    "original:", "paraphrase",
)


def clean(line: str) -> str:
    """Normalise one generated line into a bare question, or "" to drop it."""
    text = line.strip()
    text = _LIST_PREFIX.sub("", text)
    text = _WRAPPING_QUOTES.sub("", text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def is_acceptable(text: str, source: Example | None = None,
                  *, min_len: int = 12, max_len: int = 220) -> tuple[bool, str]:
    """Judge one cleaned rewrite. Returns ``(ok, reason)``.

    The reason is returned rather than logged so callers can report a histogram
    of rejection causes. A filter that drops 60% of its input for an unknown
    reason is a filter nobody can tune.
    """
    if not text:
        return False, "empty"
    if len(text) < min_len:
        return False, "too_short"
    if len(text) > max_len:
        return False, "too_long"
    low = text.lower()
    if any(m in low for m in _META_MARKERS):
        return False, "model_meta"
    if "\n" in text:
        return False, "multiline"
    # A rewrite that is the original is not a rewrite.
    if source is not None and low == source.question.strip().lower():
        return False, "identical_to_source"
    if any(r.match(text) for r in _TEMPLATE_FRAME_RES):
        return False, "template_frame"
    # Needs at least a few words, or it carries no phrasing at all.
    if len(low.split()) < 4:
        return False, "too_few_words"
    # There is deliberately NO "does this look like a question" check.
    #
    # The first version of this function required a question mark or an
    # interrogative opening, and it rejected 11 of the 75 hand-written free
    # questions: "For Apple, I just need the gross profit numbers year by
    # year", "About Apple: read me the part where they hedge on China", "I'm
    # trying to figure out what Broadcom's net income was last year". Those are
    # precisely the phrasings this module exists to produce. A filter that
    # drops the target distribution is worse than no filter, and the checks
    # above (model chatter, length, template frames) already remove the things
    # actually worth removing.
    return True, "ok"


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------

_PUNCT = re.compile(r"[^\w\s]")


def normalise_for_dedup(text: str) -> str:
    """Key for near-duplicate detection: lowercased, depunctuated, sorted words.

    Sorting the words catches reorderings of the same bag, which is the common
    near-duplicate from a sampled rewriter ("Apple revenue 2024 what was" vs
    "what was Apple's revenue in 2024"). It over-merges in principle, since two
    genuinely different questions can share a word bag, but on a corpus built
    from one source question per group that trade is worth making.
    """
    low = _PUNCT.sub(" ", text.lower())
    # Drop one-character tokens. Depunctuating "Apple's" leaves a stray "s",
    # which would otherwise stop "what was Apple's revenue" from deduping
    # against "Apple revenue what was" even though they are the same question.
    # Over-merging risk is negligible: a one-letter word carries no content
    # here, and the corpus is grouped by source question anyway.
    words = [w for w in low.split() if len(w) > 1]
    return " ".join(sorted(words))


def dedupe(examples: Sequence[Example]) -> tuple[list[Example], int]:
    """Drop exact and near duplicates, keeping first occurrence. Returns count."""
    seen_exact: set[str] = set()
    seen_norm: set[str] = set()
    out: list[Example] = []
    dropped = 0
    for ex in examples:
        exact = ex.question.strip().lower()
        norm = normalise_for_dedup(ex.question)
        if exact in seen_exact or norm in seen_norm:
            dropped += 1
            continue
        seen_exact.add(exact)
        seen_norm.add(norm)
        out.append(ex)
    return out, dropped


# ---------------------------------------------------------------------------
# the leak check, which is the point
# ---------------------------------------------------------------------------


def signature(text: str, n_tokens: int = 3) -> str:
    """The question's opening, as its first ``n_tokens`` normalised words."""
    low = _PUNCT.sub(" ", text.lower())
    return " ".join(low.split()[:n_tokens])


def opening_label_nmi(examples: Sequence[Example], n_tokens: int = 3) -> float:
    """Normalised mutual information between opening signature and label.

    0.0 means the opening says nothing about the label, which is the property
    the hand-written free half has by construction and the property a training
    corpus needs if the router is to be forced to read the question. 1.0 means
    the opening determines the label, which is the leak ``findings/003`` found
    in the templates.

    Normalised by the label entropy, so the number answers "what fraction of
    what there is to know about the label is already in the opening" rather
    than depending on corpus size.
    """
    if not examples:
        return 0.0
    labels = [e.label for e in examples]
    sigs = [signature(e.question, n_tokens) for e in examples]
    n = len(examples)

    p_label = Counter(labels)
    p_sig = Counter(sigs)
    joint = Counter(zip(sigs, labels))

    h_label = -sum((c / n) * math.log(c / n) for c in p_label.values() if c)
    if h_label <= 0:
        return 0.0
    mi = 0.0
    for (sg, lab), c in joint.items():
        p_xy = c / n
        p_x = p_sig[sg] / n
        p_y = p_label[lab] / n
        if p_xy > 0:
            mi += p_xy * math.log(p_xy / (p_x * p_y))
    return max(0.0, min(1.0, mi / h_label))


def rebalance(examples: Sequence[Example], config: ParaphraseConfig
              ) -> tuple[list[Example], dict[str, int]]:
    """Make the opening uninformative about the label, mechanically.

    THREE STEPS, AND THE FIRST ONE IS THE IMPORTANT ONE.

    1. **Require each opening under several labels, then equalise it.** An
       opening kept 4 times under numeric and never under the others still
       predicts the label perfectly. Capping does not fix that: a cap bounds
       how often an opening appears under ONE label and says nothing about the
       others. On 2026-11-26 the 1.5B rewriter produced a corpus where the cap
       was working exactly as designed, 10 per opening per label, and the
       audit still failed at 63.9% because the long tail of openings each
       appeared under a single label. So any opening present under fewer than
       ``require_labels`` labels is dropped outright, and the rest are
       truncated to their smallest per-label count. After this an opening
       carries no label information at all, which is how the hand-written set
       reaches exactly 0.0000.

    2. **Cap** what survives, so no single opening dominates the corpus even
       when it is label-neutral. Variety matters separately from leakage.

    3. **Balance the classes**, because a training set whose label priors
       shift is not comparable to the one it is compared against.
    """
    # 1. cross-label presence, then equalise within each opening.
    by_sig: dict[str, dict[str, list[Example]]] = defaultdict(
        lambda: defaultdict(list))
    for ex in examples:
        by_sig[signature(ex.question, config.signature_tokens)][ex.label].append(ex)

    equalised: list[Example] = []
    dropped_single_label = 0
    dropped_equalise = 0
    for sig, per_label in by_sig.items():
        present = [lab for lab in LABEL_NAMES if per_label.get(lab)]
        if len(present) < config.require_labels:
            dropped_single_label += sum(len(v) for v in per_label.values())
            continue
        take = min(len(per_label[lab]) for lab in present)
        for lab in present:
            equalised.extend(per_label[lab][:take])
            dropped_equalise += len(per_label[lab]) - take

    # 2. the cap.
    kept_by_sig_label: Counter = Counter()
    kept: list[Example] = []
    dropped_cap = 0
    for ex in equalised:
        key = (signature(ex.question, config.signature_tokens), ex.label)
        if kept_by_sig_label[key] >= config.max_per_signature_label:
            dropped_cap += 1
            continue
        kept_by_sig_label[key] += 1
        kept.append(ex)

    by_label: dict[str, list[Example]] = defaultdict(list)
    for ex in kept:
        by_label[ex.label].append(ex)
    present = [lab for lab in LABEL_NAMES if by_label.get(lab)]
    if not present:
        return [], {"dropped_single_label": dropped_single_label,
                    "dropped_equalise": dropped_equalise,
                    "dropped_cap": dropped_cap, "dropped_balance": 0}
    floor = min(len(by_label[lab]) for lab in present)

    # Truncate ROUND-ROBIN across openings, not by taking the first N.
    #
    # Taking the first N undoes the equalisation that step 1 just performed: it
    # removes whole openings from one label while leaving them in another,
    # which puts the leak straight back. A test with four openings and an
    # uneven class distribution reduced to a single surviving opening that way,
    # and it only scored NMI 0.0000 because one opening cannot carry
    # information. Cycling takes from every opening evenly instead, so the
    # per-label counts stay matched within each opening.
    balanced: list[Example] = []
    for lab in present:
        groups: dict[str, list[Example]] = defaultdict(list)
        for ex in by_label[lab]:
            groups[signature(ex.question, config.signature_tokens)].append(ex)
        order = sorted(groups)
        picked: list[Example] = []
        idx = 0
        while len(picked) < floor:
            progressed = False
            for sig in order:
                if idx < len(groups[sig]):
                    picked.append(groups[sig][idx])
                    progressed = True
                    if len(picked) == floor:
                        break
            if not progressed:
                break
            idx += 1
        balanced.extend(picked)
    dropped_balance = len(kept) - len(balanced)

    # Restore a stable order so the corpus file is reproducible.
    balanced.sort(key=lambda e: (e.label, e.question))
    return balanced, {
        "dropped_single_label": dropped_single_label,
        "dropped_equalise": dropped_equalise,
        "dropped_cap": dropped_cap,
        "dropped_balance": dropped_balance,
    }


#: Signature lengths the audit reports. One number is not enough: the measure
#: depends on how many words count as "the opening", and a 3-word signature
#: cuts into the body of a question whose opening is short. The hand-written
#: free half scores 0.27 at 3 tokens and far less at 2, purely for that reason,
#: despite each of its openings appearing exactly once per label. Reporting a
#: curve makes that visible instead of letting one arbitrary choice stand in
#: for the property.
SIGNATURE_LENGTHS = (2, 3, 4, 6)


def handwritten_free_floor(n_tokens: int = 3) -> float:
    """NMI of the hand-written free half, the best a curated set achieves.

    The reference point for judging a generated corpus. That half is built so
    each opening appears exactly once per label, so whatever it scores is the
    floor this measure can reach at that signature length, not zero. Comparing
    a natural corpus against zero would condemn every corpus including a
    perfect one.
    """
    from chartgen.router.handwritten import questions as _hw

    rows = [
        Example(question=q.question, label=q.label, template_id=q.origin,
                difficulty="na")
        for q in _hw(phrasing="free")
    ]
    return opening_label_nmi(rows, n_tokens)


def audit(natural: Sequence[Example], template: Sequence[Example] | None = None,
          n_tokens: int = 3) -> dict[str, object]:
    """Diagnostics deciding whether a natural corpus is worth training on.

    The headline is ``opening_label_nmi`` against the template corpus's. A
    natural corpus whose openings predict the label as well as the templates'
    do has swapped one shortcut for another, and training on it would teach the
    router a new trick rather than remove an old one.
    """
    out: dict[str, object] = {
        "n": len(natural),
        "by_label": dict(sorted(Counter(e.label for e in natural).items())),
        "opening_label_nmi": round(opening_label_nmi(natural, n_tokens), 4),
        "n_distinct_openings": len({signature(e.question, n_tokens)
                                    for e in natural}),
        "mean_chars": round(
            sum(len(e.question) for e in natural) / max(1, len(natural)), 1),
        "mean_words": round(
            sum(len(e.question.split()) for e in natural) / max(1, len(natural)), 2),
    }
    sig_counts = Counter(signature(e.question, n_tokens) for e in natural)
    out["top_openings"] = sig_counts.most_common(10)
    out["frac_in_top_10_openings"] = round(
        sum(c for _, c in sig_counts.most_common(10)) / max(1, len(natural)), 4)

    # The curve, plus the curated floor and the template ceiling at each
    # length, so the number can be read against both ends rather than alone.
    curve: dict[str, dict[str, float]] = {}
    for n in SIGNATURE_LENGTHS:
        row = {
            "natural": round(opening_label_nmi(natural, n), 4),
            "handwritten_free_floor": round(handwritten_free_floor(n), 4),
        }
        if template:
            row["template"] = round(opening_label_nmi(template, n), 4)
            row["reduction_vs_template"] = round(
                row["template"] - row["natural"], 4)
            # How far from the template toward the curated floor, as a
            # fraction. 1.0 means as leak-free as the hand-curated set.
            span = row["template"] - row["handwritten_free_floor"]
            if span > 1e-9:
                row["fraction_of_gap_closed"] = round(
                    (row["template"] - row["natural"]) / span, 4)
        curve[f"n{n}"] = row
    out["nmi_by_signature_length"] = curve

    if template:
        t_nmi = opening_label_nmi(template, n_tokens)
        out["template_opening_label_nmi"] = round(t_nmi, 4)
        out["nmi_reduction"] = round(t_nmi - out["opening_label_nmi"], 4)
    out["handwritten_free_floor"] = round(handwritten_free_floor(n_tokens), 4)
    return out


# ---------------------------------------------------------------------------
# the pass
# ---------------------------------------------------------------------------


@dataclass
class ParaphraseResult:
    examples: list[Example]
    stats: dict[str, object] = field(default_factory=dict)
    #: Everything that survived cleaning, filtering and dedup, BEFORE
    #: rebalancing. Kept so a caller can re-apply ``rebalance`` at a different
    #: strictness without paying for generation again, which on a real model is
    #: the expensive part by orders of magnitude.
    deduped: list[Example] = field(default_factory=list)


def paraphrase_corpus(
    sources: Sequence[Example],
    paraphraser: Paraphraser,
    config: ParaphraseConfig,
    *,
    progress: bool = False,
) -> ParaphraseResult:
    """Rewrite every source question, then clean, filter, dedupe and rebalance.

    Returns the surviving examples with ``source="natural"``, plus statistics
    including a histogram of rejection reasons, so a disappointing yield can be
    diagnosed instead of guessed at.
    """
    config = config.validate()
    reasons: Counter = Counter()
    raw_lines = 0
    produced: list[Example] = []

    prompts = [build_prompt(ex, config.n_per_example) for ex in sources]
    for start in range(0, len(prompts), config.batch_size):
        chunk = prompts[start:start + config.batch_size]
        chunk_sources = sources[start:start + config.batch_size]
        completions = paraphraser.complete(chunk)
        if len(completions) != len(chunk):
            raise RuntimeError(
                f"paraphraser returned {len(completions)} completions for "
                f"{len(chunk)} prompts; batching is broken"
            )
        for src, completion in zip(chunk_sources, completions):
            for line in completion.splitlines():
                raw_lines += 1
                text = clean(line)
                ok, reason = is_acceptable(text, src)
                reasons[reason] += 1
                if not ok:
                    continue
                produced.append(Example(
                    question=text,
                    label=src.label,
                    template_id=src.template_id,
                    difficulty=src.difficulty,
                    source="natural",
                    meta={"from": src.question, "model": config.model_name},
                ))
        if progress:
            done = min(start + config.batch_size, len(prompts))
            print(f"  paraphrased {done}/{len(prompts)} sources, "
                  f"{len(produced)} kept", flush=True)

    deduped, n_dup = dedupe(produced)
    balanced, drops = rebalance(deduped, config)

    stats: dict[str, object] = {
        "n_sources": len(sources),
        "raw_lines": raw_lines,
        "accepted": sum(1 for _ in produced),
        "rejection_reasons": dict(sorted(reasons.items(),
                                         key=lambda kv: -kv[1])),
        "dropped_duplicates": n_dup,
        **drops,
        "final": len(balanced),
        "config": config.tag(),
    }
    stats["yield_per_source"] = round(len(balanced) / max(1, len(sources)), 3)
    # An explicit field, not just the config tag string. break_run.sh needs to
    # tell a de-leaked corpus from a control one, and greping a tag like
    # "...-req1" out of a string is the kind of check that silently stops
    # matching. It did: the pattern never hit and a working corpus was deleted.
    stats["require_labels_used"] = config.require_labels
    return ParaphraseResult(balanced, stats, deduped=deduped)


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------


def write_corpus(result: ParaphraseResult, path: str | Path) -> Path:
    """Write examples as JSONL with a sidecar ``.stats.json``.

    Two files rather than one, so the corpus can be read by anything expecting
    plain JSONL while the provenance and audit numbers stay attached to it. A
    corpus whose generation statistics are only in a terminal scrollback is a
    corpus nobody can evaluate later.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for ex in result.examples:
            fh.write(ex.to_json() + "\n")
    side = p.with_suffix(p.suffix + ".stats.json")
    side.write_text(json.dumps(result.stats, indent=2, default=str),
                    encoding="utf-8")
    return p


def read_corpus(path: str | Path) -> list[Example]:
    """Read a natural corpus back, refusing anything with a bad label."""
    out: list[Example] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("label") not in LABEL_NAMES:
            raise ValueError(
                f"{path}:{i + 1} has label {row.get('label')!r}, expected one "
                f"of {LABEL_NAMES}"
            )
        out.append(Example(**row))
    return out


def mix(template: Sequence[Example], natural: Sequence[Example],
        condition: str) -> list[Example]:
    """Build the training set for one of the three conditions.

    ``template``  the status quo, for comparison.
    ``both``      templates plus natural phrasing.
    ``natural``   natural phrasing only.

    Returned in a stable order; callers shuffle per seed.
    """
    if condition == "template":
        return list(template)
    if condition == "natural":
        return list(natural)
    if condition == "both":
        return list(template) + list(natural)
    raise ValueError(
        f"condition must be template, both or natural; got {condition!r}"
    )


TRAIN_CONDITIONS = ("template", "both", "natural")
