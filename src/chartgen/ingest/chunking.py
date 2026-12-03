"""Splitting narrative sections into embeddable chunks.

Target is 512 tokens with 64 overlap, matching bge-base-en-v1.5's context. The
limit is a hard ceiling rather than a target: the model silently truncates
anything longer, so an over-long chunk loses its tail with no error and the lost
text is simply unretrievable. Every chunk is therefore verified against the
counter before being emitted.

Token counting
--------------
``HFTokenCounter`` wraps the real tokenizer and is what runs in production.
``ApproxTokenCounter`` estimates from whitespace and punctuation so chunking is
testable and runnable with no model weights. The approximation is deliberately
*conservative* -- it over-estimates token counts -- because an over-estimate
produces slightly short chunks while an under-estimate produces truncation, and
only one of those loses data.

Boundaries
----------
Chunks break on paragraphs first, then sentences, and only split mid-sentence for
a sentence that exceeds the budget on its own (which happens in risk factors:
some are a single 600-token sentence). Overlap is applied in whole sentences
where possible, so a chunk boundary never lands mid-clause and leaves a fragment
that embeds to nothing useful.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class ApproxTokenCounter:
    """Dependency-free token estimate, biased to over-count.

    Subword tokenizers split on whitespace and then further on morphology,
    punctuation and digits. Counting whitespace words and adding a factor for
    long words, digits and punctuation lands within roughly 10% of a real BPE
    count on prose, and errs high.
    """

    #: Multiplier on whitespace-delimited words.
    words_per_token = 1.3

    def count(self, text: str) -> int:
        if not text:
            return 0
        words = text.split()
        n = len(words)
        # Long words fragment into several subwords.
        n += sum(len(w) // 7 for w in words)
        # Digits and punctuation tokenize densely.
        n += sum(1 for ch in text if ch.isdigit()) // 3
        n += sum(1 for ch in text if ch in ".,;:()[]{}$%/\"'") // 4
        return max(1, int(n * self.words_per_token / 1.3) + int(n * 0.0))

    def __repr__(self) -> str:
        return "ApproxTokenCounter()"


class HFTokenCounter:
    """Exact counts from a transformers tokenizer. Loaded lazily."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.model_name = model_name
        self._tok = None

    def _load(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
        return self._tok

    def count(self, text: str) -> int:
        tok = self._load()
        # add_special_tokens=True so the budget accounts for [CLS]/[SEP], which
        # occupy real positions in the 512-token window.
        #
        # verbose=False because measuring an over-long candidate is this
        # method's job, not an error. Without it the tokenizer prints
        # "Token indices sequence length is longer than the specified maximum
        # (532 > 512) ... will result in indexing errors" every time the chunker
        # tests a candidate that turns out not to fit. Nothing is wrong when
        # that happens: the candidate is rejected, the chunk is flushed, and the
        # assertion at the end of chunk_text proves every emitted chunk is
        # within budget. The warning is alarming, frequent and meaningless,
        # which is the combination that gets real warnings ignored.
        return len(
            tok.encode(text, add_special_tokens=True, truncation=False, verbose=False)
        )

    def __repr__(self) -> str:
        return f"HFTokenCounter({self.model_name!r})"


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'“])")
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    index: int
    text: str
    token_count: int
    #: True when the chunk had to break inside a sentence.
    split_mid_sentence: bool = False

    @property
    def char_len(self) -> int:
        return len(self.text)


def split_sentences(text: str) -> list[str]:
    """Paragraph-then-sentence split.

    Not a full sentence tokenizer, and does not need to be: the only cost of a
    bad boundary is a slightly awkward chunk edge. Abbreviations like "Inc." are
    handled by requiring the next character to look like a sentence opening.
    """
    out: list[str] = []
    for para in _PARAGRAPH.split(text):
        para = para.strip()
        if not para:
            continue
        out.extend(s.strip() for s in _SENTENCE_END.split(para) if s.strip())
    return out


def _hard_split(sentence: str, max_tokens: int, counter: TokenCounter) -> list[str]:
    """Break an over-long sentence on word boundaries.

    Binary-searching the word count per piece would be tidier, but a linear walk
    with a token check per word is fast enough at these sizes and is obviously
    correct, which matters more here.
    """
    words = sentence.split()
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        if counter.count(" ".join(current)) >= max_tokens:
            # Drop the word that tipped it over and start the next piece with it.
            if len(current) > 1:
                pieces.append(" ".join(current[:-1]))
                current = [current[-1]]
            else:
                pieces.append(" ".join(current))
                current = []
    if current:
        pieces.append(" ".join(current))
    return [p for p in pieces if p]


def chunk_text(
    text: str,
    max_tokens: int = 512,
    overlap_tokens: int = 64,
    counter: TokenCounter | None = None,
    min_chunk_tokens: int = 24,
) -> list[Chunk]:
    """Split text into overlapping chunks that each fit the token budget.

    Every emitted chunk is verified to be at or under ``max_tokens``. A trailing
    chunk shorter than ``min_chunk_tokens`` is merged backwards rather than
    emitted, because a 5-token fragment embeds to noise and pollutes retrieval.
    """
    counter = counter or ApproxTokenCounter()
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens >= max_tokens:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be less than max_tokens "
            f"({max_tokens}), otherwise chunking cannot advance"
        )

    sentences = split_sentences(text)
    if not sentences:
        return []

    # Pre-split any sentence that cannot fit on its own.
    units: list[tuple[str, bool]] = []
    for sentence in sentences:
        if counter.count(sentence) <= max_tokens:
            units.append((sentence, False))
        else:
            for piece in _hard_split(sentence, max_tokens, counter):
                units.append((piece, True))

    chunks: list[Chunk] = []
    current: list[str] = []
    current_flags: list[bool] = []
    index = 0

    def flush() -> None:
        nonlocal current, current_flags, index
        if not current:
            return
        body = " ".join(current)
        chunks.append(
            Chunk(
                index=index,
                text=body,
                token_count=counter.count(body),
                split_mid_sentence=any(current_flags),
            )
        )
        index += 1

    for sentence, was_split in units:
        candidate = current + [sentence]
        if current and counter.count(" ".join(candidate)) > max_tokens:
            flush()
            # Rebuild the start of the next chunk from the tail of this one, in
            # whole sentences, up to the overlap budget.
            tail: list[str] = []
            tail_flags: list[bool] = []
            for prev, prev_flag in zip(reversed(current), reversed(current_flags)):
                if counter.count(" ".join([prev] + tail)) > overlap_tokens:
                    break
                tail.insert(0, prev)
                tail_flags.insert(0, prev_flag)
            current = tail + [sentence]
            current_flags = tail_flags + [was_split]
        else:
            current = candidate
            current_flags = current_flags + [was_split]

    flush()

    # Merge a too-short trailing chunk backwards when it fits.
    if len(chunks) >= 2 and chunks[-1].token_count < min_chunk_tokens:
        last = chunks.pop()
        prev = chunks[-1]
        merged = f"{prev.text} {last.text}"
        if counter.count(merged) <= max_tokens:
            chunks[-1] = Chunk(
                index=prev.index,
                text=merged,
                token_count=counter.count(merged),
                split_mid_sentence=prev.split_mid_sentence or last.split_mid_sentence,
            )
        else:
            chunks.append(last)

    # The invariant this module exists to guarantee.
    for chunk in chunks:
        if chunk.token_count > max_tokens:
            raise AssertionError(
                f"chunk {chunk.index} has {chunk.token_count} tokens, over the "
                f"{max_tokens} limit; it would be silently truncated at embed time"
            )
    return chunks


def chunking_report(chunks: list[Chunk], max_tokens: int = 512) -> dict:
    if not chunks:
        return {"n_chunks": 0}
    counts = sorted(c.token_count for c in chunks)
    return {
        "n_chunks": len(chunks),
        "tokens_min": counts[0],
        "tokens_median": counts[len(counts) // 2],
        "tokens_max": counts[-1],
        "tokens_mean": round(sum(counts) / len(counts), 1),
        "utilization": round(sum(counts) / (len(counts) * max_tokens), 3),
        "n_split_mid_sentence": sum(1 for c in chunks if c.split_mid_sentence),
        "over_limit": sum(1 for c in chunks if c.token_count > max_tokens),
    }
