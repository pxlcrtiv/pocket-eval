"""Core evaluation math: perplexity and multiple-choice QA scoring."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

WORD_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")


@dataclass(frozen=True)
class CorpusScore:
    """What one adapter can say about a whole corpus for a report.

    ``perplexity`` is None when the adapter cannot score text (e.g. the
    random floor); ``tokens`` is how many tokens it scored over, which each
    adapter knows from its own tokenization.
    """

    perplexity: float | None
    tokens: int


@runtime_checkable
class Backend(Protocol):
    """The evaluation seam: everything the eval loop needs from a model.

    One deep module behind one interface — implementations are
    interchangeable and the eval loop branches on nothing:

    - ``name``          — display name used in reports
    - ``seed``          — deterministic seed this adapter was built with, or None
    - ``answer``        — answer one question: (option index, score)
    - ``score_corpus``  — the one corpus query: corpus perplexity plus the
                          scored-token count, so callers never re-tokenize
                          behind the seam and never ask a second way
    - ``report_notes``  — adapter-specific lines a report should carry
    """

    name: str
    seed: int | None

    def answer(self, question: str, options: tuple[str, ...]) -> tuple[int, float]:
        """Return (chosen option index, its score) for one QA item."""
        ...

    def score_corpus(self, corpus: list[str]) -> CorpusScore:
        """The only corpus query: perplexity of the corpus and the token count
        it was computed over (None perplexity when the adapter cannot score
        text, e.g. the random floor)."""
        ...

    def report_notes(self) -> list[str]:
        """Report lines this adapter contributes (empty when it has none)."""
        ...


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenization — deterministic, locale-independent.

    >>> tokenize("Flash loans! ERC-20, don't.")
    ['flash', 'loans', 'erc-20', "don't"]
    """
    return [m.group(0) for m in WORD_RE.finditer(text.lower())]


@dataclass(frozen=True)
class QaItem:
    """One multiple-choice question from the bundled mini-benchmark."""

    id: str
    topic: str
    question: str
    options: tuple[str, ...]
    answer: int

    @classmethod
    def from_dict(cls, d: dict) -> QaItem:
        opts = tuple(str(o) for o in d["options"])
        if len(opts) != 4:
            raise ValueError(f"{d['id']}: expected 4 options, got {len(opts)}")
        ans = int(d["answer"])
        if not 0 <= ans < 4:
            raise ValueError(f"{d['id']}: answer index out of range: {ans}")
        return cls(id=str(d["id"]), topic=str(d["topic"]), question=str(d["question"]), options=opts, answer=ans)


@dataclass(frozen=True)
class QaResult:
    """Scored answers for one question."""

    item_id: str
    correct: bool
    predicted: int
    score: float  # chosen-option continuation gain (difference of means, higher = better)


class PerplexityError(ValueError):
    """Raised when a text cannot be scored (no in-vocabulary tokens)."""


class UnscoreableText(PerplexityError):
    """The benign unscoreable case: too short / no tokens to score.

    Subclasses ``PerplexityError`` so existing callers still catch the base
    class, but ``continuation_gain`` treats only this as "this continuation
    cannot win" (``-inf``). A plain ``PerplexityError`` from an adapter — a
    non-finite log-probability, an out-of-range token id — is a real model
    anomaly and must propagate instead of being reported as an unanswerable
    option.
    """


def average_logprob(tokens: list[str], score_next) -> float:
    """Mean per-token log-probability of *tokens* given a scoring callable.

    ``score_next(prev, tok)`` returns the log-probability of ``tok`` given
    the previous token (or None for a sequence start). Deterministic given
    the callable.
    """
    if not tokens:
        raise PerplexityError("cannot score an empty token sequence")
    total = 0.0
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else None
        lp = score_next(prev, tok)
        if lp is None or not math.isfinite(lp):
            raise PerplexityError(f"no probability for token {tok!r} at position {i}")
        total += lp
    return total / len(tokens)


def perplexity_from_logprobs(logprobs: list[float]) -> float:
    """Perplexity from per-token log-probabilities (natural log).

    PPL = exp(-mean(log p)). Deterministic by construction.
    """
    if not logprobs:
        raise PerplexityError("cannot compute perplexity of an empty sequence")
    return math.exp(-sum(logprobs) / len(logprobs))


# Adapter seam: raw string -> mean per-token log-probability.
#
# Tokenization and the model live behind this callable, so core never sees a
# token list and one call shape cannot hit two tokenizers. It must return a
# mean log-probability (not a probability, not a log P(option | question)),
# and it must raise UnscoreableText for the benign "too short / no tokens"
# case rather than substitute a stand-in value. Any other PerplexityError
# (non-finite log-probs, out-of-range token ids) is a real anomaly and must
# propagate.
ScoreText = Callable[[str], float]


def continuation_gain(
    score_text: ScoreText,
    question: str,
    option: str,
) -> float:
    """Length-normalized continuation gain: mean log P(q + o) - mean log P(q).

    A difference of means, explicitly not log P(option | question) and not a
    probability; dividing by length counteracts the bias toward short options.
    The score is built by the adapter from raw text, so this function holds
    the whole policy once and every adapter inherits it.

    Edges — one policy for every adapter:

    - a whitespace-only option is ``-inf``: there is no text to continue with.
    - every other option is scored by the adapter, which owns tokenization.
      Wordlessness is therefore the adapter's decision, not core's: a
      non-Latin or script-specific option is scoreable even though the
      Latin-only ``WORD_RE`` finds no word tokens. The adapter reports the
      benign case by raising ``UnscoreableText``, and that yields ``-inf``.
    - an unscoreable question degenerates to the option's unconditional mean
      log-probability: there is no context to subtract. An adapter that cannot
      score a one-token sequence (a causal LM has no predecessor) reports that
      with ``UnscoreableText`` rather than inventing a zero.
    - an unscoreable continuation yields ``-inf``; it cannot win.
    - any other ``PerplexityError`` (or any other exception) propagates: a
      non-finite log-probability or an out-of-range token id is a real model
      anomaly, not an unanswerable option.

    The option is scored on its own before the pair so a tokenless option costs
    one call instead of a silently-wrong joint score.
    """
    if not option.strip():
        return -math.inf
    try:
        option_lp = score_text(option)
    except UnscoreableText:
        # Nothing to continue with: the option can never win.
        return -math.inf
    try:
        q_lp = score_text(question)
    except UnscoreableText:
        # No scoreable context: the gain is the option's own mean log-prob.
        return option_lp
    try:
        full_lp = score_text(f"{question} {option}")
    except UnscoreableText:
        # The continuation itself is unscoreable: it cannot win.
        return -math.inf
    return full_lp - q_lp


def best_option(question: str, options: tuple[str, ...], score_continuation) -> tuple[int, float]:
    """Pick the option a scorer rates as the most likely continuation.

    ``score_continuation(question, option)`` receives the raw strings and
    returns a length-normalized continuation gain — a difference of means,
    not a log-probability (see ``continuation_gain``). Tokenization is the
    scorer's job, so the selector does not re-tokenize behind the adapter's
    back and one call shape cannot hit two tokenizers. Returns
    ``(option_index, score)`` — ties resolved by lowest index.

    This is the raw-string seam: adapters pass a raw-string callable, never a
    token list. ``answer_question`` is the policy wrapper that builds that
    callable from an adapter's ``score_text``.

    Raises:
        PerplexityError: if every option's continuation is unscoreable
            (``-inf``). Reporting ``(0, -inf)`` would look like a ranked
            answer for an item that has none, so it raises instead.
    """
    best_i, best_score = 0, -math.inf
    for i, opt in enumerate(options):
        s = score_continuation(question, opt)
        if s > best_score:
            best_i, best_score = i, s
    if best_score == -math.inf:
        raise PerplexityError(
            f"no option could be scored for {question!r} (all continuations "
            "unscoreable); refusing to return (0, -inf) as a ranked answer"
        )
    return best_i, best_score


def answer_question(
    question: str,
    options: tuple[str, ...],
    score_text: ScoreText,
) -> tuple[int, float]:
    """Answer one QA item with the shared continuation-gain policy.

    *score_text* is the adapter's raw-string seam (mean log-probability of one
    string, adapter-owned tokenization); the difference of means, the empty
    option/question handling, and the tie rule all live here, so every
    backend scores QA identically. Returns ``(option_index, score)`` — the
    same pair shape as ``Backend.answer``. Raises ``PerplexityError`` when no
    option can be scored (every continuation unscoreable), via
    ``best_option``.
    """
    return best_option(
        question,
        options,
        lambda q, o: continuation_gain(score_text, q, o),
    )


@dataclass
class EvalReport:
    """Full evaluation snapshot for one model/backend."""

    model: str
    backend: str
    seed: int | None
    corpus_ppl: float | None
    corpus_tokens: int
    qa_total: int
    qa_correct: int
    qa_accuracy: float
    qa_details: list[QaResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def qa_summary(self) -> str:
        return f"{self.qa_correct}/{self.qa_total} correct ({self.qa_accuracy:.1%})"