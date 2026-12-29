"""Scoring backends for pocket-eval.

Three tiers:
- ``NgramLM``     — bundled, stdlib-only, deterministic. Trains on the bundled
                    corpus at runtime; never touches the network.
- ``RandomBaseline`` — deterministic chance floor for QA (seeded).
- ``HFModel``     — optional. Loads small public causal LMs from Hugging Face
                    (keyless), CPU only. Requires ``transformers``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Protocol

from .core import (
    Backend,
    CorpusScore,
    PerplexityError,
    UnscoreableText,
    answer_question,
    average_logprob,
    continuation_gain,
    tokenize,
)

UNKNOWN = "<unk>"


class NgramLM:
    """Add-1 smoothed bigram language model, trained on a bundled corpus.

    Fully deterministic: same corpus bytes -> same probabilities. Word-level,
    lowercase, OOV maps to ``<unk>`` (which is itself counted during
    training, so OOV sequences still get finite probabilities).
    """

    def __init__(self, corpus_docs: list[str], seed: int | None = None):
        self.name = "ngram-v1 (bundled bigram)"
        self.seed = seed
        self.vocab: dict[str, int] = {}
        self.unigram: dict[str, int] = {}
        self.bigram: dict[tuple[str, str], int] = {}
        self.total_tokens = 0
        for text in corpus_docs:
            prev: str | None = None
            for tok in tokenize(text):
                # Every token seen during training is in-vocabulary by
                # definition; <unk> is reserved for query-time OOV words.
                self._add_token(tok)
                if prev is not None:
                    self.bigram[(prev, tok)] = self.bigram.get((prev, tok), 0) + 1
                prev = tok
        self.vocab_size = len(self.vocab)

    def _add_token(self, tok: str) -> None:
        self.unigram[tok] = self.unigram.get(tok, 0) + 1
        self.total_tokens += 1
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab)

    def _seen(self, tok: str) -> str:
        return tok if tok in self.vocab else UNKNOWN

    def logprob(self, prev: str | None, tok: str) -> float:
        """log P(tok | prev) with add-1 smoothing."""
        cur = self._seen(tok)
        if prev is None:
            return math.log((self.unigram.get(cur, 0) + 1) / (self.total_tokens + self.vocab_size + 1))
        p = self._seen(prev)
        denom = self.unigram.get(p, 0) + self.vocab_size
        num = self.bigram.get((p, cur), 0) + 1
        return math.log(num / denom)

    def mean_logprob(self, tokens: list[str]) -> float:
        """Mean per-token log-probability; raises PerplexityError if empty.

        Delegates to ``core.average_logprob`` — one implementation of the
        mean-logprob loop, shared by every seam that needs it.
        """
        return average_logprob(tokens, self.logprob)

    def perplexity(self, text: str) -> float:
        toks = tokenize(text)
        if not toks:
            raise PerplexityError("text contains no tokenizable words")
        m = self.mean_logprob(toks)
        return math.exp(-m)

    def score_text(self, text: str) -> float:
        """Mean per-token log-probability of one raw string.

        The adapter-owned seam: tokenization and the log-prob loop live here,
        so ``core.continuation_gain`` receives raw text and never a token list.
        A single token has a well-defined unconditional mean (the unigram), so
        it is scoreable; a tokenless string raises UnscoreableText (a
        PerplexityError) instead of returning a stand-in value.
        """
        tokens = tokenize(text)
        if not tokens:
            raise UnscoreableText("text contains no tokenizable words")
        return self.mean_logprob(tokens)

    def score_continuation(self, question: str, option: str) -> float:
        """Length-normalized continuation gain for raw text.

        The policy lives in ``core.continuation_gain`` and is shared by every
        adapter; this is the raw-string convenience ``best_option`` expects.
        """
        return continuation_gain(self.score_text, question, option)

    def answer(self, question: str, options: tuple[str, ...]) -> tuple[int, float]:
        """Answer one QA item: the option this LM rates as the most likely
        continuation of the question. See ``core.answer_question``."""
        return answer_question(question, options, self.score_text)

    def score_corpus(self, corpus: list[str]) -> CorpusScore:
        """Perplexity of the whole corpus plus the token count it was scored over.

        Tokenizes once here — the count is exactly the denominator the
        perplexity mean used, so callers never re-tokenize behind the seam.
        """
        if not corpus:
            return CorpusScore(None, 0)
        toks = tokenize(" ".join(corpus))
        if not toks:
            raise PerplexityError("text contains no tokenizable words")
        return CorpusScore(math.exp(-self.mean_logprob(toks)), len(toks))

    def report_notes(self) -> list[str]:
        """Adapter-specific lines a report should carry.

        The bundled-bigram baseline is a property of this adapter, so its
        note lives here rather than in the CLI that happens to run it.
        """
        return ["ngram baseline: bundled add-1 bigram LM (stdlib-only, deterministic)"]


class RandomBaseline:
    """Seeded uniform-choice baseline — the honest chance floor for QA.

    Uses one persistent PRNG per evaluation so picks form a stream (varied
    per question) while staying fully deterministic across runs.
    """

    def __init__(self, seed: int = 7):
        self.name = "random-uniform"
        self.seed: int | None = seed
        self._rng = random.Random(seed)

    def pick(self, option_count: int) -> int:
        return self._rng.randrange(option_count)

    def answer(self, question: str, options: tuple[str, ...]) -> tuple[int, float]:
        """Uniform chance pick for one QA item — (index, meaningless score)."""
        return self.pick(len(options)), 0.0

    def score_corpus(self, corpus: list[str]) -> CorpusScore:
        """The random baseline has no language model — no perplexity, no scored tokens."""
        return CorpusScore(None, 0)

    def report_notes(self) -> list[str]:
        return ["random baseline: uniform chance floor (seeded, deterministic)"]


def _require_torch():
    """Import torch, or raise the optional-dependency error callers expect."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "The 'huggingface' backend needs optional dependencies: "
            "pip install 'pocket-eval[hf]' (installs transformers + torch)"
        ) from exc
    return torch


def mean_logprob_from_logits(logits: list[list[float]], ids: list[int]) -> float:
    """Mean per-token log-probability of ``ids`` under causal ``logits``.

    Position ``i`` of ``logits`` predicts token ``i + 1``, so the mean covers
    ``len(ids) - 1`` transitions — the same denominator a causal LM loss uses.
    Raises plain ``PerplexityError`` (deliberately NOT UnscoreableText) when
    there is nothing to score, an id is out of range, or a log-probability is
    non-finite: those are real model anomalies, not benign unscoreable inputs,
    so ``core.continuation_gain`` must propagate them.
    """
    if len(ids) < 2:
        raise PerplexityError("cannot score a sequence shorter than two tokens")
    if len(logits) != len(ids) - 1:
        raise ValueError(f"expected {len(ids) - 1} logit rows, got {len(logits)}")
    total = 0.0
    for i, token_id in enumerate(ids[1:]):
        row = logits[i]
        if not 0 <= token_id < len(row):
            raise PerplexityError(
                f"token id {token_id} out of range for vocabulary size {len(row)}"
            )
        row_max = max(row)
        log_z = row_max + math.log(math.fsum(math.exp(v - row_max) for v in row))
        logp = row[token_id] - log_z
        if not math.isfinite(logp):
            raise PerplexityError(f"non-finite log-probability for token {token_id} at position {i}")
        total += logp
    return total / (len(ids) - 1)


def masked_labels(input_ids: list[list[int]], attention_mask: list[list[int]]) -> list[list[int]]:
    """HF labels with ``-100`` on padded positions (the CrossEntropy ignore index)."""
    return [
        [token if keep else -100 for token, keep in zip(ids, row)]
        for ids, row in zip(input_ids, attention_mask)
    ]


def shifted_token_count(labels: list[list[int]]) -> int:
    """Non-ignored positions in the causal shift: the loss denominator.

    The first position of each sequence is dropped by the shift and pad
    positions are ignored, so this is the count the model's loss averages over.
    """
    return sum(1 for row in labels for token in row[1:] if token != -100)


class ModelRuntime(Protocol):
    """The tokenizer+model edge behind HFModel — the only seam that hides
    transformers from the adapter.

    - ``encode``: tokenize raw text(s) into padded input ids and attention
      masks (one row per string; padding/truncation are the runtime's business)
    - ``logits``: causal model logits for one id sequence; row i predicts
      ids[i + 1] (the shift stays in the adapter's math)
    - ``loss``: the model's cross-entropy over labels (pads as -100)
    """

    def encode(
        self, texts: str | Sequence[str], *, truncate: bool = False
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Tokenize one or more raw strings into padded ids + attention masks."""
        ...

    def logits(self, ids: list[int]) -> list[list[float]]:
        """Logits for one id sequence, rows i predicting ids[i + 1]."""
        ...

    def loss(
        self,
        input_ids: list[list[int]],
        attention_mask: list[list[int]],
        labels: list[list[int]],
    ) -> float:
        """The model's cross-entropy over the given labels."""
        ...


class TransformersRuntime:
    """Lazy Transformers tokenizer+model edge for HFModel.

    Imported on first use so the default install needs nothing beyond the
    stdlib; inject a scripted runtime through ``HFModel``'s constructor to run
    offline with no transformers/torch.
    """

    def __init__(self, model_id: str, max_length: int = 512):
        self.model_id = model_id
        self.max_length = max_length
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None and self._tok is not None:
            return
        try:
            import transformers
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "The 'huggingface' backend needs the optional dependency: "
                "pip install 'pocket-eval[hf]' (installs transformers)"
            ) from exc
        try:
            self._tok = transformers.AutoTokenizer.from_pretrained(self.model_id)
            self._model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype="auto", low_cpu_mem_usage=True
            )
            self._model.eval()
        except Exception as exc:  # pragma: no cover - network/model dependent
            raise RuntimeError(
                f"failed to load model {self.model_id!r} (offline? wrong id?): {exc}"
            ) from exc

    def encode(
        self,
        texts: str | Sequence[str],
        *,
        truncate: bool = False,
    ) -> tuple[list[list[int]], list[list[int]]]:
        self._load()
        tok = self._tok
        assert tok is not None
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        batch = [texts] if isinstance(texts, str) else list(texts)
        enc = tok(batch, truncation=truncate, max_length=self.max_length, padding=True)
        input_ids = [[int(token) for token in row] for row in enc["input_ids"]]
        attention_mask = [[int(mask) for mask in row] for row in enc["attention_mask"]]
        return input_ids, attention_mask

    def logits(self, ids: list[int]) -> list[list[float]]:
        self._load()
        torch = _require_torch()
        assert self._model is not None
        with torch.no_grad():
            out = self._model(torch.tensor([ids]))
        # causal shift: row i predicts token i + 1, so the last row is unused
        return out.logits[0, :-1, :].tolist()

    def loss(
        self,
        input_ids: list[list[int]],
        attention_mask: list[list[int]],
        labels: list[list[int]],
    ) -> float:
        self._load()
        torch = _require_torch()
        assert self._model is not None
        with torch.no_grad():
            out = self._model(
                input_ids=torch.tensor(input_ids),
                attention_mask=torch.tensor(attention_mask),
                labels=torch.tensor(labels),
            )
        return float(out.loss.item())


class HFModel:
    """Optional Hugging Face causal-LM backend (CPU, keyless, small models).

    Importing transformers is deferred so the default install needs nothing
    beyond the stdlib; ``transformers`` is only required when this backend is
    used. The tokenizer/model edge is a ``ModelRuntime``: the default
    ``TransformersRuntime`` is lazy, and a runtime can be injected through the
    constructor — which is how the tests run the adapter offline with scripted
    logits/loss instead of reaching into privates. ``max_length`` configures
    the default runtime's tokenization; an injected runtime owns its settings.
    """

    DEFAULT_MODEL = "sshleifer/tiny-gpt2"

    def __init__(
        self,
        model_id: str | None = None,
        runtime: ModelRuntime | None = None,
        max_length: int = 512,
    ):
        self.name = model_id or self.DEFAULT_MODEL
        self.seed: int | None = None
        self.model_id = model_id or self.DEFAULT_MODEL
        self.max_length = max_length
        if runtime is None:
            self._runtime = TransformersRuntime(self.model_id, max_length=max_length)
        else:
            self._runtime = runtime

    def corpus_perplexity(self, corpus_docs: list[str]) -> tuple[float, int]:
        """Corpus perplexity via the model's own cross-entropy loss.

        Padding is masked in the labels and excluded from the returned token
        count, so the count is exactly the loss denominator: the causal shift
        drops the first position of each sequence and pad positions are
        ignored by the loss.
        """
        input_ids, attention_mask = self._runtime.encode(corpus_docs, truncate=True)
        labels = masked_labels(input_ids, attention_mask)
        total_tokens = shifted_token_count(labels)
        if total_tokens == 0:
            raise PerplexityError("corpus contains no scoreable tokens")
        loss = self._runtime.loss(input_ids, attention_mask, labels)
        if loss <= 0:
            raise PerplexityError("model returned a non-positive loss; cannot compute perplexity")
        return math.exp(loss), total_tokens

    def score_text(self, text: str) -> float:
        """Mean per-token log-probability of one raw string.

        The tokenizer and the model both live behind the runtime seam, which
        is what ``core.continuation_gain`` consumes: no token list is
        re-joined and re-tokenized, and an unscoreable sequence raises
        instead of getting a stand-in log-prob. Sequences shorter than two
        tokens are the benign causal-LM case (no predecessor), so they raise
        UnscoreableText.
        """
        input_ids, _ = self._runtime.encode([text])
        ids = input_ids[0]
        if len(ids) < 2:
            raise UnscoreableText("cannot score a sequence shorter than two tokens as a context")
        return mean_logprob_from_logits(self._runtime.logits(ids), ids)

    def score_continuation(self, question: str, option: str) -> float:
        """Length-normalized continuation gain for raw text.

        The policy lives in ``core.continuation_gain`` and is shared by every
        adapter; this is the raw-string convenience ``best_option`` expects.
        """
        return continuation_gain(self.score_text, question, option)

    def answer(self, question: str, options: tuple[str, ...]) -> tuple[int, float]:
        """Answer one QA item by scoring each option's continuation."""
        return answer_question(question, options, self.score_text)

    def score_corpus(self, corpus: list[str]) -> CorpusScore:
        """Corpus perplexity and scored-token count from the model's own loss.

        ``corpus_perplexity`` already returns both; surfacing the token count
        here means callers learn it without a second pass over the model.
        """
        ppl, total_tokens = self.corpus_perplexity(corpus)
        return CorpusScore(ppl, total_tokens)

    def report_notes(self) -> list[str]:
        return []


def make_ngram(corpus_docs: list[str], seed: int | None = None) -> NgramLM:
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def _build() -> NgramLM:
        return NgramLM(corpus_docs, seed=seed)

    return _build()


def make_backend(backend: str, corpus: list[str], model: str | None = None, seed: int = 7) -> Backend:
    """The ONE place a CLI string becomes a Backend. The eval loop never sees
    the string — this factory is the whole of the dispatch."""
    if backend == "ngram":
        return make_ngram(corpus, seed=seed)
    if backend == "random":
        return RandomBaseline(seed)
    if backend == "huggingface":
        return HFModel(model)
    raise ValueError(f"unknown backend: {backend!r} (choose from ngram, random, huggingface)")
