"""Deep evaluation module: the QA / perplexity loop behind one interface.

This module holds the eval loop (``run_eval``) so that the loop lives in its
own deep module, beside ``EvalReport`` / ``QaResult``, instead of inside the
CLI adapter.  The loop branches on nothing: every backend-specific decision —
report seed, corpus token count, notes — lives behind the ``Backend`` seam.

``run_eval`` takes an already-resolved ``Backend``.  String→Backend mapping
happens exactly once, in ``backends.make_backend``, at the CLI boundary; the
loop never sees a name.  Passing a name is a programming error (``TypeError``)
rather than a silent second resolution.
"""

from __future__ import annotations

from .core import Backend, CorpusScore, EvalReport, QaItem, QaResult


def run_eval(backend: Backend, corpus: list[str], items: list[QaItem], with_ppl: bool) -> EvalReport:
    """Evaluate one resolved backend over the bundled benchmark, deterministically.

    *backend* must already be a ``core.Backend`` — resolve it with
    ``backends.make_backend`` before calling.  The loop reads everything it
    needs from the seam (``name`` / ``seed`` / ``answer`` / ``score_corpus`` /
    ``report_notes``) and branches on nothing: the report's model, seed, token
    count, and notes all come from the adapter.

    Raises:
        TypeError: if *backend* is not a Backend object (e.g. a bare name).
    """
    if not isinstance(backend, Backend):
        raise TypeError(
            "run_eval() expects a resolved Backend object, got "
            f"{type(backend).__name__} {backend!r}. Resolve it with "
            "backends.make_backend() before calling run_eval()."
        )

    score = backend.score_corpus(corpus) if with_ppl else CorpusScore(None, 0)

    details: list[QaResult] = []
    for it in items:
        predicted, qa_score = backend.answer(it.question, it.options)
        details.append(QaResult(it.id, predicted == it.answer, predicted, qa_score))

    correct = sum(1 for d in details if d.correct)
    accuracy = correct / len(items) if items else 0.0
    return EvalReport(
        model=backend.name,
        backend=backend.name,
        seed=backend.seed,
        corpus_ppl=score.perplexity,
        corpus_tokens=score.tokens,
        qa_total=len(items),
        qa_correct=correct,
        qa_accuracy=accuracy,
        qa_details=details,
        notes=list(backend.report_notes()),
    )
