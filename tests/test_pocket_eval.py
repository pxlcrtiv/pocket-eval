"""Offline, deterministic tests for pocket-eval. No network, no models."""

from __future__ import annotations

import json
import math
import re

import pytest

from pocket_eval.backends import HFModel, NgramLM, RandomBaseline, make_backend
from pocket_eval.core import (
    CorpusScore,
    PerplexityError,
    QaItem,
    UnscoreableText,
    answer_question,
    best_option,
    perplexity_from_logprobs,
    tokenize,
)
from pocket_eval.dataset import load_corpus, load_qa_bench, token_stats

CORPUS = load_corpus()
LM = NgramLM(CORPUS)  # module-level so golden tests share one deterministic model
ITEMS = load_qa_bench()


# ---------------------------------------------------------------- tokenizer
def test_tokenize_basic():
    assert tokenize("Flash loans! ERC-20, don't.") == ["flash", "loans", "erc-20", "don't"]


def test_tokenize_empty_and_punct():
    assert tokenize("!!! ...") == []


# ---------------------------------------------------------------- corpus data
def test_corpus_stats_golden():
    stats = token_stats(CORPUS)
    assert stats == {"docs": 15, "tokens": 3487, "vocab": 1183}


def test_load_corpus_rejects_an_empty_data_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


def test_qa_bench_schema():
    assert len(ITEMS) == 12
    ids = [it.id for it in ITEMS]
    assert len(set(ids)) == len(ids)
    for it in ITEMS:
        assert len(it.options) == 4
        assert 0 <= it.answer < 4
        assert it.topic


def test_qa_item_rejects_bad_shape():
    with pytest.raises(ValueError):
        QaItem.from_dict({"id": "x", "topic": "t", "question": "q", "options": ["a", "b"], "answer": 1})
    with pytest.raises(ValueError):
        QaItem.from_dict({"id": "x", "topic": "t", "question": "q", "options": ["a", "b", "c", "d"], "answer": 7})


# ---------------------------------------------------------------- n-gram LM
def test_ngram_corpus_perplexity_golden():
    ppl = LM.perplexity(" ".join(CORPUS))
    assert ppl == pytest.approx(520.7238, abs=1e-3)


def test_ngram_sentence_perplexity_golden():
    ppl = LM.perplexity("Flash loans must be repaid in the same transaction")
    assert ppl == pytest.approx(453.474309, abs=1e-4)


def test_ngram_oov_penalized_and_finite():
    in_domain = LM.perplexity("The seed phrase can regenerate every address in a wallet")
    oov = LM.perplexity("zzzqqq xyzzy quarkwark")
    assert math.isfinite(oov)
    assert oov > in_domain  # unknown words must be harder, never impossible


def test_ngram_deterministic_across_instances():
    lm2 = NgramLM(CORPUS)
    assert lm2.perplexity("Flash loans must be repaid in the same transaction") == pytest.approx(
        LM.perplexity("Flash loans must be repaid in the same transaction"), abs=1e-12
    )
    assert lm2.total_tokens == LM.total_tokens
    assert lm2.vocab_size == LM.vocab_size


def test_ngram_empty_text_raises():
    with pytest.raises(PerplexityError):
        LM.perplexity("")


def test_perplexity_from_logprobs_golden():
    # exp(-(-2.302585...)) == 10
    assert perplexity_from_logprobs([-math.log(10.0)]) == pytest.approx(10.0, abs=1e-9)
    assert perplexity_from_logprobs([0.0, 0.0]) == pytest.approx(1.0, abs=1e-9)


def test_ngram_qa_golden_10_of_12():
    predicted: dict[str, int] = {}
    for it in ITEMS:
        pred, _ = best_option(it.question, it.options, LM.score_continuation)
        predicted[it.id] = pred
    assert predicted == {
        "q01": 2, "q02": 1, "q03": 2, "q04": 0, "q05": 2,
        "q06": 0, "q07": 1, "q08": 2, "q09": 3, "q10": 3,
        "q11": 2, "q12": 3,
    }
    correct = sum(1 for it in ITEMS if predicted[it.id] == it.answer)
    assert correct == 10  # the two misses are the known reasoning-ish items q03/q10


def test_best_option_tie_goes_to_first():
    pred, _ = best_option("What token standard?",
                          ("ERC 20", "ERC 20", "ERC 20", "ERC 721"),
                          LM.score_continuation)
    assert pred == 0


# ---------------------------------------------------------------- random baseline
def test_random_baseline_seeded_deterministic():
    rb = RandomBaseline(seed=7)
    picks = [rb.pick(4) for _ in range(12)]
    assert picks == [2, 1, 3, 0, 0, 0, 2, 0, 1, 0, 0, 3]
    correct = sum(1 for pick, it in zip(picks, ITEMS) if pick == it.answer)
    assert correct == 6  # golden: seed 7 -> 6/12; the ^-average over seeds is ~25%


def test_random_baseline_approximates_chance():
    accs = []
    for seed in range(20):
        rb = RandomBaseline(seed=seed)
        picks = [rb.pick(4) for _ in range(12)]
        accs.append(sum(1 for p, it in zip(picks, ITEMS) if p == it.answer) / 12)
    mean = sum(accs) / len(accs)
    assert 0.15 <= mean <= 0.35  # deterministic-but-random: ~25% across seeds


# ---------------------------------------------------------------- reports
def test_report_markdown_deterministic_and_complete():
    from pocket_eval.eval_loop import run_eval
    from pocket_eval.report import render_markdown

    r = run_eval(make_backend("ngram", CORPUS, seed=7), CORPUS, ITEMS, with_ppl=True)
    md = render_markdown(r)
    assert "# pocket-eval report" in md
    assert "520.72" in md
    assert "83.3%" in md
    assert "ngram-v1" in md
    assert "seed 7" in md
    assert "2026-" not in md  # no timestamps anywhere


def test_report_json_roundtrip():
    from pocket_eval.eval_loop import run_eval
    from pocket_eval.report import render_json

    r = run_eval(make_backend("ngram", CORPUS, seed=7), CORPUS, ITEMS, with_ppl=True)
    payload = json.loads(render_json(r))
    assert payload["qa"]["correct"] == 10
    assert payload["qa"]["total"] == 12
    assert payload["corpus"]["perplexity"] == pytest.approx(520.7238, abs=1e-3)
    assert len(payload["qa"]["details"]) == 12


def test_render_seam_covers_every_format_and_reproduces_cli_table(capsys):
    """render(report, fmt) is the single format seam: json and markdown render
    unchanged, and the qa table view comes from the seam — byte-identical to
    the old end-to-end table, so cli.main no longer reads EvalReport internals."""
    from pocket_eval.cli import main
    from pocket_eval.eval_loop import run_eval
    from pocket_eval.report import render

    r = run_eval(make_backend("ngram", CORPUS, seed=7), CORPUS, ITEMS, with_ppl=True)

    payload = json.loads(render(r, "json"))
    assert payload["qa"]["correct"] == 10
    assert payload["qa"]["total"] == 12
    assert payload["corpus"]["perplexity"] == pytest.approx(520.7238, abs=1e-3)

    md = render(r, "markdown")
    assert "# pocket-eval report" in md
    assert "520.72" in md
    assert "83.3%" in md

    table = render(r, "table")
    assert table.splitlines()[0] == "10/12 correct (83.3%)"
    assert len(table.splitlines()) == 1 + r.qa_total

    assert main(["qa", "--backend", "ngram", "--seed", "7"]) == 0
    assert capsys.readouterr().out == table

    assert main(["demo", "--format", "table"]) == 0
    assert capsys.readouterr().out == table


# ---------------------------------------------------------------- CLI
def test_cli_demo_exit_zero(capsys):
    from pocket_eval.cli import main

    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "corpus perplexity" in out
    assert "accuracy" in out


def test_cli_qa_table(capsys):
    from pocket_eval.cli import main

    assert main(["qa", "--backend", "ngram", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "10/12 correct" in out


def test_cli_perplexity_command(capsys):
    from pocket_eval.cli import main

    assert main(["perplexity", "Flash loans must be repaid in the same transaction"]) == 0
    assert "453.47" in capsys.readouterr().out


def test_cli_corpus_command(capsys):
    from pocket_eval.cli import main

    assert main(["corpus"]) == 0
    assert "docs: 15" in capsys.readouterr().out


def test_cli_hf_backend_graceful_without_transformers(monkeypatch, capsys):
    """The HF backend reports a missing optional dependency instead of a
    traceback — the default runtime imports transformers lazily and fails
    closed when it is absent."""
    import sys

    from pocket_eval.cli import main

    monkeypatch.setitem(sys.modules, "transformers", None)
    assert main(["qa", "--backend", "huggingface"]) == 1
    err = capsys.readouterr().err
    assert "huggingface" in err
    assert "optional dependency" in err


def test_transformers_runtime_reports_missing_optional_dependency(monkeypatch):
    """The default runtime is lazy and converts a missing install into the
    optional-dependency error callers expect, rather than ImportError."""
    import sys

    from pocket_eval.backends import TransformersRuntime

    monkeypatch.setitem(sys.modules, "transformers", None)
    runtime = TransformersRuntime("x/y")
    with pytest.raises(RuntimeError, match="optional dependency"):
        runtime.encode(["a b"])


def test_cli_demo_json_valid(capsys):
    from pocket_eval.cli import main

    assert main(["demo", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["qa"]["correct"] == 10


@pytest.mark.parametrize(
    "argv",
    [
        ["qa", "--backend", "ngram", "--format", "json"],
        ["demo", "--format", "json"],
    ],
)
def test_cli_resolves_backend_through_make_backend_before_the_loop(argv, monkeypatch, capsys):
    """qa/demo resolve their Backend once, in the CLI, and hand the loop the
    object — the loop never sees a backend name."""
    from pocket_eval import backends
    from pocket_eval import cli as cli_mod

    seen: dict[str, object] = {}
    real_make_backend = backends.make_backend
    real_run_eval = cli_mod.run_eval

    def spy_make_backend(name, corpus, model=None, seed=7):
        backend = real_make_backend(name, corpus, model=model, seed=seed)
        seen["factory_arg"] = name
        seen["backend"] = backend
        return backend

    def spy_run_eval(backend, corpus, items, with_ppl):
        seen["loop_arg"] = backend
        return real_run_eval(backend, corpus, items, with_ppl)

    monkeypatch.setattr(backends, "make_backend", spy_make_backend)
    monkeypatch.setattr(cli_mod, "run_eval", spy_run_eval)

    assert cli_mod.main(argv) == 0

    assert seen["factory_arg"] == "ngram"
    loop_backend = seen["loop_arg"]
    assert not isinstance(loop_backend, str)
    assert loop_backend is seen["backend"]
    assert loop_backend.name == "ngram-v1 (bundled bigram)"
    payload = json.loads(capsys.readouterr().out)
    assert payload["qa"]["correct"] == 10
    assert payload["model"] == "ngram-v1 (bundled bigram)"


@pytest.mark.parametrize(
    "argv",
    [
        ["qa", "--backend", "ngram", "--model", "foo"],
        ["perplexity", "hello", "--backend", "random", "--model", "foo"],
    ],
)
def test_cli_rejects_model_for_non_hf_backend(argv, capsys):
    """--model is an HF-only option; on any other backend it is a usage error
    (exit 2), not a silently ignored or dead parameter."""
    from pocket_eval.cli import main

    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "--model" in err
    assert "huggingface" in err


# ---------------------------------------------------------------- backend seam
def test_backend_protocol_conformance():
    """Every real backend satisfies the core.Backend seam — the eval loop
    can treat them interchangeably."""
    from pocket_eval.core import Backend

    for backend in (NgramLM(CORPUS), RandomBaseline(seed=7)):
        assert isinstance(backend, Backend)
        assert backend.name
        assert backend.seed is None or isinstance(backend.seed, int)
        idx, score = backend.answer("What is a flash loan?", ("a", "b", "c", "d"))
        assert 0 <= idx < 4
        assert isinstance(score, float)
        scored = backend.score_corpus(CORPUS)
        assert scored.perplexity is None or isinstance(scored.perplexity, float)
        assert isinstance(scored.tokens, int)
        assert isinstance(backend.report_notes(), list)


def test_make_backend_factory():
    from pocket_eval.backends import HFModel, make_backend

    assert isinstance(make_backend("ngram", CORPUS), NgramLM)
    rb = make_backend("random", CORPUS, seed=3)
    assert isinstance(rb, RandomBaseline)
    assert rb.seed == 3
    assert isinstance(make_backend("huggingface", CORPUS, model="x/y"), HFModel)
    with pytest.raises(ValueError):
        make_backend("bogus", CORPUS)


def test_run_eval_accepts_a_fake_backend():
    """The payoff of the seam: the eval loop is unit-testable with a scripted
    fake — no corpus, no model, no CLI strings."""
    from pocket_eval.cli import run_eval

    class FakeBackend:
        name = "fake"
        seed = None

        def answer(self, question, options):
            return (0, 1.5)  # always pick the first option, fixed score

        def score_corpus(self, corpus):
            from pocket_eval.core import CorpusScore

            return CorpusScore(perplexity=42.0, tokens=0)

        def report_notes(self):
            return []

    items = [
        QaItem(id="a", topic="t", question="q1", options=("x", "y", "z", "w"), answer=0),
        QaItem(id="b", topic="t", question="q2", options=("x", "y", "z", "w"), answer=3),
    ]
    r = run_eval(FakeBackend(), [], items, with_ppl=True)
    assert r.backend == "fake"
    assert r.model == "fake"
    assert r.corpus_ppl == 42.0
    assert r.corpus_tokens == 0  # reported by the seam, no token_stats reach-around
    assert r.qa_total == 2
    assert r.qa_correct == 1  # item a: picked 0 == answer 0
    assert r.qa_accuracy == 0.5
    assert [d.score for d in r.qa_details] == [1.5, 1.5]


def test_run_eval_crosses_the_deep_eval_module():
    """The scripted fake-backend test crosses the deep module's interface
    directly — no CLI strings, no corpus, no data files."""
    from pocket_eval.eval_loop import run_eval

    class FakeBackend:
        name = "fake"
        seed = None

        def answer(self, question, options):
            return (0, 1.5)

        def score_corpus(self, corpus):
            from pocket_eval.core import CorpusScore

            return CorpusScore(perplexity=42.0, tokens=0)

        def report_notes(self):
            return []

    items = [
        QaItem(id="a", topic="t", question="q1", options=("x", "y", "z", "w"), answer=0),
        QaItem(id="b", topic="t", question="q2", options=("x", "y", "z", "w"), answer=3),
    ]
    r = run_eval(FakeBackend(), [], items, with_ppl=True)
    assert r.backend == "fake"
    assert r.model == "fake"
    assert r.corpus_ppl == 42.0
    assert r.corpus_tokens == 0
    assert r.qa_total == 2
    assert r.qa_correct == 1
    assert r.qa_accuracy == 0.5
    assert [d.score for d in r.qa_details] == [1.5, 1.5]


def test_run_eval_rejects_a_string_backend_name():
    """The loop takes a resolved Backend only. A bare name would be a second
    string->Backend resolution site inside the loop, so it is a programming
    error, not something to silently resolve a second time."""
    from pocket_eval.eval_loop import run_eval

    with pytest.raises(TypeError, match="make_backend"):
        run_eval("ngram", CORPUS, ITEMS, with_ppl=False)


def test_average_logprob_is_shared():
    """core.average_logprob is now exercised through NgramLM — one implementation."""
    from pocket_eval.core import PerplexityError, average_logprob

    with pytest.raises(PerplexityError):
        average_logprob([], lambda prev, tok: -1.0)
    # a fixed scorer makes the math exact: mean of three -1.0s
    assert average_logprob(["a", "b", "c"], lambda prev, tok: -1.0) == -1.0
    # NgramLM's mean_logprob routes through the same function
    assert LM.mean_logprob(["flash", "loans"]) == pytest.approx(
        average_logprob(["flash", "loans"], LM.logprob), abs=1e-12
    )


# ------------------------------------------------------------------ corpus query seam
def test_perplexity_command_calls_only_score_corpus(monkeypatch, capsys):
    """The perplexity command asks the seam exactly once, through score_corpus.
    A separate corpus_ppl member is never consulted, even when it exists."""
    from pocket_eval import backends
    from pocket_eval.cli import main

    calls: list[str] = []

    class SpyBackend:
        name = "spy"
        seed = None

        def answer(self, question, options):
            return (0, 0.0)

        def score_corpus(self, corpus):
            calls.append("score_corpus")
            return CorpusScore(perplexity=8.25, tokens=2)

        def corpus_ppl(self, corpus):
            calls.append("corpus_ppl")
            return 99.0

        def report_notes(self):
            return []

    monkeypatch.setattr(backends, "make_backend", lambda *a, **k: SpyBackend())
    assert main(["perplexity", "hello", "--backend", "ngram"]) == 0
    assert calls == ["score_corpus"]  # one corpus query, not two
    assert "8.25" in capsys.readouterr().out


def test_backend_seam_has_one_corpus_query():
    """The seam exposes exactly one corpus query — score_corpus, returning
    perplexity plus the token count. A backend with no corpus_ppl member
    satisfies it, and run_eval takes the perplexity from that single result."""
    from pocket_eval.cli import run_eval
    from pocket_eval.core import Backend

    class ScoreOnlyBackend:
        name = "score-only"
        seed = 3

        def answer(self, question, options):
            return (0, 1.0)

        def score_corpus(self, corpus):
            return CorpusScore(perplexity=12.5, tokens=4)

        def report_notes(self):
            return ["score-only note"]

    backend = ScoreOnlyBackend()
    assert isinstance(backend, Backend)
    items = [QaItem(id="a", topic="t", question="q1", options=("x", "y", "z", "w"), answer=0)]
    r = run_eval(backend, ["doc"], items, with_ppl=True)
    assert r.corpus_ppl == 12.5
    assert r.corpus_tokens == 4
    assert r.notes == ["score-only note"]


# ------------------------------------------------------------------ perplexity seam
def test_cli_perplexity_unsupported_backend_reports_none(monkeypatch, capsys):
    """A backend whose score_corpus reports no perplexity is reported as
    unsupported via the Backend seam — not a special-cased string branch."""
    from pocket_eval import backends
    from pocket_eval.cli import main
    from pocket_eval.core import CorpusScore

    monkeypatch.setattr(backends.NgramLM, "score_corpus", lambda self, corpus: CorpusScore(None, 0))
    assert main(["perplexity", "hello", "--backend", "ngram"]) == 1
    err = capsys.readouterr().err
    assert "cannot compute perplexity" in err


def test_cli_perplexity_hf_uses_seam(monkeypatch, capsys):
    """The huggingface perplexity path resolves via make_backend and calls
    score_corpus — not a direct corpus_perplexity bypass."""
    from pocket_eval import backends
    from pocket_eval.cli import main
    from pocket_eval.core import CorpusScore

    monkeypatch.setattr(backends.HFModel, "score_corpus", lambda self, corpus: CorpusScore(99.9, 11))
    assert main(["perplexity", "hello", "--backend", "huggingface", "--model", "x/y"]) == 0
    assert "99.90" in capsys.readouterr().out


# ------------------------------------------------- seam: report context
def test_run_eval_reads_report_context_from_the_seam():
    """Seed, corpus tokens, and notes come from the Backend seam — run_eval
    neither branches on a backend string nor reaches around to token_stats."""
    from pocket_eval.cli import run_eval
    from pocket_eval.core import CorpusScore

    class FakeBackend:
        name = "fake"
        seed = 11

        def answer(self, question, options):
            return (0, 1.5)  # always pick the first option, fixed score

        def score_corpus(self, corpus):
            return CorpusScore(perplexity=42.0, tokens=9)

        def report_notes(self):
            return ["fake note"]

    items = [
        QaItem(id="a", topic="t", question="q1", options=("x", "y", "z", "w"), answer=0),
        QaItem(id="b", topic="t", question="q2", options=("x", "y", "z", "w"), answer=3),
    ]
    r = run_eval(FakeBackend(), [], items, with_ppl=True)
    assert r.seed == 11
    assert r.corpus_ppl == 42.0
    assert r.corpus_tokens == 9
    assert r.notes == ["fake note"]


def test_two_object_paths_agree_on_report_context():
    """The factory and a directly built adapter produce the same report
    context when both reach run_eval as objects — the string path that used
    to bridge them is gone."""
    from pocket_eval.eval_loop import run_eval

    r_factory = run_eval(make_backend("ngram", CORPUS, seed=5), CORPUS, ITEMS, with_ppl=True)
    r_direct = run_eval(NgramLM(CORPUS, seed=5), CORPUS, ITEMS, with_ppl=True)
    assert r_factory == r_direct
    assert r_factory.seed == 5
    assert r_factory.corpus_ppl is not None
    assert r_factory.qa_correct == 10


def test_ngram_adapter_reports_scored_tokens_and_seed():
    from pocket_eval.core import CorpusScore

    lm = NgramLM(CORPUS, seed=7)
    score = lm.score_corpus(CORPUS)
    assert isinstance(score, CorpusScore)
    assert score.perplexity == pytest.approx(520.7238, abs=1e-3)
    assert score.tokens == 3487
    assert lm.seed == 7
    assert lm.report_notes() == [
        "ngram baseline: bundled add-1 bigram LM (stdlib-only, deterministic)"
    ]


def test_demo_note_comes_from_the_backend_seam(monkeypatch, capsys):
    """The bundled-bigram note is an adapter fact, not a CLI special case:
    swapping NgramLM.report_notes() changes what the demo reports, and the CLI
    must not inject its own hardcoded line on top of the seam."""
    from pocket_eval.cli import main

    monkeypatch.setattr(NgramLM, "report_notes", lambda self: ["seam note"])
    assert main(["demo", "--format", "json"]) == 0
    notes = json.loads(capsys.readouterr().out)["notes"]
    assert notes == ["seam note"]


def test_random_adapter_exposes_seed_note_and_no_corpus_score():
    from pocket_eval.core import CorpusScore

    rb = RandomBaseline(seed=3)
    assert rb.seed == 3
    assert rb.score_corpus(CORPUS) == CorpusScore(perplexity=None, tokens=0)
    assert rb.report_notes() == ["random baseline: uniform chance floor (seeded, deterministic)"]


def test_hf_adapter_score_corpus_reports_model_token_count():
    from pocket_eval.backends import HFModel
    from pocket_eval.core import CorpusScore

    runtime = _ScriptedRuntime(_FakeTokenizer(), loss_value=math.log(2.5))
    hf = HFModel("x/y", runtime=runtime)
    # 12 tokens in one doc: 11 shifted positions, the loss denominator
    docs = ["a b c d e f g h i j k l"]
    assert hf.score_corpus(docs) == CorpusScore(perplexity=2.5, tokens=11)
    assert hf.seed is None
    assert hf.report_notes() == []


# ------------------------------------------------- continuation score seam
def test_best_option_passes_raw_strings_not_token_lists():
    """The selector hands raw text to the scorer; tokenization belongs to the
    adapter that owns the tokenizer, so one call shape cannot hit two seams."""
    seen: list[tuple[str, str]] = []

    def scorer(question: str, option: str) -> float:
        seen.append((question, option))
        return float(len(option))

    pred, score = best_option("What token standard?  ", ("A B", "C"), scorer)
    assert seen == [
        ("What token standard?  ", "A B"),
        ("What token standard?  ", "C"),
    ]
    assert pred == 0  # "A B" is longer, so the length-based scorer prefers it
    assert score == 3.0


def _true_log_prob(question: str, option: str, lm: NgramLM) -> float:
    """True conditional log P(option | question): the joint sequence log-prob.

    Sum of per-token log-probs over question+option transitions minus the
    question's own. Unnormalized by length, which is exactly why it is not
    the default: it penalizes longer options mechanically.
    """
    q, o = tokenize(question), tokenize(option)
    full = q + o

    def seq_logp(tokens: list[str]) -> float:
        return sum(lm.logprob(tokens[i - 1] if i else None, tokens[i]) for i in range(len(tokens)))

    return seq_logp(full) - seq_logp(q)


def test_ngram_continuation_gain_formula_pinning():
    """The score is mean(full) - mean(question), pinned on a known item and
    explicitly distinguished from true log P (same item: -13.07651)."""
    it = ITEMS[0]
    q, opt = it.question, it.options[0]
    expected_gain = LM.mean_logprob(tokenize(q) + tokenize(opt)) - LM.mean_logprob(tokenize(q))

    score = LM.score_continuation(q, opt)  # raw strings, one tokenization seam
    assert score == pytest.approx(expected_gain, abs=1e-12)
    assert score == pytest.approx(0.010497695585079292, abs=1e-12)

    true_logp = _true_log_prob(q, opt, LM)
    assert true_logp == pytest.approx(-13.07650999666187, abs=1e-9)
    assert score != true_logp  # a difference of means is not a log-probability


def test_heuristic_beats_true_logp_and_the_gap_is_pinned():
    """Pin 10/12 for the heuristic and 4/12 for true log P, with 7/12
    divergences: switching the default to true log P would be a regression."""
    heuristic_correct = true_correct = divergent = 0
    for it in ITEMS:
        h_scores = [LM.score_continuation(it.question, opt) for opt in it.options]
        t_scores = [_true_log_prob(it.question, opt, LM) for opt in it.options]
        h_pred = max(range(4), key=lambda i: h_scores[i])
        t_pred = max(range(4), key=lambda i: t_scores[i])
        heuristic_correct += h_pred == it.answer
        true_correct += t_pred == it.answer
        divergent += h_pred != t_pred

    assert heuristic_correct == 10
    assert true_correct == 4
    assert divergent == 7
    heuristic_matches = sum(
        1
        for it in ITEMS
        if best_option(it.question, it.options, LM.score_continuation)[0] == it.answer
    )
    assert heuristic_matches == 10


# ------------------------------------------------- HF stub seam (no torch)
class _FakeTokenizer:
    """Word-level stand-in for an HF tokenizer; records every text it sees.

    Accepts a single string or a batch and returns batch-shaped output
    (``input_ids``/``attention_mask`` padded to a common width), like a fast
    tokenizer. ``truncate``/``max_length`` mirror the runtime contract so a
    test can pin what HFModel asks the tokenizer to do.
    """

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.vocab: dict[str, int] = {}

    def _id(self, token: str) -> int:
        if token not in self.vocab:
            self.vocab[token] = len(self.vocab) + 1  # 0 stays pad
        return self.vocab[token]

    def __call__(
        self,
        texts: str | list[str],
        *,
        truncate: bool = False,
        max_length: int | None = None,
    ) -> dict:
        batch = [texts] if isinstance(texts, str) else list(texts)
        self.texts.extend(batch)
        rows = [self._row(text) for text in batch]
        if truncate and max_length is not None:
            rows = [row[:max_length] for row in rows]
        width = max(len(row) for row in rows)
        ids = [row + [0] * (width - len(row)) for row in rows]
        mask = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
        return {"input_ids": ids, "attention_mask": mask}

    def _row(self, text: str) -> list[int]:
        pattern = r"""[a-z0-9]+(?:'[a-z0-9]+)?|-"""
        return [self._id(tok) for tok in re.findall(pattern, text.lower())]


class _ScriptedModel:
    """Model stub: scripted logits per transition. The final transition gets
    a bonus when the sequence ends in a preferred token."""

    def __init__(self, vocab: int = 64) -> None:
        self.preferred_final: set[int] = set()
        self.poison_row: int | None = None
        self.vocab = vocab
        self.seen_ids: list[list[int]] = []

    def __call__(self, ids, **kwargs) -> list[list[float]]:
        self.seen_ids.append(list(ids))
        rows = []
        # causal shift: len(ids) - 1 prediction rows, row i predicting ids[i + 1]
        for i in range(len(ids) - 1):
            row = [0.0] * self.vocab
            nxt = ids[i + 1]
            row[nxt] = 6.0 if (i == len(ids) - 2 and nxt in self.preferred_final) else 0.5
            rows.append(row)
        if self.poison_row is not None:
            rows[self.poison_row] = [math.nan] * len(rows[self.poison_row])
        return rows


class _ScriptedRuntime:
    """The runtime seam, scripted per test: tokenizer and model edges only.

    HFModel must call encode/logits/loss and nothing else, so this runtime
    runs the whole adapter offline with no transformers and no private
    patching; it fails loudly if a path it was not scripted for is taken.
    """

    def __init__(
        self,
        tokenizer: _FakeTokenizer,
        model: _ScriptedModel | None = None,
        loss_value: float | None = None,
        max_length: int | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._model = model
        self._loss_value = loss_value
        self.max_length = max_length
        self.encode_calls: list[tuple[list[str], bool]] = []
        self.loss_calls: list[tuple[list[list[int]], list[list[int]], list[list[int]]]] = []

    def encode(self, texts, *, truncate: bool = False):
        batch = [texts] if isinstance(texts, str) else list(texts)
        self.encode_calls.append((batch, truncate))
        enc = self._tokenizer(batch, truncate=truncate, max_length=self.max_length)
        return enc["input_ids"], enc["attention_mask"]

    def logits(self, ids):
        if self._model is None:
            raise AssertionError("scripted runtime has no model for logits")
        return self._model(ids)

    def loss(self, input_ids, attention_mask, labels):
        self.loss_calls.append((input_ids, attention_mask, labels))
        if self._loss_value is None:
            raise AssertionError("scripted runtime has no scripted loss")
        return self._loss_value


def _mean_logp_from_logits(logits: list[list[float]], ids: list[int]) -> float:
    """Test oracle: mean log-softmax probability of ids under causal logits."""
    total = 0.0
    for i, token_id in enumerate(ids[1:]):
        row = logits[i]
        row_max = max(row)
        log_z = row_max + math.log(math.fsum(math.exp(v - row_max) for v in row))
        total += row[token_id] - log_z
    return total / (len(ids) - 1)


def _hf_with_stubs(preferred_final: set[int] | None = None, vocab: int = 64):
    """HFModel with the runtime injected: a scripted tokenizer and model.

    No monkeypatching of HFModel privates — the runtime is the public
    constructor argument, so everything between the edges (encoding, the pure
    log-prob math, the subtraction, ranking, the corpus denominator) is the
    real adapter code.
    """
    tok = _FakeTokenizer()
    model = _ScriptedModel(vocab)
    if preferred_final is not None:
        model.preferred_final = preferred_final
    hf = HFModel("x/y", runtime=_ScriptedRuntime(tok, model))
    return hf, tok, model


def test_hf_score_continuation_scores_option_question_and_pair(monkeypatch):
    """The core policy scores the option alone (to let the adapter decide
    wordlessness), then the question, then the pair — three tokenizations of
    raw strings, no token-list join and re-tokenize, no second tokenizer."""
    hf, tok, model = _hf_with_stubs()
    question, option = "Which token standard?", "ERC-20"

    opt_ids = tok(option)["input_ids"][0]
    q_ids = tok(question)["input_ids"][0]
    full_ids = tok(question + " " + option)["input_ids"][0]
    tok.texts.clear()

    score = hf.score_continuation(question, option)

    # exactly three tokenizations of the raw strings — the option-only call is
    # the wordless decision, not a duplicate tokenizer
    assert tok.texts == [option, question, question + " " + option]
    # the model sees the tokenizer's ids for those raw strings
    assert model.seen_ids == [opt_ids, q_ids, full_ids]
    expected = _mean_logp_from_logits(model(full_ids), full_ids) - _mean_logp_from_logits(
        model(q_ids), q_ids
    )
    assert score == pytest.approx(expected, abs=1e-12)


def test_hf_best_option_ranks_by_continuation_gain(monkeypatch):
    hf, tok, model = _hf_with_stubs()
    question = "Which token standard?"
    # Two-token options: HF's causal seam refuses single-token sequences, and
    # the new policy scores the option alone, so a one-token option is
    # UnscoreableText (-inf) rather than rankable.
    options = ("alpha one", "beta two", "gamma three", "delta four")
    for opt in options:  # assign stable ids before scripting the final transition
        tok(opt)
    model.preferred_final = {tok.vocab["two"]}

    def oracle_gain(option: str) -> float:
        q_ids = tok(question)["input_ids"][0]
        full_ids = tok(question + " " + option)["input_ids"][0]
        return _mean_logp_from_logits(model(full_ids), full_ids) - _mean_logp_from_logits(
            model(q_ids), q_ids
        )

    expected = {i: oracle_gain(opt) for i, opt in enumerate(options)}
    pred, score = best_option(question, options, hf.score_continuation)
    assert pred == 1  # beta is the scripted favorite
    assert expected[1] > max(v for i, v in expected.items() if i != 1)
    assert score == pytest.approx(expected[pred], abs=1e-12)


def test_hf_corpus_denominator_excludes_padding():
    """The reported token count is the loss denominator: pads are masked in
    the labels and the causal shift drops one position per sequence."""
    from pocket_eval.backends import HFModel, shifted_token_count

    runtime = _ScriptedRuntime(_FakeTokenizer(), loss_value=2.5)
    hf = HFModel("x/y", runtime=runtime)

    score = hf.score_corpus(["a b c", "d e"])

    assert runtime.loss_calls == [
        ([[1, 2, 3], [4, 5, 0]], [[1, 1, 1], [1, 1, 0]], [[1, 2, 3], [4, 5, -100]])
    ]
    # 3 non-pad shifted positions: the first token of each row is dropped by
    # the causal shift and the pad is ignored. attention_mask.sum() would be
    # 5; counting pads would be 6.
    assert score.tokens == shifted_token_count([[1, 2, 3], [4, 5, -100]]) == 3
    assert score.perplexity == pytest.approx(math.exp(2.5))


def test_hf_corpus_truncates_and_score_text_does_not():
    """Corpus batches are capped at max_length; a single context is not
    truncated (score_text has always tokenized the whole string)."""
    runtime = _ScriptedRuntime(
        _FakeTokenizer(), model=_ScriptedModel(), loss_value=math.log(2.0), max_length=4
    )
    hf = HFModel("x/y", runtime=runtime, max_length=4)

    hf.score_text("a b c d e")
    score = hf.score_corpus(["a b c d e f"])

    assert runtime.encode_calls == [(["a b c d e"], False), (["a b c d e f"], True)]
    # the corpus call was capped at 4 tokens, then padded to a batch width;
    # the causal shift drops one position, so the denominator is 3
    assert runtime.loss_calls == [([[1, 2, 3, 4]], [[1, 1, 1, 1]], [[1, 2, 3, 4]])]
    assert score.tokens == 3
    assert score.perplexity == pytest.approx(2.0)


def test_hf_model_construction_is_lazy(monkeypatch):
    """Building the default backend must not import transformers/torch; the
    runtime loads on the first encode/logits/loss call."""
    import sys

    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    hf = HFModel("x/y")
    assert hf.name == "x/y"
    assert "transformers" not in sys.modules
    assert "torch" not in sys.modules


# ------------------------------------------------- continuation-gain policy (core)
def _fake_score_text(table: dict[str, float]):
    """Adapter stand-in: raw string -> mean log-prob from a fixed table.

    A missing string raises ``UnscoreableText`` — the benign case where the
    adapter genuinely cannot score that text (no tokens, too short for a
    causal LM). Real anomalies (NaN log-probs, out-of-range ids) are plain
    ``PerplexityError`` and are modelled by ``_plain_error_score_text``.
    """

    def score_text(text: str) -> float:
        if text not in table:
            raise UnscoreableText(f"not scoreable: {text!r}")
        return table[text]

    return score_text


def _unscoreable_score_text(table: dict[str, float]):
    """Adapter stand-in whose missing strings are the benign unscoreable case."""

    def score_text(text: str) -> float:
        if text not in table:
            raise UnscoreableText(f"unscoreable: {text!r}")
        return table[text]

    return score_text


def _plain_error_score_text(table: dict[str, float]):
    """Adapter stand-in whose failures are real PerplexityError, not the
    benign UnscoreableText case (NaN/non-finite log-probs, out-of-range ids)."""

    def score_text(text: str) -> float:
        if text not in table:
            raise PerplexityError(f"cannot score: {text!r}")
        return table[text]

    return score_text


def _punct_dropping_score_text(table: dict[str, float]):
    """Adapter stand-in that ignores punctuation-only fragments.

    A tokenizer drops "..." entirely, so "q ..." scores as the question
    alone; this mimics that seam behavior for the wordless-option edge.
    """

    def score_text(text: str) -> float:
        key = " ".join(tokenize(text))
        if key == "":
            # A tokenizer dropped everything: the adapter has no tokens to
            # score, which is the benign unscoreable case.
            raise UnscoreableText(f"no tokens after tokenization: {text!r}")
        if key not in table:
            raise PerplexityError(f"not scoreable: {text!r}")
        return table[key]

    return score_text


def test_continuation_gain_is_joint_mean_minus_question_mean():
    """The policy lives in core: one difference of means, no adapter copy."""
    from pocket_eval.core import continuation_gain

    score_text = _fake_score_text({"q o": -1.0, "q": -2.0, "o": -3.0})
    assert continuation_gain(score_text, "q", "o") == pytest.approx(1.0)


def test_continuation_gain_empty_question_falls_back_to_option_mean():
    from pocket_eval.core import continuation_gain

    score_text = _fake_score_text({"o": -3.0})
    assert continuation_gain(score_text, "", "o") == pytest.approx(-3.0)


def test_continuation_gain_empty_option_is_minus_infinity():
    from pocket_eval.core import continuation_gain

    score_text = _fake_score_text({"q": -2.0})
    assert continuation_gain(score_text, "q", "") == -math.inf


def test_continuation_gain_punctuation_only_option_is_minus_infinity():
    """A punctuation-only option has no word tokens: it cannot be a
    continuation even when the question is scoreable. The old strip-only
    guard let it through and produced a 0.0 gain."""
    from pocket_eval.core import continuation_gain

    score_text = _punct_dropping_score_text({"q": -2.0, "q o": -1.0, "o": -3.0})
    assert continuation_gain(score_text, "q", "...") == -math.inf


def test_punctuation_only_option_cannot_win_best_option():
    """The wordless option must not win against a valid continuation. The
    valid option's gain is negative here, so the old 0.0 would win."""
    from pocket_eval.core import best_option, continuation_gain

    score_text = _punct_dropping_score_text({"q": -2.0, "q o": -3.0, "o": -4.0})
    pred, score = best_option(
        "q", ("...", "o"), lambda q, o: continuation_gain(score_text, q, o)
    )
    assert pred == 1
    assert score == pytest.approx(-1.0)


def test_punctuation_only_option_cannot_win_answer_question():
    from pocket_eval.core import answer_question

    score_text = _punct_dropping_score_text({"q": -2.0, "q o": -3.0, "o": -4.0})
    pred, score = answer_question("q", ("...", "o"), score_text)
    assert pred == 1
    assert score == pytest.approx(-1.0)


@pytest.mark.parametrize("option", ["", "   ", "\t\n", "..."])
def test_continuation_gain_empty_or_wordless_option_is_minus_infinity(option):
    """Empty/whitespace/wordless options stay -inf; the old strip-only guard
    let punctuation-only options through and produced a 0.0 gain."""
    from pocket_eval.core import continuation_gain

    score_text = _punct_dropping_score_text({"q": -2.0, "q o": -1.0, "o": -3.0})
    assert continuation_gain(score_text, "q", option) == -math.inf


def test_continuation_gain_unscoreable_question_degrades_not_invent():
    """An adapter that cannot score the question must not invent a log-prob:
    the gain degenerates to the option's unconditional mean."""
    from pocket_eval.core import continuation_gain

    score_text = _fake_score_text({"o": -3.0})
    assert continuation_gain(score_text, "q", "o") == pytest.approx(-3.0)


def test_plain_perplexity_error_on_option_propagates_out_of_continuation_gain():
    """Only UnscoreableText is a policy decision. A plain PerplexityError from
    the seam — e.g. NaN log-probs or an out-of-range token id — must propagate
    rather than be downgraded to -inf or to an option-only fallback."""
    from pocket_eval.core import continuation_gain

    score_text = _plain_error_score_text({"q": -2.0, "q o": -1.0})
    with pytest.raises(PerplexityError) as excinfo:
        continuation_gain(score_text, "q", "o")
    assert type(excinfo.value) is PerplexityError


def test_plain_perplexity_error_on_continuation_propagates_without_fallback():
    """A real anomaly on the full continuation must not be silently replaced by
    the option-only fallback that used to swallow PerplexityError."""
    from pocket_eval.core import continuation_gain

    seen: list[str] = []

    def score_text(text: str) -> float:
        seen.append(text)
        if text == "q o":
            raise PerplexityError("non-finite log-probability in the full sequence")
        return {"q": -2.0, "o": -3.0}[text]

    with pytest.raises(PerplexityError, match="non-finite log-probability"):
        continuation_gain(score_text, "q", "o")
    assert seen == ["o", "q", "q o"]  # no option-only fallback after the anomaly


def test_plain_perplexity_error_propagates_out_of_answer_question():
    from pocket_eval.core import answer_question

    score_text = _plain_error_score_text({"q": -2.0, "q o": -1.0})
    with pytest.raises(PerplexityError) as excinfo:
        answer_question("q", ("o",), score_text)
    assert type(excinfo.value) is PerplexityError


def test_unscoreable_option_is_minus_infinity_by_policy():
    """The benign UnscoreableText case is still a policy decision: the option
    cannot win, without pretending it scored zero."""
    from pocket_eval.core import answer_question, continuation_gain

    score_text = _fake_score_text(
        {"q": -2.0, "q o": -1.0, "q o2": -0.5, "o2": -3.0}
    )
    assert continuation_gain(score_text, "q", "o") == -math.inf
    pred, score = answer_question("q", ("o", "o2"), score_text)
    assert pred == 1
    assert score == pytest.approx(1.5)


def test_non_latin_option_is_not_wordless_for_core_policy():
    """core must not tokenize to decide wordlessness. WORD_RE is Latin-only, so
    tokenize('日本語') == [], but a Unicode-aware adapter scores it fine; the
    core must let the adapter decide and must not hand it -inf."""
    from pocket_eval.core import continuation_gain

    assert tokenize("日本語") == []  # the old core guard would have said wordless
    score_text = _fake_score_text({"q": -2.0, "q 日本語": -1.0, "日本語": -3.0})
    assert continuation_gain(score_text, "q", "日本語") == pytest.approx(1.0)


def test_ngram_adapter_wordless_option_is_minus_infinity():
    """The ngram seam raises UnscoreableText for a tokenless option, so the
    shared policy still yields -inf instead of a 0.0 gain."""
    assert LM.score_continuation("Flash loans must be repaid", "...") == -math.inf
    assert LM.score_continuation("", "...") == -math.inf


def test_hf_single_token_option_is_unscoreable_not_a_zero(monkeypatch):
    """HF refuses sequences shorter than two tokens as a causal LM, so a
    single-token option is UnscoreableText and the policy yields -inf rather
    than a stand-in gain (origin/main scored single tokens)."""
    hf, _, _ = _hf_with_stubs()
    assert hf.score_continuation("Which token standard?", "hi") == -math.inf


def test_answer_question_raises_when_every_option_is_unscoreable(monkeypatch):
    """HF one-token questions with single-token options used to return
    (0, -inf) for every option — a confident-looking rank of an unanswerable
    item. With every option -inf there is no ranked answer, so answer must
    raise PerplexityError and let run_eval fail loudly."""
    from pocket_eval.core import answer_question

    hf, _, _ = _hf_with_stubs()
    with pytest.raises(PerplexityError, match="unscoreable"):
        answer_question("hi", ("hi", "hey"), hf.score_text)


def test_answer_question_raises_when_all_options_unscoreable_fake():
    from pocket_eval.core import answer_question

    with pytest.raises(PerplexityError, match="unscoreable"):
        answer_question("q", ("o1", "o2"), _unscoreable_score_text({}))


def test_best_option_raises_when_all_options_unscoreable():
    from pocket_eval.core import best_option

    with pytest.raises(PerplexityError, match="unscoreable"):
        best_option("q", ("o1", "o2"), lambda q, o: -math.inf)


def test_ngram_score_text_raises_unscoreable_for_tokenless_text():
    """The ngram seam raises UnscoreableText (a PerplexityError) only for the
    benign tokenless case; plain PerplexityError stays available for real
    failures via mean_logprob/from_logprobs."""
    with pytest.raises(UnscoreableText):
        LM.score_text("...")
    assert issubclass(UnscoreableText, PerplexityError)
    with pytest.raises(PerplexityError):
        LM.perplexity("...")  # public perplexity keeps the base-class contract


def test_hf_nan_logprob_propagates_not_unscoreable():
    """A non-finite log-probability is a real model anomaly, not an
    unanswerable option: it must escape score_text and
    continuation_gain/answer_question as plain PerplexityError instead of
    becoming -inf or the option-only fallback."""
    model = _ScriptedModel()
    model.poison_row = 0
    hf = HFModel("x/y", runtime=_ScriptedRuntime(_FakeTokenizer(), model))
    with pytest.raises(PerplexityError) as excinfo:
        answer_question("Which token standard?", ("alpha one", "beta two"), hf.score_text)
    assert type(excinfo.value) is PerplexityError


def test_score_text_refuses_a_one_token_sequence(monkeypatch):
    """The causal adapter has no predecessor for a one-token sequence, so its
    seam refuses it with UnscoreableText (a PerplexityError) instead of a
    stand-in. The ngram adapter scores a single token through its unigram
    (see below)."""
    hf, _, _ = _hf_with_stubs()
    with pytest.raises(UnscoreableText) as excinfo:
        hf.score_text("hi")
    assert isinstance(excinfo.value, PerplexityError)


def test_ngram_score_text_scores_a_single_token():
    """The ngram adapter's unigram gives a single token a real unconditional
    mean; this is what the empty-question degenerate gain needs."""
    assert LM.score_text("hi") == pytest.approx(LM.mean_logprob(["hi"]), abs=1e-12)


def test_ngram_score_text_is_mean_logprob_of_raw_text():
    text = "Flash loans must be repaid in the same transaction"
    assert LM.score_text(text) == pytest.approx(LM.mean_logprob(tokenize(text)), abs=1e-12)


def test_ngram_single_token_option_empty_question_is_option_mean():
    """origin/main scored a single-token option's unconditional mean when the
    question was empty; the ngram seam must not turn that into -inf."""
    option = "hi"
    expected = LM.mean_logprob([option])
    assert math.isfinite(expected)
    assert LM.score_continuation("", option) == pytest.approx(expected)


def test_ngram_single_token_option_unscoreable_question_is_option_mean():
    """Same for a question with no word tokens (punctuation-only)."""
    option = "hi"
    assert LM.score_continuation("!!!", option) == pytest.approx(
        LM.mean_logprob([option])
    )


def test_ngram_empty_question_multi_token_option_still_option_mean():
    """The multi-token empty-question policy is unchanged."""
    option = "hi there"
    assert LM.score_continuation("", option) == pytest.approx(
        LM.mean_logprob(tokenize(option))
    )


def test_hf_score_text_is_mean_logprob_of_raw_text(monkeypatch):
    hf, tok, model = _hf_with_stubs()
    text = "Which token standard?"
    ids = tok(text)["input_ids"][0]
    assert hf.score_text(text) == pytest.approx(
        _mean_logp_from_logits(model(ids), ids), abs=1e-12
    )


def test_both_adapters_answer_through_core_answer_question(monkeypatch):
    """The public answer() is core.answer_question over the adapter's own
    score_text — the same policy, two tokenizers."""
    from pocket_eval.core import answer_question

    hf, _, _ = _hf_with_stubs(vocab=4096)
    for adapter in (LM, hf):
        for it in ITEMS[:4]:
            pred, score = adapter.answer(it.question, it.options)
            core_pred, core_score = answer_question(
                it.question, it.options, adapter.score_text
            )
            assert pred == core_pred
            assert score == pytest.approx(core_score, abs=1e-12)


def test_empty_edges_are_one_policy_for_both_adapters(monkeypatch):
    """Empty option -> -inf and empty question -> option mean, for the ngram
    and HF adapters alike (the two copies used to disagree here)."""
    from pocket_eval.core import continuation_gain

    hf, _, _ = _hf_with_stubs()
    for adapter in (LM, hf):
        assert (
            continuation_gain(adapter.score_text, "Which token standard?", "")
            == -math.inf
        )
        option = "ERC-20 is a token standard"
        assert continuation_gain(adapter.score_text, "", option) == pytest.approx(
            adapter.score_text(option), abs=1e-12
        )


def test_short_question_gets_no_fake_zero_stand_in(monkeypatch):
    """A one-token question has no context for a causal LM, so it degrades
    to the option's unconditional mean instead of subtracting a fake 0.0.
    The ngram adapter can score the first token through its unigram, so it
    returns the real difference of means."""
    from pocket_eval.core import continuation_gain

    hf, _, _ = _hf_with_stubs()
    option = "ERC-20 is a token standard"
    assert continuation_gain(hf.score_text, "hi", option) == pytest.approx(
        hf.score_text(option), abs=1e-12
    )
    assert continuation_gain(LM.score_text, "hi", option) == pytest.approx(
        LM.mean_logprob(tokenize("hi " + option)) - LM.mean_logprob(tokenize("hi")),
        abs=1e-12,
    )


def test_both_adapters_delegate_scoring_to_core(monkeypatch):
    """The policy is core.continuation_gain; adapters only supply score_text."""
    from pocket_eval import backends, core

    answer_calls: list[str] = []
    gain_calls: list[tuple[str, str]] = []
    real_answer_question = backends.answer_question
    real_gain = core.continuation_gain

    def spy_answer_question(question, options, score_text):
        answer_calls.append(question)
        return real_answer_question(question, options, score_text)

    def spy_gain(score_text, question, option):
        gain_calls.append((question, option))
        return real_gain(score_text, question, option)

    monkeypatch.setattr(backends, "answer_question", spy_answer_question)
    monkeypatch.setattr(core, "continuation_gain", spy_gain)
    hf, _, _ = _hf_with_stubs(vocab=4096)

    LM.answer("Which token standard?", ("alpha one", "beta two", "gamma three", "delta four"))
    hf.answer("Which token standard?", ("alpha one", "beta two", "gamma three", "delta four"))
    assert answer_calls == ["Which token standard?"] * 2  # one core call per adapter
    assert len(gain_calls) == 8  # 4 options x 2 adapters, all through core
    assert all(q == "Which token standard?" for q, _ in gain_calls)
