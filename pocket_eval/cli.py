"""pocket-eval CLI — deterministic eval commands, keyless by default."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, backends
from .dataset import load_corpus, load_qa_bench, token_stats
from .eval_loop import run_eval

BACKENDS = ("ngram", "random", "huggingface")
EXIT_OK, EXIT_NO_BACKEND, EXIT_ERROR = 0, 2, 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pocket-eval",
        description="CPU-only, keyless LLM evaluation: perplexity + multiple-choice QA.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="full bundled evaluation (ngram + random baselines)")
    d.add_argument("--format", choices=("markdown", "json"), default="markdown")
    d.add_argument("--seed", type=int, default=7)

    c = sub.add_parser("perplexity", help="perplexity of a text or the bundled corpus")
    c.add_argument("text", nargs="?", help="text to score (default: whole bundled corpus)")
    c.add_argument("--backend", choices=BACKENDS, default="ngram")
    c.add_argument("--model", default=None, help="HF model id for --backend huggingface")
    c.add_argument("--json", action="store_true", help="print JSON result")

    q = sub.add_parser("qa", help="multiple-choice QA on the bundled mini-benchmark")
    q.add_argument("--backend", choices=BACKENDS, default="ngram")
    q.add_argument("--model", default=None, help="HF model id for --backend huggingface")
    q.add_argument("--seed", type=int, default=7)
    q.add_argument("--format", choices=("markdown", "json", "table"), default="table")

    m = sub.add_parser("corpus", help="stats about the bundled corpus")
    m.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    corpus = load_corpus()
    try:
        if args.command == "corpus":
            stats = token_stats(corpus)
            if args.json:
                print(json.dumps(stats, sort_keys=True))
            else:
                print(f"docs: {stats['docs']} | tokens: {stats['tokens']} | vocab: {stats['vocab']}")
            return EXIT_OK

        # --model is an HF-only option. On any other backend it is a usage
        # error (exit 2), not a dead parameter that quietly relabels the
        # report with a model id the adapter never loaded.
        model = getattr(args, "model", None)
        backend_name = getattr(args, "backend", None)
        if model is not None and backend_name is not None and backend_name != "huggingface":
            print(
                f"error: --model is only supported with --backend huggingface "
                f"(got {backend_name!r})",
                file=sys.stderr,
            )
            return EXIT_NO_BACKEND

        if args.command == "perplexity":
            backend_obj = backends.make_backend(args.backend, corpus, model=model)
            texts = [args.text] if args.text else corpus
            try:
                score = backend_obj.score_corpus(texts)
            except RuntimeError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_NO_BACKEND
            ppl = score.perplexity
            if ppl is None:
                print(f"error: --backend {args.backend} cannot compute perplexity", file=sys.stderr)
                return EXIT_ERROR
            if getattr(args, "json", False):
                print(json.dumps({"perplexity": ppl}, sort_keys=True))
            else:
                print(f"perplexity: {ppl:.2f}")
            return EXIT_OK

        if args.command == "qa":
            backend_obj = backends.make_backend(args.backend, corpus, model=args.model, seed=args.seed)
            items = load_qa_bench()
            report = run_eval(backend_obj, corpus, items, with_ppl=False)
            if args.format == "json":
                from .report import render_json

                print(render_json(report), end="")
            elif args.format == "markdown":
                from .report import render_markdown

                print(render_markdown(report))
            else:
                print(report.qa_summary)
                for d in report.qa_details:
                    mark = "correct" if d.correct else "missed  "
                    print(f"  {d.item_id}  {mark}  score={d.score:.4f}")
            return EXIT_OK

        if args.command == "demo":
            backend_obj = backends.make_backend("ngram", corpus, seed=args.seed)
            items = load_qa_bench()
            report = run_eval(backend_obj, corpus, items, with_ppl=True)
            if args.format == "json":
                from .report import render_json

                print(render_json(report), end="")
            else:
                from .report import render_markdown

                print(render_markdown(report))
            return EXIT_OK
    except Exception as exc:  # noqa: BLE001 - CLI boundary; report and exit non-zero
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())