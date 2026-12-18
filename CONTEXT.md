# Domain Context — pocket-eval

## Scope
This repo's domain vocabulary and architectural decisions.

## Glossary
See parent CONTEXT.md for shared domain terms.

- **Backend** — the evaluation seam: any object with `name`, `answer(question, options) -> (idx, score)`, and `score_corpus(corpus) -> CorpusScore(perplexity, tokens)` — the only corpus query, so callers never re-tokenize or ask a second way. The eval loop (`run_eval`) branches on nothing — every backend-specific decision lives behind this interface. Implementations: `NgramLM` (bundled bigram scorer), `RandomBaseline` (seeded chance floor), `HFModel` (optional Hugging Face). CLI strings ("ngram" | "random" | "huggingface") become Backends exactly once, in `backends.make_backend`.

## Architecture Decisions
See `docs/adr/`.

## Hot Spots
- `pocket_eval/cli.py` — `main`: CLI argument parsing and command dispatch
- `pocket_eval/eval_loop.py` — `run_eval`: the QA / perplexity loop behind the `Backend` seam
- `pocket_eval/backends.py` — backend implementations + `make_backend` factory
- `pocket_eval/dataset.py` — bundled corpus / benchmark loading + corpus statistics
- `pocket_eval/core.py` — eval math + the `Backend` protocol
