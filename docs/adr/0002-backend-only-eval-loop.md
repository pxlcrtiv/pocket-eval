# ADR-0002: `run_eval` takes a resolved Backend; one resolution site

- Status: accepted
- Date: 2026-12-14

## Context

ADR-0001 established the `Backend` seam and the rule that string→Backend
mapping happens exactly once, in `backends.make_backend`, with the string
never escaping the CLI parser boundary. In practice `run_eval` still accepted
`str | Backend`: with a string it called `make_backend` itself, and with an
object it ignored the `model`/`seed` parameters and derived the report context
from the object instead. That gave the loop two modes and two sources of truth
for `model`/`seed`, and made the observable behavior depend on the runtime
type of the first argument (`qa --backend ngram --model foo` reported
`model: foo` even though ngram has no model). It also made the loop depend on
the adapter/factory layer rather than only on `core.Backend`.

## Decision

1. `run_eval(backend, corpus, items, with_ppl)` takes a resolved `core.Backend`
   only. It derives `model=backend.name` and `seed=backend.seed` from the seam.
   The `make_backend` import, the `isinstance(backend, str)` branch, and the
   `model`/`seed` parameters are deleted. A bare string (or any non-Backend)
   raises `TypeError` naming `backends.make_backend()` — validation, not
   dispatch.
2. `cli.main` resolves once per command and passes the object: `qa` and `demo`
   call `backends.make_backend(...)`; `perplexity` already did. `make_backend`
   remains the only name→Adapter mapping in the codebase.
3. `--model` is scoped to `--backend huggingface`. On any other backend it is
   a usage error: exit 2 with a clear message, instead of being silently
   ignored or relabeling the report with a model id the adapter never loaded.
   `demo` has no `--model` flag.

## Consequences

- The eval loop depends only on `core.Backend`, not on the factory; the CLI
  owns all name resolution. A stray string is a programming error caught
  immediately instead of a silent second resolution.
- Golden behavior for documented invocations is unchanged (`demo`/`qa
  --backend ngram`: 10/12, PPL 520.7238, 3,487 tokens). The only intentional
  behavior change is `qa --backend ngram --model foo`, which now exits 2.
- `run_eval` is internal to the repo; the string mode had a single test anchor.
  The object-only contract also lets the QA loop stay unit-testable with a
  scripted fake that satisfies the protocol (including `score_corpus`).
- Supersedes the closing paragraph of ADR-0001, which described the dual
  string/object interface. ADR-0001's other points (single mapping site,
  shared `average_logprob`, removed dead regex) still stand.