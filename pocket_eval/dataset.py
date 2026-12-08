"""Bundled dataset access: corpus docs, QA benchmark, and corpus statistics.

One module owns the on-disk layout under ``pocket_eval/data`` so the CLI
adapter and the scoring backends never learn file paths or the benchmark's
JSON schema.
"""

from __future__ import annotations

import json
from pathlib import Path

from .core import QaItem, tokenize

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_corpus(data_dir: Path = DATA_DIR) -> list[str]:
    """Read bundled corpus markdown docs in stable filename order."""
    corpus_dir = data_dir / "corpus"
    docs = sorted(corpus_dir.glob("*.md"))
    if not docs:
        raise FileNotFoundError(f"no corpus docs under {corpus_dir}")
    return [d.read_text(encoding="utf-8") for d in docs]


def load_qa_bench(data_dir: Path = DATA_DIR) -> list[QaItem]:
    """Parse the bundled multiple-choice mini-benchmark into validated items."""
    bench_path = data_dir / "bench" / "qa_mini.json"
    raw = json.loads(bench_path.read_text(encoding="utf-8"))
    return [QaItem.from_dict(d) for d in raw["questions"]]


def token_stats(corpus_docs: list[str]) -> dict:
    """Deterministic corpus statistics for the report."""
    n_tokens = 0
    vocab: set[str] = set()
    for doc in corpus_docs:
        toks = tokenize(doc)
        n_tokens += len(toks)
        vocab.update(toks)
    return {"docs": len(corpus_docs), "tokens": n_tokens, "vocab": len(vocab)}
