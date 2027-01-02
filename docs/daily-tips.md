# pocket-eval tips of the day

> Maintained by `scripts/daily_update.py` (Daily Green automation) — one
> dated, non-empty evaluation tip per day, rotated from the pool in
> `scripts/tips_pool.json`. Pause by creating a `.daily-pause` file in the
> repo root, or unload the scheduler job (see README, Daily Green).


## 2026-08-24 — Eval tip of the day: A lexical baseline shows what counting buys

An n-gram model over your corpus is the cheapest known answer. Models that cannot beat it on definitional trivia are not 'thinking' — they are re-emitting training statistics.

> `pocket-eval qa --backend ngram`


## 2026-08-25 — Eval tip of the day: One run is a rumor

LLM evaluation is noisy: sampling, tie-breaking and batching shift scores. Report seeds, repeat runs, and treat single-run numbers as anecdotes, not evidence.

> `pocket-eval qa --backend ngram --seed 7`


## 2026-08-26 — Eval tip of the day: Perplexity is a fluency meter, not a reasoning meter

Perplexity measures how well a model predicts tokens. Tiny models can score low perplexity on memorized text yet fail every reasoning question; report both.

> `pocket-eval demo`


## 2026-08-27 — Eval tip of the day: Leakage is the silent inflator

If benchmark text appears in pretraining data, scores are rent, not capability. Write your own items (this repo's mini-benchmark is original) or check overlap first.


## 2026-08-28 — Eval tip of the day: Contamination corrupts comparisons

Comparing model A on a benchmark B already saw in training is unfair. Keep a held-out set nobody shipped, and re-derive it when models get refreshed.


## 2026-08-29 — Eval tip of the day: Tokenization is part of the model

BPE boundaries change what a prompt means to the model. 'erc 20' tokenizes differently than 'erc-20' — normalize inputs the same way for every model you compare.


## 2026-08-30 — Eval tip of the day: Short options inflate accuracy

With 4 short options, a model can win by pattern-matching surface form. Vary option length and distractors or you will measure format, not understanding.


## 2026-08-31 — Eval tip of the day: Score, then squint

Look at per-item scores, not just accuracy. Flat scores near zero mean the model cannot discriminate options at all — that is a finding, and it explains the accuracy.

> `pocket-eval qa --backend huggingface --format json`


## 2026-09-01 — Eval tip of the day: Match the prompt format to the model family

Instruct-tuned models expect chat templates; base models expect raw text. Scoring with the wrong format degrades every number you publish.


## 2026-09-02 — Eval tip of the day: Determinism is a feature of harnesses

Same model + same seed + same input must give the same report. If your eval is not bit-reproducible, regressions are invisible and comparisons are marketing.

> `pocket-eval demo --format json`


## 2026-09-03 — Eval tip of the day: Bound the runtime dependency

An eval that needs a GPU or an API key cannot run in CI, so it never runs. Keep a deterministic offline baseline in the default path — it is your regression gate.


## 2026-09-04 — Eval tip of the day: Benchmarks rot; corpora rot

Domain language changes ('NFT', 'L2', 'AA') and models absorb old benchmarks. Refresh the corpus and the item set on a calendar, not when someone remembers.


## 2026-09-05 — Eval tip of the day: Sample size tells you what to believe

The difference between 8/12 and 10/12 on one mini-benchmark is weak evidence. Scale items to 100+ before claiming a model is better; use the mini version to sanity-check pipelines.


## 2026-09-06 — Eval tip of the day: Report the floor and the ceiling

Random chance (floor) and the lexical baseline (cheap ceiling) bracket every model score. Publish all three; a score without context is a headline, not a result.

> `pocket-eval demo`


## 2026-09-07 — Eval tip of the day: Human review is the terminal test

Automated metrics miss the label errors, ambiguous items and tricks. Every release, hand-audit a sample of items and a sample of model answers.


## 2026-09-08 — Eval tip of the day: Regression gates belong in CI

Pin golden numbers (this repo's tests do) so a dependency bump or a data edit that silently changes scores fails the build instead of drifting.

> `pytest tests/ -q`


## 2026-09-09 — Eval tip of the day: Domain corpora must be original

Scraping blog posts into an eval corpus imports license and leakage baggage. Write your own domain text; it costs an afternoon and pays in trust.


## 2026-09-10 — Eval tip of the day: Small models are probe assets

A 15M-parameter model is worthless as a capability claim and invaluable as a harness validator: it should run in seconds on the same CPU you develop on.

> `pocket-eval qa --backend huggingface --model sshleifer/tiny-gpt2`


## 2026-09-11 — Eval tip of the day: Log the exact inputs

Store tokenized prompts, option order and seeds with every report. You cannot debug a score you cannot reconstruct, and you will need to reconstruct it.


## 2026-09-12 — Eval tip of the day: Accuracy is one axis; cost and latency are the other two

A 3-point accuracy gain that triples latency may be a regression in production. Fold wall-clock time and peak memory into the leaderboard.


## 2026-09-13 — Eval tip of the day: Define the decision before you measure

'Which model deploys?' needs a threshold ('must beat the ngram baseline by 20 points on definitional items'). Metrics without decision rules get argued, not used.


## 2026-09-14 — Eval tip of the day: Version your eval

Pin the harness version, corpus hash and benchmark version in the report header. 'It scored 83%' means nothing without the eval's own version stamp.


## 2026-09-15 — Eval tip of the day: The best eval is boring

No surprise regressions, no leaked hints, reproducible in CI, one command. Glamour belongs in the model; rigor belongs in the harness.

> `pocket-eval demo`


## 2026-09-16 — Eval tip of the day: Chance level is a baseline, not a footnote

Always run a random baseline (pocket-eval: `--backend random`). If a model scores at or below the coin flip, nothing in your pipeline is measuring knowledge.

> `pocket-eval qa --backend random`


## 2026-09-17 — Eval tip of the day: A lexical baseline shows what counting buys

An n-gram model over your corpus is the cheapest known answer. Models that cannot beat it on definitional trivia are not 'thinking' — they are re-emitting training statistics.

> `pocket-eval qa --backend ngram`


## 2026-09-18 — Eval tip of the day: One run is a rumor

LLM evaluation is noisy: sampling, tie-breaking and batching shift scores. Report seeds, repeat runs, and treat single-run numbers as anecdotes, not evidence.

> `pocket-eval qa --backend ngram --seed 7`


## 2026-09-19 — Eval tip of the day: Perplexity is a fluency meter, not a reasoning meter

Perplexity measures how well a model predicts tokens. Tiny models can score low perplexity on memorized text yet fail every reasoning question; report both.

> `pocket-eval demo`


## 2026-09-20 — Eval tip of the day: Leakage is the silent inflator

If benchmark text appears in pretraining data, scores are rent, not capability. Write your own items (this repo's mini-benchmark is original) or check overlap first.


## 2026-09-21 — Eval tip of the day: Contamination corrupts comparisons

Comparing model A on a benchmark B already saw in training is unfair. Keep a held-out set nobody shipped, and re-derive it when models get refreshed.


## 2026-09-22 — Eval tip of the day: Tokenization is part of the model

BPE boundaries change what a prompt means to the model. 'erc 20' tokenizes differently than 'erc-20' — normalize inputs the same way for every model you compare.


## 2026-09-23 — Eval tip of the day: Short options inflate accuracy

With 4 short options, a model can win by pattern-matching surface form. Vary option length and distractors or you will measure format, not understanding.


## 2026-09-24 — Eval tip of the day: Score, then squint

Look at per-item scores, not just accuracy. Flat scores near zero mean the model cannot discriminate options at all — that is a finding, and it explains the accuracy.

> `pocket-eval qa --backend huggingface --format json`


## 2026-09-25 — Eval tip of the day: Match the prompt format to the model family

Instruct-tuned models expect chat templates; base models expect raw text. Scoring with the wrong format degrades every number you publish.


## 2026-09-26 — Eval tip of the day: Determinism is a feature of harnesses

Same model + same seed + same input must give the same report. If your eval is not bit-reproducible, regressions are invisible and comparisons are marketing.

> `pocket-eval demo --format json`


## 2026-09-27 — Eval tip of the day: Bound the runtime dependency

An eval that needs a GPU or an API key cannot run in CI, so it never runs. Keep a deterministic offline baseline in the default path — it is your regression gate.


## 2026-09-28 — Eval tip of the day: Benchmarks rot; corpora rot

Domain language changes ('NFT', 'L2', 'AA') and models absorb old benchmarks. Refresh the corpus and the item set on a calendar, not when someone remembers.


## 2026-09-29 — Eval tip of the day: Sample size tells you what to believe

The difference between 8/12 and 10/12 on one mini-benchmark is weak evidence. Scale items to 100+ before claiming a model is better; use the mini version to sanity-check pipelines.


## 2026-09-30 — Eval tip of the day: Report the floor and the ceiling

Random chance (floor) and the lexical baseline (cheap ceiling) bracket every model score. Publish all three; a score without context is a headline, not a result.

> `pocket-eval demo`


## 2026-10-01 — Eval tip of the day: Human review is the terminal test

Automated metrics miss the label errors, ambiguous items and tricks. Every release, hand-audit a sample of items and a sample of model answers.


## 2026-10-02 — Eval tip of the day: Regression gates belong in CI

Pin golden numbers (this repo's tests do) so a dependency bump or a data edit that silently changes scores fails the build instead of drifting.

> `pytest tests/ -q`


## 2026-10-03 — Eval tip of the day: Domain corpora must be original

Scraping blog posts into an eval corpus imports license and leakage baggage. Write your own domain text; it costs an afternoon and pays in trust.


## 2026-10-04 — Eval tip of the day: Small models are probe assets

A 15M-parameter model is worthless as a capability claim and invaluable as a harness validator: it should run in seconds on the same CPU you develop on.

> `pocket-eval qa --backend huggingface --model sshleifer/tiny-gpt2`


## 2026-10-05 — Eval tip of the day: Log the exact inputs

Store tokenized prompts, option order and seeds with every report. You cannot debug a score you cannot reconstruct, and you will need to reconstruct it.


## 2026-10-06 — Eval tip of the day: Accuracy is one axis; cost and latency are the other two

A 3-point accuracy gain that triples latency may be a regression in production. Fold wall-clock time and peak memory into the leaderboard.


## 2026-10-07 — Eval tip of the day: Define the decision before you measure

'Which model deploys?' needs a threshold ('must beat the ngram baseline by 20 points on definitional items'). Metrics without decision rules get argued, not used.


## 2026-10-08 — Eval tip of the day: Version your eval

Pin the harness version, corpus hash and benchmark version in the report header. 'It scored 83%' means nothing without the eval's own version stamp.


## 2026-10-09 — Eval tip of the day: The best eval is boring

No surprise regressions, no leaked hints, reproducible in CI, one command. Glamour belongs in the model; rigor belongs in the harness.

> `pocket-eval demo`


## 2026-10-10 — Eval tip of the day: Chance level is a baseline, not a footnote

Always run a random baseline (pocket-eval: `--backend random`). If a model scores at or below the coin flip, nothing in your pipeline is measuring knowledge.

> `pocket-eval qa --backend random`


## 2026-10-11 — Eval tip of the day: A lexical baseline shows what counting buys

An n-gram model over your corpus is the cheapest known answer. Models that cannot beat it on definitional trivia are not 'thinking' — they are re-emitting training statistics.

> `pocket-eval qa --backend ngram`


## 2026-10-12 — Eval tip of the day: One run is a rumor

LLM evaluation is noisy: sampling, tie-breaking and batching shift scores. Report seeds, repeat runs, and treat single-run numbers as anecdotes, not evidence.

> `pocket-eval qa --backend ngram --seed 7`


## 2026-10-13 — Eval tip of the day: Perplexity is a fluency meter, not a reasoning meter

Perplexity measures how well a model predicts tokens. Tiny models can score low perplexity on memorized text yet fail every reasoning question; report both.

> `pocket-eval demo`


## 2026-10-14 — Eval tip of the day: Leakage is the silent inflator

If benchmark text appears in pretraining data, scores are rent, not capability. Write your own items (this repo's mini-benchmark is original) or check overlap first.


## 2026-10-15 — Eval tip of the day: Contamination corrupts comparisons

Comparing model A on a benchmark B already saw in training is unfair. Keep a held-out set nobody shipped, and re-derive it when models get refreshed.


## 2026-10-16 — Eval tip of the day: Tokenization is part of the model

BPE boundaries change what a prompt means to the model. 'erc 20' tokenizes differently than 'erc-20' — normalize inputs the same way for every model you compare.


## 2026-10-17 — Eval tip of the day: Short options inflate accuracy

With 4 short options, a model can win by pattern-matching surface form. Vary option length and distractors or you will measure format, not understanding.


## 2026-10-18 — Eval tip of the day: Score, then squint

Look at per-item scores, not just accuracy. Flat scores near zero mean the model cannot discriminate options at all — that is a finding, and it explains the accuracy.

> `pocket-eval qa --backend huggingface --format json`


## 2026-10-19 — Eval tip of the day: Match the prompt format to the model family

Instruct-tuned models expect chat templates; base models expect raw text. Scoring with the wrong format degrades every number you publish.


## 2026-10-20 — Eval tip of the day: Determinism is a feature of harnesses

Same model + same seed + same input must give the same report. If your eval is not bit-reproducible, regressions are invisible and comparisons are marketing.

> `pocket-eval demo --format json`


## 2026-10-21 — Eval tip of the day: Bound the runtime dependency

An eval that needs a GPU or an API key cannot run in CI, so it never runs. Keep a deterministic offline baseline in the default path — it is your regression gate.


## 2026-10-22 — Eval tip of the day: Benchmarks rot; corpora rot

Domain language changes ('NFT', 'L2', 'AA') and models absorb old benchmarks. Refresh the corpus and the item set on a calendar, not when someone remembers.


## 2026-10-23 — Eval tip of the day: Sample size tells you what to believe

The difference between 8/12 and 10/12 on one mini-benchmark is weak evidence. Scale items to 100+ before claiming a model is better; use the mini version to sanity-check pipelines.


## 2026-10-24 — Eval tip of the day: Report the floor and the ceiling

Random chance (floor) and the lexical baseline (cheap ceiling) bracket every model score. Publish all three; a score without context is a headline, not a result.

> `pocket-eval demo`


## 2026-10-25 — Eval tip of the day: Human review is the terminal test

Automated metrics miss the label errors, ambiguous items and tricks. Every release, hand-audit a sample of items and a sample of model answers.


## 2026-10-26 — Eval tip of the day: Regression gates belong in CI

Pin golden numbers (this repo's tests do) so a dependency bump or a data edit that silently changes scores fails the build instead of drifting.

> `pytest tests/ -q`


## 2026-10-27 — Eval tip of the day: Domain corpora must be original

Scraping blog posts into an eval corpus imports license and leakage baggage. Write your own domain text; it costs an afternoon and pays in trust.


## 2026-10-28 — Eval tip of the day: Small models are probe assets

A 15M-parameter model is worthless as a capability claim and invaluable as a harness validator: it should run in seconds on the same CPU you develop on.

> `pocket-eval qa --backend huggingface --model sshleifer/tiny-gpt2`


## 2026-10-29 — Eval tip of the day: Log the exact inputs

Store tokenized prompts, option order and seeds with every report. You cannot debug a score you cannot reconstruct, and you will need to reconstruct it.


## 2026-10-30 — Eval tip of the day: Accuracy is one axis; cost and latency are the other two

A 3-point accuracy gain that triples latency may be a regression in production. Fold wall-clock time and peak memory into the leaderboard.


## 2026-10-31 — Eval tip of the day: Define the decision before you measure

'Which model deploys?' needs a threshold ('must beat the ngram baseline by 20 points on definitional items'). Metrics without decision rules get argued, not used.


## 2026-11-01 — Eval tip of the day: Version your eval

Pin the harness version, corpus hash and benchmark version in the report header. 'It scored 83%' means nothing without the eval's own version stamp.


## 2026-11-02 — Eval tip of the day: The best eval is boring

No surprise regressions, no leaked hints, reproducible in CI, one command. Glamour belongs in the model; rigor belongs in the harness.

> `pocket-eval demo`


## 2026-11-03 — Eval tip of the day: Chance level is a baseline, not a footnote

Always run a random baseline (pocket-eval: `--backend random`). If a model scores at or below the coin flip, nothing in your pipeline is measuring knowledge.

> `pocket-eval qa --backend random`


## 2026-11-04 — Eval tip of the day: A lexical baseline shows what counting buys

An n-gram model over your corpus is the cheapest known answer. Models that cannot beat it on definitional trivia are not 'thinking' — they are re-emitting training statistics.

> `pocket-eval qa --backend ngram`


## 2026-11-05 — Eval tip of the day: One run is a rumor

LLM evaluation is noisy: sampling, tie-breaking and batching shift scores. Report seeds, repeat runs, and treat single-run numbers as anecdotes, not evidence.

> `pocket-eval qa --backend ngram --seed 7`


## 2026-11-06 — Eval tip of the day: Perplexity is a fluency meter, not a reasoning meter

Perplexity measures how well a model predicts tokens. Tiny models can score low perplexity on memorized text yet fail every reasoning question; report both.

> `pocket-eval demo`


## 2026-11-07 — Eval tip of the day: Leakage is the silent inflator

If benchmark text appears in pretraining data, scores are rent, not capability. Write your own items (this repo's mini-benchmark is original) or check overlap first.


## 2026-11-08 — Eval tip of the day: Contamination corrupts comparisons

Comparing model A on a benchmark B already saw in training is unfair. Keep a held-out set nobody shipped, and re-derive it when models get refreshed.


## 2026-11-09 — Eval tip of the day: Tokenization is part of the model

BPE boundaries change what a prompt means to the model. 'erc 20' tokenizes differently than 'erc-20' — normalize inputs the same way for every model you compare.


## 2026-11-10 — Eval tip of the day: Short options inflate accuracy

With 4 short options, a model can win by pattern-matching surface form. Vary option length and distractors or you will measure format, not understanding.


## 2026-11-11 — Eval tip of the day: Score, then squint

Look at per-item scores, not just accuracy. Flat scores near zero mean the model cannot discriminate options at all — that is a finding, and it explains the accuracy.

> `pocket-eval qa --backend huggingface --format json`


## 2026-11-12 — Eval tip of the day: Match the prompt format to the model family

Instruct-tuned models expect chat templates; base models expect raw text. Scoring with the wrong format degrades every number you publish.


## 2026-11-13 — Eval tip of the day: Determinism is a feature of harnesses

Same model + same seed + same input must give the same report. If your eval is not bit-reproducible, regressions are invisible and comparisons are marketing.

> `pocket-eval demo --format json`


## 2026-11-14 — Eval tip of the day: Bound the runtime dependency

An eval that needs a GPU or an API key cannot run in CI, so it never runs. Keep a deterministic offline baseline in the default path — it is your regression gate.


## 2026-11-15 — Eval tip of the day: Benchmarks rot; corpora rot

Domain language changes ('NFT', 'L2', 'AA') and models absorb old benchmarks. Refresh the corpus and the item set on a calendar, not when someone remembers.


## 2026-11-16 — Eval tip of the day: Sample size tells you what to believe

The difference between 8/12 and 10/12 on one mini-benchmark is weak evidence. Scale items to 100+ before claiming a model is better; use the mini version to sanity-check pipelines.


## 2026-11-17 — Eval tip of the day: Report the floor and the ceiling

Random chance (floor) and the lexical baseline (cheap ceiling) bracket every model score. Publish all three; a score without context is a headline, not a result.

> `pocket-eval demo`


## 2026-11-18 — Eval tip of the day: Human review is the terminal test

Automated metrics miss the label errors, ambiguous items and tricks. Every release, hand-audit a sample of items and a sample of model answers.


## 2026-11-19 — Eval tip of the day: Regression gates belong in CI

Pin golden numbers (this repo's tests do) so a dependency bump or a data edit that silently changes scores fails the build instead of drifting.

> `pytest tests/ -q`


## 2026-11-20 — Eval tip of the day: Domain corpora must be original

Scraping blog posts into an eval corpus imports license and leakage baggage. Write your own domain text; it costs an afternoon and pays in trust.


## 2026-11-21 — Eval tip of the day: Small models are probe assets

A 15M-parameter model is worthless as a capability claim and invaluable as a harness validator: it should run in seconds on the same CPU you develop on.

> `pocket-eval qa --backend huggingface --model sshleifer/tiny-gpt2`


## 2026-11-22 — Eval tip of the day: Log the exact inputs

Store tokenized prompts, option order and seeds with every report. You cannot debug a score you cannot reconstruct, and you will need to reconstruct it.


## 2026-11-23 — Eval tip of the day: Accuracy is one axis; cost and latency are the other two

A 3-point accuracy gain that triples latency may be a regression in production. Fold wall-clock time and peak memory into the leaderboard.


## 2026-11-24 — Eval tip of the day: Define the decision before you measure

'Which model deploys?' needs a threshold ('must beat the ngram baseline by 20 points on definitional items'). Metrics without decision rules get argued, not used.


## 2026-11-25 — Eval tip of the day: Version your eval

Pin the harness version, corpus hash and benchmark version in the report header. 'It scored 83%' means nothing without the eval's own version stamp.


## 2026-11-26 — Eval tip of the day: The best eval is boring

No surprise regressions, no leaked hints, reproducible in CI, one command. Glamour belongs in the model; rigor belongs in the harness.

> `pocket-eval demo`


## 2026-11-27 — Eval tip of the day: Chance level is a baseline, not a footnote

Always run a random baseline (pocket-eval: `--backend random`). If a model scores at or below the coin flip, nothing in your pipeline is measuring knowledge.

> `pocket-eval qa --backend random`


## 2026-11-28 — Eval tip of the day: A lexical baseline shows what counting buys

An n-gram model over your corpus is the cheapest known answer. Models that cannot beat it on definitional trivia are not 'thinking' — they are re-emitting training statistics.

> `pocket-eval qa --backend ngram`


## 2026-11-29 — Eval tip of the day: One run is a rumor

LLM evaluation is noisy: sampling, tie-breaking and batching shift scores. Report seeds, repeat runs, and treat single-run numbers as anecdotes, not evidence.

> `pocket-eval qa --backend ngram --seed 7`


## 2026-11-30 — Eval tip of the day: Perplexity is a fluency meter, not a reasoning meter

Perplexity measures how well a model predicts tokens. Tiny models can score low perplexity on memorized text yet fail every reasoning question; report both.

> `pocket-eval demo`


## 2026-12-01 — Eval tip of the day: Leakage is the silent inflator

If benchmark text appears in pretraining data, scores are rent, not capability. Write your own items (this repo's mini-benchmark is original) or check overlap first.


## 2026-12-02 — Eval tip of the day: Contamination corrupts comparisons

Comparing model A on a benchmark B already saw in training is unfair. Keep a held-out set nobody shipped, and re-derive it when models get refreshed.


## 2026-12-03 — Eval tip of the day: Tokenization is part of the model

BPE boundaries change what a prompt means to the model. 'erc 20' tokenizes differently than 'erc-20' — normalize inputs the same way for every model you compare.


## 2026-12-04 — Eval tip of the day: Short options inflate accuracy

With 4 short options, a model can win by pattern-matching surface form. Vary option length and distractors or you will measure format, not understanding.


## 2026-12-05 — Eval tip of the day: Score, then squint

Look at per-item scores, not just accuracy. Flat scores near zero mean the model cannot discriminate options at all — that is a finding, and it explains the accuracy.

> `pocket-eval qa --backend huggingface --format json`


## 2026-12-06 — Eval tip of the day: Match the prompt format to the model family

Instruct-tuned models expect chat templates; base models expect raw text. Scoring with the wrong format degrades every number you publish.


## 2026-12-07 — Eval tip of the day: Determinism is a feature of harnesses

Same model + same seed + same input must give the same report. If your eval is not bit-reproducible, regressions are invisible and comparisons are marketing.

> `pocket-eval demo --format json`


## 2026-12-08 — Eval tip of the day: Bound the runtime dependency

An eval that needs a GPU or an API key cannot run in CI, so it never runs. Keep a deterministic offline baseline in the default path — it is your regression gate.


## 2026-12-09 — Eval tip of the day: Benchmarks rot; corpora rot

Domain language changes ('NFT', 'L2', 'AA') and models absorb old benchmarks. Refresh the corpus and the item set on a calendar, not when someone remembers.


## 2026-12-10 — Eval tip of the day: Sample size tells you what to believe

The difference between 8/12 and 10/12 on one mini-benchmark is weak evidence. Scale items to 100+ before claiming a model is better; use the mini version to sanity-check pipelines.


## 2026-12-11 — Eval tip of the day: Report the floor and the ceiling

Random chance (floor) and the lexical baseline (cheap ceiling) bracket every model score. Publish all three; a score without context is a headline, not a result.

> `pocket-eval demo`


## 2026-12-12 — Eval tip of the day: Human review is the terminal test

Automated metrics miss the label errors, ambiguous items and tricks. Every release, hand-audit a sample of items and a sample of model answers.


## 2026-12-13 — Eval tip of the day: Regression gates belong in CI

Pin golden numbers (this repo's tests do) so a dependency bump or a data edit that silently changes scores fails the build instead of drifting.

> `pytest tests/ -q`


## 2026-12-14 — Eval tip of the day: Domain corpora must be original

Scraping blog posts into an eval corpus imports license and leakage baggage. Write your own domain text; it costs an afternoon and pays in trust.


## 2026-12-15 — Eval tip of the day: Small models are probe assets

A 15M-parameter model is worthless as a capability claim and invaluable as a harness validator: it should run in seconds on the same CPU you develop on.

> `pocket-eval qa --backend huggingface --model sshleifer/tiny-gpt2`


## 2026-12-16 — Eval tip of the day: Log the exact inputs

Store tokenized prompts, option order and seeds with every report. You cannot debug a score you cannot reconstruct, and you will need to reconstruct it.


## 2026-12-17 — Eval tip of the day: Accuracy is one axis; cost and latency are the other two

A 3-point accuracy gain that triples latency may be a regression in production. Fold wall-clock time and peak memory into the leaderboard.


## 2026-12-18 — Eval tip of the day: Define the decision before you measure

'Which model deploys?' needs a threshold ('must beat the ngram baseline by 20 points on definitional items'). Metrics without decision rules get argued, not used.


## 2026-12-19 — Eval tip of the day: Version your eval

Pin the harness version, corpus hash and benchmark version in the report header. 'It scored 83%' means nothing without the eval's own version stamp.


## 2026-12-20 — Eval tip of the day: The best eval is boring

No surprise regressions, no leaked hints, reproducible in CI, one command. Glamour belongs in the model; rigor belongs in the harness.

> `pocket-eval demo`


## 2026-12-21 — Eval tip of the day: Chance level is a baseline, not a footnote

Always run a random baseline (pocket-eval: `--backend random`). If a model scores at or below the coin flip, nothing in your pipeline is measuring knowledge.

> `pocket-eval qa --backend random`


## 2026-12-22 — Eval tip of the day: A lexical baseline shows what counting buys

An n-gram model over your corpus is the cheapest known answer. Models that cannot beat it on definitional trivia are not 'thinking' — they are re-emitting training statistics.

> `pocket-eval qa --backend ngram`


## 2026-12-23 — Eval tip of the day: One run is a rumor

LLM evaluation is noisy: sampling, tie-breaking and batching shift scores. Report seeds, repeat runs, and treat single-run numbers as anecdotes, not evidence.

> `pocket-eval qa --backend ngram --seed 7`


## 2026-12-24 — Eval tip of the day: Perplexity is a fluency meter, not a reasoning meter

Perplexity measures how well a model predicts tokens. Tiny models can score low perplexity on memorized text yet fail every reasoning question; report both.

> `pocket-eval demo`


## 2026-12-25 — Eval tip of the day: Leakage is the silent inflator

If benchmark text appears in pretraining data, scores are rent, not capability. Write your own items (this repo's mini-benchmark is original) or check overlap first.


## 2026-12-26 — Eval tip of the day: Contamination corrupts comparisons

Comparing model A on a benchmark B already saw in training is unfair. Keep a held-out set nobody shipped, and re-derive it when models get refreshed.


## 2026-12-27 — Eval tip of the day: Tokenization is part of the model

BPE boundaries change what a prompt means to the model. 'erc 20' tokenizes differently than 'erc-20' — normalize inputs the same way for every model you compare.


## 2026-12-28 — Eval tip of the day: Short options inflate accuracy

With 4 short options, a model can win by pattern-matching surface form. Vary option length and distractors or you will measure format, not understanding.


## 2026-12-29 — Eval tip of the day: Score, then squint

Look at per-item scores, not just accuracy. Flat scores near zero mean the model cannot discriminate options at all — that is a finding, and it explains the accuracy.

> `pocket-eval qa --backend huggingface --format json`


## 2026-12-30 — Eval tip of the day: Match the prompt format to the model family

Instruct-tuned models expect chat templates; base models expect raw text. Scoring with the wrong format degrades every number you publish.


## 2026-12-31 — Eval tip of the day: Determinism is a feature of harnesses

Same model + same seed + same input must give the same report. If your eval is not bit-reproducible, regressions are invisible and comparisons are marketing.

> `pocket-eval demo --format json`


## 2027-01-01 — Eval tip of the day: Bound the runtime dependency

An eval that needs a GPU or an API key cannot run in CI, so it never runs. Keep a deterministic offline baseline in the default path — it is your regression gate.


## 2027-01-02 — Eval tip of the day: Benchmarks rot; corpora rot

Domain language changes ('NFT', 'L2', 'AA') and models absorb old benchmarks. Refresh the corpus and the item set on a calendar, not when someone remembers.

