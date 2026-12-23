# agent-memory-mini LoCoMo retrieval benchmark

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

A retrieval-only benchmark on the public LoCoMo dataset (Maharana et al., ACL
2024, https://github.com/snap-research/locomo). No LLM, no API key, no
network at run time. This measures whether the gold evidence turns are
retrieved for each question. It does not measure answer quality, which is
what the headline LoCoMo scores from hosted memory products measure with an
LLM judge, so these numbers are not comparable to those scores.

## Method

- Dataset: `locomo10.json`, 10 conversations, sha256
  `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
  Downloaded at setup time, not vendored in this folder (see `.gitignore`).
- Ingest: every dialogue turn becomes one memory, text
  `[session date] Speaker: turn text`, tagged with its session, linked to
  the previous turn in the same session (for graph mode). 5,882 turns.
- Questions: categories 1 to 4 with gold evidence, 1,536 questions.
  Category 5 (adversarial, correct behaviour is refusal) is excluded, as in
  most retrieval evaluations. Categories: 1 multi-hop, 2 temporal,
  3 open-domain, 4 single-hop.
- Metrics: hit@k (at least one gold evidence turn in top k),
  evidence recall@k (fraction of gold evidence turns in top k), MRR@10,
  per-query latency, ingest time, store size.
- Systems: agent-memory-mini 0.9.0 from PyPI in BM25, semantic (local
  TF-IDF) and graph modes, plus two local baselines over the same turns:
  plain keyword overlap and standalone TF-IDF cosine.

## Results (2026-12-22, this machine)

| System | hit@1 | hit@5 | hit@10 | evidence recall@10 | MRR@10 | mean latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| agent-memory-mini BM25 | 0.3158 | 0.5449 | 0.6243 | 0.5623 | 0.4135 | 36.1 ms |
| agent-memory-mini semantic | 0.2786 | 0.5306 | 0.6113 | 0.5455 | 0.3859 | 40.8 ms |
| agent-memory-mini graph | 0.3158 | 0.5449 | 0.6243 | 0.5623 | 0.4242 | 121.9 ms |
| baseline keyword overlap | 0.3242 | 0.5286 | 0.5977 | 0.5356 | 0.4104 | 0.5 ms |
| baseline TF-IDF cosine | 0.2643 | 0.5273 | 0.6191 | 0.5567 | 0.3752 | 1.2 ms |

Ingest: 12.8 s for 5,882 turns. Store size: 2,185,702 bytes total across
the 10 conversation stores, 371.6 bytes per turn. Full numbers, including
per-category hit@5 and hit@10, are in `results.json`.

Reading the results honestly:

- BM25 mode has the best hit@5, hit@10 and evidence recall@10 of the five
  systems run here. The margin over the TF-IDF baseline at hit@10 is small
  (0.6243 vs 0.6191).
- Semantic mode is weaker overall but better on multi-hop questions
  (category 1 hit@10 0.5177 vs 0.4397 for BM25). A hybrid ranker is the
  obvious next improvement.
- Graph mode did not change hit@k in this setup, it only improved MRR
  (0.4242 vs 0.4135), and it is about 3x slower. Session-chain links are a
  weak graph; real note links would be a fairer test.
- Latency is the weak point: agent-memory-mini rescans its JSONL store per
  query, so it is far slower per query than the in-memory baselines at this
  store size. An index would close most of that gap.
- Multi-hop (category 1) and open-domain (category 3) retrieval are hard
  for every system here. That is expected without embeddings or an LLM.

## Competitors

No competitor numbers are claimed here. Mem0, Zep, Letta and similar systems
were not run: their standard setups need an LLM and embedder (paid API key
or local models, neither available in this run), and their published LoCoMo
scores are LLM-judged answer accuracy, not retrieval hit rate, so copying
them into this table would be misleading. The fair next step is a local
Mem0 run with local models, or an answer-accuracy run with the same judge
for every system. LongMemEval retrieval (session and turn recall labels)
is also feasible without a key and is the natural second dataset.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -fsSL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10.json
.venv/bin/python benchmark.py
```

Full run took about 5 minutes on this machine, mostly agent-memory-mini
store rescans.
