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

## Mem0 comparison (2026-12-23, same machine, same test)

Mem0 OSS (mem0ai 2.2.1) was run in this same benchmark, fully local, no
API key: fastembed embedder with BAAI/bge-small-en-v1.5 (the same embedding
model agent-memory-mini uses), qdrant vector store on local disk, fresh
store per conversation, `mem0ai[nlp]` installed so its lemmatization and
entity extraction work as intended. agent-memory-mini 0.10.0 hybrid recall
with embeddings was rerun the same day with the same protocol and
reproduced hit@10 0.7194 exactly. Full numbers are in `results-mem0.json`
and `results-hybrid.json`; code is `mem0_benchmark.py` and
`hybrid_benchmark.py`.

Important limitation: Mem0 was run with `infer=False`, so each dialogue
turn is stored raw and no LLM is called. That is not Mem0's default mode.
With the default `infer=True` an LLM extracts facts before storage, which
needs an LLM (paid API key or a local model) and changes what is stored,
so gold evidence turns could not be matched one to one. This comparison
therefore covers the retrieval layer only, not Mem0's full pipeline, and
not answer accuracy. Mem0 search itself is hybrid: semantic score plus
BM25 keyword score plus entity boosts. Search used top_k=10 and
threshold=0.0 so a full top 10 ranking is always returned, matching the
other systems here.

| System | hit@1 | hit@5 | hit@10 | evidence recall@10 | MRR@10 | mean latency | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 OSS, fastembed, infer=False | 0.3763 | 0.6504 | 0.7331 | 0.6632 | 0.4920 | 140.8 ms | 115.9 ms |
| agent-memory-mini 0.10.0 hybrid + embeddings | 0.3581 | 0.6296 | 0.7194 | 0.6467 | 0.4756 | 31.8 ms | 11.8 ms |

Ingest for 5,882 turns, including embedding every turn: Mem0 1,406.6 s,
agent-memory-mini 187.1 s. Store size per turn: Mem0 5,270.5 bytes,
agent-memory-mini 2,537.9 bytes (JSONL plus index and embedding caches).

Reading this honestly:

- Mem0's retrieval layer is ahead on quality in this test: hit@10 0.7331
  vs 0.7194, which is about 21 more questions out of 1,536 with a gold
  evidence turn in the top 10. It also leads on hit@1, hit@5, evidence
  recall@10 and MRR@10. Per category hit@10, Mem0 leads on multi-hop
  (0.7021 vs 0.6418), temporal (0.7850 vs 0.7757) and open-domain
  (0.5109 vs 0.4348); agent-memory-mini leads on single-hop
  (0.7551 vs 0.7479).
- agent-memory-mini is much faster and lighter in this run: mean search
  latency 31.8 ms vs 140.8 ms, p50 11.8 ms vs 115.9 ms, ingest about 7.5x
  faster, store about half the size per turn, and the core install stays
  dependency-free with embeddings as an optional extra.
- Neither number says anything about answer accuracy, which is what
  Mem0's published LoCoMo scores measure with an LLM judge. The fair next
  steps are a Mem0 `infer=True` run with a local LLM and an
  answer-accuracy run with the same judge for every system. Zep and Letta
  were not run. LongMemEval retrieval is also feasible without a key and
  is the natural second dataset.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -fsSL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10.json
.venv/bin/python benchmark.py
```

Full run took about 5 minutes on this machine, mostly agent-memory-mini
store rescans.

Mem0 and hybrid comparison runs (embedding model downloads once, then
offline; Mem0 ingest took about 23 minutes on this machine):

```bash
python3 -m venv .venv-mem0
.venv-mem0/bin/pip install "mem0ai[nlp]" fastembed ollama "agent-memory-mini[embeddings]==0.10.0"
.venv-mem0/bin/python mem0_benchmark.py
.venv-mem0/bin/python hybrid_benchmark.py
```
