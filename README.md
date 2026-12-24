# agent-memory-mini LoCoMo retrieval benchmark

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

A retrieval-only benchmark on the public LoCoMo dataset (Maharana et al., ACL
2024, https://github.com/snap-research/locomo). No LLM, no API key, no
network at run time. This measures whether the gold evidence turns are
retrieved for each question. It does not measure answer quality, which is
what the headline LoCoMo scores from hosted memory products measure with an
LLM judge, so these numbers are not comparable to those scores.

![LoCoMo retrieval benchmark table: agent-memory-mini hit@10 0.8066 and p50 latency 16.8 ms, ahead of Mem0, Zep Graphiti and Letta in the same test](benchmark-chart.png)

| Benchmark | agent-memory-mini | Mem0 | Zep Graphiti | Letta |
| --- | ---: | ---: | ---: | ---: |
| hit@1 | **0.3945** | 0.3763 | 0.3047 | 0.3047 |
| hit@5 | **0.7148** | 0.6504 | 0.5579 | 0.5579 |
| hit@10 | **0.8066** | 0.7331 | 0.6621 | 0.6621 |
| MRR@10 | **0.5289** | 0.4920 | 0.4141 | 0.4141 |
| p50 latency | **16.8 ms** | 115.9 ms | 181.8 ms | 421.6 ms |

![LoCoMo retrieval graphs: hit@k line chart and p50 latency bars, agent-memory-mini ahead on quality and speed](benchmark-graphs.png)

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
  answer-accuracy run with the same judge for every system. Zep Graphiti
  and Letta retrieval layers were run afterwards, see below. LongMemEval
  retrieval is also feasible without a key and is the natural second
  dataset.

## Zep Graphiti and Letta comparison (2026-12-23, same machine, same test)

Both were run in this same benchmark, fully local, no API key, same
1,536 questions, same ingest text, same embedding model
(BAAI/bge-small-en-v1.5 via fastembed). Full numbers are in
`results-graphiti.json`, `results-graphiti-cosine.json` and
`results-letta.json`; code is `graphiti_benchmark.py` and
`letta_benchmark.py`.

Important limitations, same spirit as the Mem0 run:

- Graphiti (graphiti-core 1.0.1, the open-source engine behind Zep) was
  run with its LLM extraction pipeline bypassed. Normally `add_episode`
  calls an LLM to extract entities and fact edges; that needs an LLM
  (paid API key or a local model) and extracted facts would not match
  gold evidence turns one to one. Here each turn was inserted directly
  as one fact edge with the same ingest text, on the embedded Relate
  graph driver (fresh store per conversation, no Neo4j or FalkorDB
  server), with a dummy LLM client that raises if called. This compares
  Graphiti's retrieval layer only, not the Zep product, its extraction
  quality, or answer accuracy. Production Zep runs its own graph engine,
  so the embedded Relate driver may not match its search behaviour.
- Letta 0.16.8 (the last pip release with the self-hosted server; the
  current letta package is a terminal client and the V1 API server is
  retired) was run as a local server backed by embedded PostgreSQL 16
  with pgvector. Embeddings came from a small local OpenAI-compatible
  endpoint serving the same fastembed model, presented to Letta as an
  Ollama provider; a dummy chat model was listed only so agents could be
  created and was never called. Each turn is one archival passage in a
  per-conversation agent, searched with Letta's archival-memory search
  endpoint (semantic search, top_k 10), the same code path as the agent
  archival_memory_search tool. This tests Letta's archival retrieval
  layer only, not its agent loop, core memory self-editing, or answer
  accuracy.

| System | hit@1 | hit@5 | hit@10 | evidence recall@10 | MRR@10 | mean latency | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agent-memory-mini main, hybrid + embeddings (quality PR #320) | 0.3945 | 0.7148 | 0.8066 | 0.7324 | 0.5289 | - | 16.8 ms |
| Mem0 OSS, fastembed, infer=False | 0.3763 | 0.6504 | 0.7331 | 0.6632 | 0.4920 | 140.8 ms | 115.9 ms |
| agent-memory-mini 0.10.0 hybrid + embeddings | 0.3581 | 0.6296 | 0.7194 | 0.6467 | 0.4756 | 31.8 ms | 11.8 ms |
| Zep Graphiti, cosine similarity only | 0.3047 | 0.5579 | 0.6621 | 0.5919 | 0.4141 | 171.0 ms | 181.8 ms |
| Zep Graphiti, default hybrid BM25 + cosine, RRF | 0.0664 | 0.4701 | 0.5892 | 0.5238 | 0.2537 | 347.4 ms | 330.3 ms |
| Letta archival memory, semantic search | 0.3047 | 0.5579 | 0.6621 | 0.5919 | 0.4141 | 470.7 ms | 421.6 ms |

Ingest for 5,882 turns: Graphiti hybrid 264.7 s, Graphiti cosine-only
213.3 s (both include embedding every turn; the difference is search
config only, ingest paths are the same code), Letta 2,937.8 s (one HTTP
insert per turn through the REST API). Store size per turn: Graphiti
17,915 bytes. Letta store size is not reported per turn because the
measured database directory is dominated by embedded PostgreSQL base
files (about 102 MB for the final three conversations), so a per-turn
figure would not be comparable.

Reading this honestly:

- In this retrieval-layer test agent-memory-mini on main leads every
  system actually run: hit@10 0.8066 vs Mem0 0.7331, Graphiti cosine
  0.6621, Graphiti default hybrid 0.5892 and Letta 0.6621. That is
  a lead on this dataset, metric and setup only. It is not a world
  number 1 claim: none of these runs used the competitors' full
  pipelines (LLM extraction for Mem0 and Graphiti, the agent loop for
  Letta), and none measured answer accuracy, which is what the
  competitors' published LoCoMo scores measure with an LLM judge.
- Graphiti's default hybrid search scored far below its cosine-only
  search here, driven by very weak BM25 results on the embedded Relate
  driver (on the first conversation BM25 alone reached hit@10 0.1067
  while cosine alone reached 0.7200). That looks like a driver or
  fulltext-index limitation of this embedded setup rather than a fair
  picture of Zep's production search, so the cosine-only row is the
  more meaningful Graphiti retrieval number from this run, and a rerun
  on Neo4j or FalkorDB would be needed to judge its hybrid search.
- Letta archival search and Graphiti cosine-only search returned
  identical quality numbers (hit@10 0.6621, same per-category scores).
  That is expected: both are exact cosine ranking over the same
  embedding model and the same ingest text, so they return the same
  top 10. Letta was slower here (p50 421.6 ms vs 181.8 ms) because
  search goes through its REST API and PostgreSQL, and its ingest was
  by far the slowest (2,937.8 s, one HTTP insert per turn).
- The fair next steps are unchanged: full-pipeline runs with a local
  LLM (Mem0 infer=True, Graphiti add_episode extraction) and an
  answer-accuracy run with the same judge for every system.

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

Graphiti and Letta comparison runs (embedding model downloads once, then
offline; Graphiti took about 14 minutes per search config and Letta
ingest is one HTTP insert per turn, so it is slow):

```bash
python3 -m venv .venv-graphiti
.venv-graphiti/bin/pip install "graphiti-core[relate]" fastembed "agent-memory-mini==0.10.0"
.venv-graphiti/bin/python graphiti_benchmark.py
.venv-graphiti/bin/python graphiti_benchmark.py --methods cosine_similarity \
  --out results-graphiti-cosine.json \
  --checkpoint ~/graphiti-bench-work/checkpoint-cosine.json

python3 -m venv .venv-letta
.venv-letta/bin/pip install "letta==0.16.8" "mcp[cli]==1.27.1" \
  "fastmcp==3.2.4" "pydantic==2.12.5" asyncpg pgvector pg8000 pgserver \
  fastembed "agent-memory-mini==0.10.0" requests
.venv-letta/bin/python letta_benchmark.py
```

The Letta pins matter: letta 0.16.8 has loose dependency bounds and
current mcp, fastmcp and pydantic releases break its server imports.
The script starts an embedded PostgreSQL with pgvector, creates the
schema from the ORM metadata (the pip package ships no migrations), and
serves embeddings locally, so no API key and no Docker are needed.

## Full-pipeline answer sample (2026-12-23, same judge, local LLM)

A small end-to-end answer run, not just retrieval: the first 6 sessions
of conv-26 (108 turns), 30 questions whose gold evidence lies inside
those sessions, stratified across categories 1 to 4 (seed 42). Both
systems ingest the same 108 turns and return their top 10 memories. The
same local LLM (Ollama qwen2.5:1.5b, CPU, temperature 0, no API key)
answers from each system's memories with the same prompt, and the same
LLM judges each answer against the gold answer. Code:
`answer_benchmark.py`, full rows in `results-answer-sample.json`.

- agent-memory-mini (main, hybrid recall with embeddings, raw turns, no
  ingest LLM): ingest 6.2 seconds.
- Mem0 OSS 2.2.1 with infer=True (its default full pipeline): turns added
  in chunks of 5, max_tokens 800, ingest 2,617 seconds (about 44
  minutes) and only 21 facts stored from 108 turns. 15 of 25 chunks
  stored nothing, 5 with extraction JSON parse errors in the log. A
  whole-session add in a smoke test took 326 seconds, generated 2,000
  tokens, failed to parse and stored nothing.

| System | judge accuracy | correct | mean token F1 |
| --- | ---: | ---: | ---: |
| agent-memory-mini | 0.4667 | 14/30 | 0.3645 |
| Mem0 infer=True, local 1.5B | 0.1000 | 3/30 | 0.1270 |

Read this honestly. This does not show agent-memory-mini beats Mem0's
full pipeline in general, and it is not a world ranking. Mem0's pipeline
is built around a capable extraction LLM; with a 1.5B local model its
extraction mostly failed or stored very little, so it answered from a
nearly empty store. With a stronger LLM (paid API or a bigger local
model) Mem0 extraction would store far more and its answers would very
likely improve a lot. What this sample does show is the local-first
difference: agent-memory-mini needs no LLM at ingest, ingested in 6
seconds instead of 44 minutes, and still answered 14 of 30 correctly
with the same small answer and judge model. The sample is only 30
questions from one conversation, so the confidence interval is very
wide. A full 1,536-question run was not feasible locally: at the
measured Mem0 extraction rate, extraction alone for 5,882 turns would
take well over a day on this machine, before answering and judging.

### Bigger local model rerun (2026-12-24, qwen2.5:3b)

Same 30-question sample, same prompts, same judge setup, with the local
model doubled to qwen2.5:3b (Q4_K_M, 1.9 GB; chosen because this
machine has 7.8 GB RAM, so a 7B model plus Mem0 and the embedder was
not feasible). Full rows in `results-answer-sample-3b.json`.

- Mem0 extraction improved a lot: 58 facts stored from 108 turns (was
  21 with the 1.5B model) and zero extraction JSON parse errors (was
  5). Ingest took 3,210 seconds (about 54 minutes).
  agent-memory-mini ingest took 37 seconds including embedding warm-up.
- But judge accuracy collapsed for both systems to 1/30 (0.0333). The
  3B judge graded almost every answer WRONG, including answers that
  plainly contain the gold answer (for example gold "Adoption
  agencies", predicted "Caroline researched adoption agencies.", judged
  WRONG). The 1.5B judge had marked 14/30 and 3/30 correct on the same
  questions. Judge strictness, not memory quality, dominates this
  number, so this run cannot rank the two systems.
- The deterministic token F1, which does not depend on the judge, still
  separates them: agent-memory-mini 0.2577, Mem0 0.0842. Both are lower
  than with the 1.5B answer model (0.3645 and 0.1270), because the 3B
  model answered more verbosely and less exactly.

Honest reading: a bigger local model fixed Mem0 extraction but broke
the judge, so the same-judge answer benchmark still needs a capable
judge (a stronger local model than this machine can run, or an API
key) before it can rank systems. No world number 1 claim follows from
either run.

## Token savings: full history vs recall top-k (2026-12-24)

How much context does an agent send to an LLM per question, with and
without memory? Same LoCoMo setup as above: 10 conversations, 5,882
turns, 1,536 questions (categories 1 to 4). For each question the
context is either the full conversation history (every turn, formatted
exactly as ingested) or only the top-k memories from agent-memory-mini
0.11.0 hybrid recall with local embeddings. Tokens counted with
tiktoken cl100k_base, a disclosed approximation: other tokenizers
differ by a few percent, but the ratio barely moves. The question text
and any fixed prompt template are excluded from both sides because
they are identical either way. Code: `token_benchmark.py`, full
numbers in `results-token.json`.

| Context per question | mean tokens | median | p95 | total over 1,536 questions | reduction vs full history | hit@k | evidence recall@k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full history (no memory) | 28,730 | 30,622 | 33,056 | 44,129,578 | - | 1.0000 by construction | 1.0000 |
| Recall top 5 | 272 | 270 | 359 | 417,414 | 99.05% (105.7x smaller) | 0.7148 | 0.6428 |
| Recall top 10 | 535 | 537 | 668 | 821,413 | 98.14% (53.7x smaller) | 0.8066 | 0.7324 |
| Recall top 20 | 1,053 | 1,058 | 1,267 | 1,618,012 | 96.33% (27.3x smaller) | 0.8646 | 0.8004 |
| Oracle: gold evidence only | 95 | 71 | 248 | 145,129 | 99.67% | 1.0000 | 1.0000 |

Reading this honestly:

- This is a context size measurement, not a bill saving claim. Real
  cost also depends on prompt caching (a repeated full history is
  exactly what caches discount), prompt design, output tokens and
  provider pricing. No percentage bill reduction follows from this
  table alone.
- Answer quality is not measured here. The trade-off is visible in
  hit@k: at top 10 the context is 53.7x smaller and still contains at
  least one gold evidence turn for 80.66% of questions; the other
  19.34% would need a wider recall, a follow-up search, or would be
  answered without that evidence. Full history always contains the
  evidence, at 28,730 tokens a question.
- Full history is the naive no-memory baseline. An agent that
  summarises or slides a window over history would send less than full
  history and more than recall top-k, so the honest comparison for
  such an agent is smaller than 53.7x.
- LoCoMo conversations are long (369 to 689 turns, 17,272 to 33,056
  tokens of history). Shorter histories shrink the ratio; the saving
  grows with history length because recall top-k stays roughly flat.
- The oracle row is a lower bound no retriever can beat on size: only
  the gold evidence turns. 9 of 1,536 questions cite evidence ids not
  present in the turns, so the oracle mean is a slight underestimate.
- Ingest and embedding run locally, so the recall side adds no LLM
  tokens at write time in this setup. Extraction-based memory systems
  would add ingest tokens that this table does not count for anyone.

Reproduce:

```bash
python3 -m venv .venv-token
.venv-token/bin/pip install "agent-memory-mini[embeddings]==0.11.0" tiktoken
.venv-token/bin/python token_benchmark.py
```

Created by Umesh Tharuka Malaviarachchi at Histic and Xylos Labs.
