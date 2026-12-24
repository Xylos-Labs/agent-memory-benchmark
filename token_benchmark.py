#!/usr/bin/env python3
"""Token savings benchmark: full history vs recall top-k on LoCoMo.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

For every LoCoMo question (categories 1 to 4, 1,536 questions) this
measures the size of the context an agent would send to an LLM in two
setups:

- full history: every turn of the conversation, formatted exactly as
  ingested ("[session date] Speaker: turn text", one turn per line).
  This is the no-memory baseline: paste the whole conversation into
  every prompt.
- recall top-k: only the top-k memories returned by agent-memory-mini
  hybrid recall (embeddings, local fastembed BAAI/bge-small-en-v1.5),
  one memory per line, for k = 5, 10, 20.

Tokens are counted with tiktoken cl100k_base, a disclosed approximation:
other model tokenizers differ by a few percent, but the ratio between
the two setups is what matters and it barely moves across tokenizers.
The question itself and any fixed prompt template are excluded from
both sides because they are identical either way. Output tokens are
not measured. This measures context size only: it does not measure
answer quality and it is not a bill saving claim, because real bills
also depend on caching, prompt design, output length and pricing.
Retrieval quality (hit@k, evidence recall@k) is reported beside the
token counts so the trade-off is visible: fewer tokens, and how often
the gold evidence is still in the context.
"""
import argparse, hashlib, json, os, statistics, tempfile, time
from pathlib import Path

import tiktoken
from agent_memory import Memory
from benchmark import load

KS = (5, 10, 20)
ENC = tiktoken.get_encoding("cl100k_base")


def ntok(text):
    return len(ENC.encode(text))


def stats(values):
    s = sorted(values)
    return {
        "mean": round(statistics.mean(s), 1),
        "median": round(statistics.median(s), 1),
        "p95": s[int(len(s) * 0.95)],
        "min": s[0],
        "max": s[-1],
        "total": sum(s),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--out", default="results-token.json")
    args = ap.parse_args()

    raw = Path(args.data).read_bytes()
    convs = load(args.data)
    work = os.path.expanduser("~/mem0-bench-work")
    os.makedirs(work, exist_ok=True)

    full_tokens = []          # per question
    recall_tokens = {k: [] for k in KS}
    oracle_tokens = []        # gold evidence turns only, a lower bound
    rows = []                 # (evidence, retrieved dia_ids) for hit@k
    per_conv = []
    ingest_s = 0.0

    for conv in convs:
        turn_text = {t["dia_id"]: f"[{t['date']}] {t['text']}" for t in conv["turns"]}
        full_ctx = "\n".join(turn_text[t["dia_id"]] for t in conv["turns"])
        full_n = ntok(full_ctx)
        with tempfile.TemporaryDirectory(dir=work) as td:
            mem = Memory(os.path.join(td, "memory.jsonl"))
            id_to_dia = {}
            prev = {}
            t0 = time.perf_counter()
            for turn in conv["turns"]:
                links = [prev[turn["session"]]] if turn["session"] in prev else None
                note = mem.remember(turn_text[turn["dia_id"]],
                                    tags=[turn["session"].replace("_", "-")], links=links)
                id_to_dia[note["id"]] = turn["dia_id"]
                prev[turn["session"]] = note["id"]
            mem.recall("warm up", limit=10, hybrid=True)
            ingest_s += time.perf_counter() - t0

            for q in conv["questions"]:
                hits = mem.recall(q["question"], limit=max(KS), hybrid=True)
                rows.append((q["evidence"], [id_to_dia[h["id"]] for h in hits if h["id"] in id_to_dia]))
                full_tokens.append(full_n)
                for k in KS:
                    recall_tokens[k].append(ntok("\n".join(h["text"] for h in hits[:k])))
                oracle_tokens.append(ntok("\n".join(
                    turn_text[d] for d in q["evidence"] if d in turn_text)))
        per_conv.append({"sample_id": conv["sample_id"], "turns": len(conv["turns"]),
                         "questions": len(conv["questions"]),
                         "full_history_tokens": full_n})
        print(f"done {conv['sample_id']}: {len(conv['turns'])} turns, "
              f"full history {full_n} tokens, {len(conv['questions'])} questions", flush=True)

    n = len(rows)
    full = stats(full_tokens)
    setups = {"full_history": full}
    for k in KS:
        s = stats(recall_tokens[k])
        s["reduction_vs_full_pct"] = round(100 * (1 - s["total"] / full["total"]), 2)
        s["full_to_recall_ratio"] = round(full["total"] / s["total"], 1)
        s["hit_at_k"] = round(sum(1 for ev, ret in rows if set(ev) & set(ret[:k])) / n, 4)
        s["evidence_recall_at_k"] = round(
            sum(len(set(ev) & set(ret[:k])) / len(set(ev)) for ev, ret in rows) / n, 4)
        setups[f"recall_top_{k}"] = s
    oracle = stats(oracle_tokens)
    oracle["reduction_vs_full_pct"] = round(100 * (1 - oracle["total"] / full["total"]), 2)
    setups["oracle_evidence_only"] = oracle

    results = {
        "benchmark": "LoCoMo context tokens, full history vs recall top-k (locomo10, categories 1-4)",
        "created_by": "Umesh Tharuka Malaviarachchi at Xylos Labs",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "conversations": len(convs),
        "turns_ingested": sum(c["turns"] for c in per_conv),
        "questions": n,
        "system": "agent-memory-mini 0.11.0 hybrid recall with embeddings (fastembed BAAI/bge-small-en-v1.5, local, no API key)",
        "tokenizer": "tiktoken cl100k_base (approximation; other tokenizers differ by a few percent)",
        "method": {
            "full_history": "all turns of the conversation per question, '[session date] Speaker: text' one per line",
            "recall_top_k": "top-k hybrid recall memories per question, one per line, k in 5/10/20 from one limit=20 recall",
            "excluded_both_sides": "the question text and any fixed prompt template (identical either way); output tokens not measured",
            "oracle": "gold evidence turns only, a lower bound no retriever can beat on size",
        },
        "ingest_seconds_total": round(ingest_s, 2),
        "per_conversation": per_conv,
        "context_tokens_per_question": setups,
        "caveats": [
            "Context size only. Answer quality is not measured here; hit@k and evidence recall@k show how often gold evidence survives the cut.",
            "Not a bill saving claim: real cost also depends on prompt caching, prompt design, output tokens and provider pricing.",
            "Full history is the naive no-memory baseline. A summarising or sliding-window agent would send less than full history and more than recall top-k.",
            "LoCoMo conversations are long (about 590 turns each); shorter histories shrink the ratio.",
        ],
    }
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(setups, indent=2))


if __name__ == "__main__":
    main()
