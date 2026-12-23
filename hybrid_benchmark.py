#!/usr/bin/env python3
"""agent-memory-mini hybrid + embeddings in the same LoCoMo benchmark.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

Same dataset, ingest text, questions and metrics as benchmark.py, using
agent-memory-mini 0.10.0 recall(hybrid=True) with the optional local
embeddings extra (fastembed, BAAI/bge-small-en-v1.5, no API key). Hybrid
fuses BM25, TF-IDF and embedding rankings. Ingest time includes one
warm-up recall per conversation, which embeds every turn into the cache
sidecar, so ingest is comparable to systems that embed at add time.
"""
import argparse, hashlib, json, os, tempfile, time
from pathlib import Path

from agent_memory import Memory
from benchmark import load, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--out", default="results-hybrid.json")
    args = ap.parse_args()

    raw = Path(args.data).read_bytes()
    convs = load(args.data)
    rows = []
    ingest_s = 0.0
    store_bytes = 0
    total_turns = 0

    for conv in convs:
        total_turns += len(conv["turns"])
        with tempfile.TemporaryDirectory(dir=os.path.expanduser("~/mem0-bench-work")) as td:
            store = os.path.join(td, "memory.jsonl")
            mem = Memory(store)
            id_to_dia = {}
            prev_in_session = {}
            t0 = time.perf_counter()
            for turn in conv["turns"]:
                links = [prev_in_session[turn["session"]]] if turn["session"] in prev_in_session else None
                note = mem.remember(f"[{turn['date']}] {turn['text']}",
                                    tags=[turn["session"].replace("_", "-")], links=links)
                id_to_dia[note["id"]] = turn["dia_id"]
                prev_in_session[turn["session"]] = note["id"]
            mem.recall("warm up", limit=10, hybrid=True)  # embed all turns
            ingest_s += time.perf_counter() - t0
            store_bytes += sum(p.stat().st_size for p in Path(td).rglob("*") if p.is_file())

            for q in conv["questions"]:
                t0 = time.perf_counter()
                hits = mem.recall(q["question"], limit=10, hybrid=True)
                rows.append((q["evidence"],
                             [id_to_dia[h["id"]] for h in hits if h["id"] in id_to_dia],
                             time.perf_counter() - t0, q["category"]))
        print(f"done {conv['sample_id']}: {len(conv['turns'])} turns, "
              f"{len(conv['questions'])} questions", flush=True)

    results = {
        "benchmark": "LoCoMo retrieval (locomo10), categories 1-4, gold evidence turns",
        "created_by": "Umesh Tharuka Malaviarachchi at Xylos Labs",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "conversations": len(convs),
        "turns_ingested": total_turns,
        "questions": len(rows),
        "system": "agent-memory-mini-0.10.0-hybrid-embeddings",
        "config": {
            "embedder": "fastembed BAAI/bge-small-en-v1.5 (local ONNX, no API key)",
            "search": "recall hybrid=True, BM25 + TF-IDF + embeddings rank fusion, limit=10",
            "ingest_text": "[session date] Speaker: turn text, one memory per turn",
            "ingest_includes": "one warm-up recall per conversation embedding all turns",
        },
        "ingest_seconds_total": round(ingest_s, 2),
        "store_bytes_total_all_conversations": store_bytes,
        "store_bytes_per_turn": round(store_bytes / total_turns, 1),
        "metrics": metrics(rows),
    }
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
