#!/usr/bin/env python3
"""Mem0 OSS in the same LoCoMo retrieval benchmark. Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

Same dataset, same ingest text, same questions and same metrics as
benchmark.py. Mem0 runs fully local, no API key:

- mem0ai with the fastembed embedder provider, model BAAI/bge-small-en-v1.5
  (the same embedding model agent-memory-mini uses for its embeddings mode)
- qdrant vector store on local disk, fresh store per conversation
- infer=False on add, so each dialogue turn is stored raw, one memory per
  turn, and no LLM is called. This is not Mem0's default mode: with the
  default infer=True an LLM extracts facts first, which needs an LLM
  (paid API key or a local model) and changes what is stored, so gold
  evidence turns could not be matched one to one. This run therefore
  compares the retrieval layer only.
- search with top_k=10 and threshold=0.0 so a full top 10 ranking is
  always returned, matching the other systems in benchmark.py. Mem0's
  search itself is hybrid: semantic score plus BM25 keyword score plus
  entity boosts (mem0ai[nlp] / spaCy installed for lemmatization and
  entity extraction).

An ollama LLM provider is named in the config only because Mem0 requires
an LLM provider at init; with infer=False it is never called and no
ollama server is needed.
"""
import argparse, hashlib, json, os, shutil, tempfile, time
from pathlib import Path

os.environ["MEM0_TELEMETRY"] = "false"
# The sandbox NO_PROXY contains an IPv6 entry httpx cannot parse; the
# ollama client library reads it at import time even though it is unused.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

from benchmark import load, metrics
from mem0 import Memory


def dir_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def run_conversation(conv, work_root):
    td = tempfile.mkdtemp(dir=work_root)
    try:
        mem = Memory.from_config({
            "embedder": {"provider": "fastembed",
                         "config": {"model": "BAAI/bge-small-en-v1.5"}},
            "vector_store": {"provider": "qdrant",
                             "config": {"collection_name": "locomo",
                                        "path": os.path.join(td, "qdrant"),
                                        "embedding_model_dims": 384}},
            "llm": {"provider": "ollama", "config": {"model": "llama3.2"}},
            "history_db_path": os.path.join(td, "history.db"),
        })
        user_id = str(conv["sample_id"])
        t0 = time.perf_counter()
        for turn in conv["turns"]:
            mem.add(f"[{turn['date']}] {turn['text']}", user_id=user_id,
                    metadata={"dia_id": turn["dia_id"]}, infer=False)
        ingest_s = time.perf_counter() - t0
        store_bytes = dir_bytes(td)

        # Warm up model and spaCy loads so they are not in timed latency.
        mem.search("warm up", filters={"user_id": user_id}, top_k=10, threshold=0.0)

        rows = []
        for q in conv["questions"]:
            t0 = time.perf_counter()
            res = mem.search(q["question"], filters={"user_id": user_id},
                             top_k=10, threshold=0.0)
            latency = time.perf_counter() - t0
            retrieved = [r["metadata"]["dia_id"] for r in res["results"]
                         if r.get("metadata", {}).get("dia_id")]
            rows.append([q["evidence"], retrieved, latency, q["category"]])
        return {"rows": rows, "ingest_s": ingest_s, "store_bytes": store_bytes,
                "turns": len(conv["turns"]), "questions": len(conv["questions"])}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--out", default="results-mem0.json")
    ap.add_argument("--checkpoint", default=os.path.expanduser("~/mem0-bench-work/checkpoint.json"))
    args = ap.parse_args()

    raw = Path(args.data).read_bytes()
    convs = load(args.data)
    work_root = os.path.expanduser("~/mem0-bench-work")
    os.makedirs(work_root, exist_ok=True)

    checkpoint = {}
    if os.path.exists(args.checkpoint):
        checkpoint = json.loads(Path(args.checkpoint).read_text())

    for conv in convs:
        key = str(conv["sample_id"])
        if key in checkpoint:
            print(f"skip {key} (checkpoint)", flush=True)
            continue
        t0 = time.perf_counter()
        checkpoint[key] = run_conversation(conv, work_root)
        Path(args.checkpoint).write_text(json.dumps(checkpoint))
        print(f"done {key}: {len(conv['turns'])} turns, {len(conv['questions'])} questions, "
              f"ingest {checkpoint[key]['ingest_s']:.1f}s, wall {time.perf_counter() - t0:.1f}s",
              flush=True)

    rows = [tuple(r) for conv in convs for r in checkpoint[str(conv["sample_id"])]["rows"]]
    total_turns = sum(checkpoint[str(c["sample_id"])]["turns"] for c in convs)
    ingest_s = sum(checkpoint[str(c["sample_id"])]["ingest_s"] for c in convs)
    store_bytes = sum(checkpoint[str(c["sample_id"])]["store_bytes"] for c in convs)

    import mem0
    results = {
        "benchmark": "LoCoMo retrieval (locomo10), categories 1-4, gold evidence turns",
        "created_by": "Umesh Tharuka Malaviarachchi at Xylos Labs",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "conversations": len(convs),
        "turns_ingested": total_turns,
        "questions": len(rows),
        "system": "mem0-oss-fastembed-infer-false",
        "mem0ai_version": getattr(mem0, "__version__", "unknown"),
        "config": {
            "embedder": "fastembed BAAI/bge-small-en-v1.5 (local ONNX, no API key)",
            "vector_store": "qdrant local disk, fresh store per conversation",
            "infer": False,
            "llm": "none called (ollama provider named for init only)",
            "search": "top_k=10, threshold=0.0, hybrid semantic + BM25 + entity boosts",
            "ingest_text": "[session date] Speaker: turn text, one memory per turn",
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
