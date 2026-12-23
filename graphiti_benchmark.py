#!/usr/bin/env python3
"""Zep Graphiti retrieval layer in the same LoCoMo benchmark.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

Same dataset, same ingest text, same questions and same metrics as
benchmark.py. Graphiti (graphiti-core, the open-source engine behind Zep)
runs fully local, no API key:

- Embedded Relate graph driver (in-process, file backed), fresh store per
  conversation. No Neo4j or FalkorDB server.
- fastembed embedder, model BAAI/bge-small-en-v1.5 (the same embedding
  model agent-memory-mini and the Mem0 run use).
- Search is Graphiti's own hybrid edge search: BM25 fulltext plus cosine
  similarity over fact embeddings, fused with reciprocal rank fusion,
  limit 10, sim_min_score 0.0 so a full top 10 ranking is returned.

Important limitation: this bypasses Graphiti's LLM extraction pipeline.
Normally add_episode calls an LLM to extract entities and fact edges from
raw text; that needs an LLM (paid API key or a local model) and the
extracted facts would not match gold evidence turns one to one. Here each
dialogue turn is inserted directly as one fact edge (speaker node to the
other speaker node, fact text is the same "[session date] Speaker: turn"
string every system here ingests), with its episodic node for provenance,
using Graphiti's bulk write path. A dummy LLM client that raises if called
is configured, so no LLM is ever invoked. This therefore compares
Graphiti's retrieval layer only, like the Mem0 infer=False run, not the
full Zep product or its extraction quality, and not answer accuracy.
"""
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

from benchmark import load, metrics
from fastembed import TextEmbedding
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.relate_driver import RelateDriver
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client import LLMClient, LLMRuntime, LLMTransport
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk


class FastEmbedEmbedder(EmbedderClient):
    def __init__(self, model="BAAI/bge-small-en-v1.5"):
        self.model = TextEmbedding(model)

    async def create(self, input_data):
        if isinstance(input_data, str):
            input_data = [input_data]
        return list(next(iter(self.model.embed(list(input_data)))).astype(float))

    async def create_batch(self, input_data_list):
        return [list(v.astype(float)) for v in self.model.embed(input_data_list)]


class NoopCrossEncoder(CrossEncoderClient):
    async def rank(self, query, passages):
        return [(p, 0.0) for p in passages]


class DummyLLM(LLMClient):
    async def _generate_response(self, *args, **kwargs):
        raise RuntimeError("LLM must not be called in this benchmark")


def dir_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


async def run_conversation(conv, embedder, work_root, args_methods=("bm25", "cosine_similarity")):
    td = tempfile.mkdtemp(dir=work_root)
    graphiti = None
    try:
        driver = RelateDriver(database=os.path.join(td, "graph.db"))
        graphiti = Graphiti(
            graph_driver=driver,
            embedder=embedder,
            cross_encoder=NoopCrossEncoder(),
            llm_runtime=LLMRuntime(
                model=LLMTransport(DummyLLM(None)).model("dummy-no-llm")
            ),
        )
        await graphiti.build_indices_and_constraints()
        group_id = f"locomo-{conv['sample_id']}"

        speakers = []
        for turn in conv["turns"]:
            speaker = turn["text"].split(":", 1)[0]
            if speaker not in speakers:
                speakers.append(speaker)
        now = datetime.now(timezone.utc)
        nodes = {
            name: EntityNode(
                name=name, group_id=group_id, labels=["Entity"], summary=""
            )
            for name in speakers
        }
        texts = [f"[{turn['date']}] {turn['text']}" for turn in conv["turns"]]

        t0 = time.perf_counter()
        vectors = await embedder.create_batch(texts + speakers)
        for name, vec in zip(speakers, vectors[len(texts):]):
            nodes[name].name_embedding = vec
        episodes, episodic_edges, edges = [], [], []
        for turn, text, vec in zip(conv["turns"], texts, vectors):
            speaker = turn["text"].split(":", 1)[0]
            other = next((s for s in speakers if s != speaker), speaker)
            episode = EpisodicNode(
                name=turn["dia_id"],
                group_id=group_id,
                source=EpisodeType.message,
                source_description="locomo turn",
                content=text,
                valid_at=now,
                entity_edges=[],
            )
            edge = EntityEdge(
                name="SAID",
                fact=text,
                group_id=group_id,
                source_node_uuid=nodes[speaker].uuid,
                target_node_uuid=nodes[other].uuid,
                fact_embedding=vec,
                episodes=[episode.uuid],
                attributes={"dia_id": turn["dia_id"]},
                created_at=now,
            )
            episode.entity_edges = [edge.uuid]
            episodes.append(episode)
            edges.append(edge)
            episodic_edges.append(
                EpisodicEdge(
                    group_id=group_id,
                    source_node_uuid=episode.uuid,
                    target_node_uuid=nodes[speaker].uuid,
                    created_at=now,
                )
            )
        await add_nodes_and_edges_bulk(
            driver, episodes, episodic_edges, list(nodes.values()), edges, embedder
        )
        ingest_s = time.perf_counter() - t0
        store_bytes = dir_bytes(td)

        await graphiti.search(
            "warm up",
            group_ids=[group_id],
            scope="edges",
            search_methods=args_methods,
            reranker="rrf",
            limit=10,
            sim_min_score=0.0,
        )
        rows = []
        for q in conv["questions"]:
            t0 = time.perf_counter()
            res = await graphiti.search(
                q["question"],
                group_ids=[group_id],
                scope="edges",
                search_methods=args_methods,
                reranker="rrf",
                limit=10,
                sim_min_score=0.0,
            )
            latency = time.perf_counter() - t0
            retrieved = [
                e.attributes["dia_id"] for e in res.edges if e.attributes.get("dia_id")
            ]
            rows.append([q["evidence"], retrieved, latency, q["category"]])
        return {
            "rows": rows,
            "ingest_s": ingest_s,
            "store_bytes": store_bytes,
            "turns": len(conv["turns"]),
            "questions": len(conv["questions"]),
        }
    finally:
        if graphiti is not None:
            try:
                await graphiti.close()
            except Exception:
                pass
        shutil.rmtree(td, ignore_errors=True)


async def main_async(args):
    raw = Path(args.data).read_bytes()
    convs = load(args.data)
    work_root = os.path.expanduser("~/graphiti-bench-work")
    os.makedirs(work_root, exist_ok=True)
    checkpoint = {}
    if os.path.exists(args.checkpoint):
        checkpoint = json.loads(Path(args.checkpoint).read_text())
    embedder = FastEmbedEmbedder()
    for conv in convs:
        key = str(conv["sample_id"])
        if key in checkpoint:
            print(f"skip {key} (checkpoint)", flush=True)
            continue
        result = await run_conversation(conv, embedder, work_root, tuple(args.methods.split(",")))
        checkpoint[key] = result
        Path(args.checkpoint).write_text(json.dumps(checkpoint))
        print(
            f"done {key}: {result['turns']} turns, {result['questions']} questions, "
            f"ingest {result['ingest_s']:.1f}s",
            flush=True,
        )
    rows = []
    ingest_s = 0.0
    store_bytes = 0
    total_turns = 0
    for conv in convs:
        part = checkpoint[str(conv["sample_id"])]
        rows.extend([tuple(r) for r in part["rows"]])
        ingest_s += part["ingest_s"]
        store_bytes += part["store_bytes"]
        total_turns += part["turns"]
    from importlib.metadata import version as pkg_version

    results = {
        "benchmark": "LoCoMo retrieval (locomo10), categories 1-4, gold evidence turns",
        "created_by": "Umesh Tharuka Malaviarachchi at Xylos Labs",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "conversations": len(convs),
        "turns_ingested": total_turns,
        "questions": len(rows),
        "system": "zep-graphiti-retrieval-layer",
        "config": {
            "graphiti_core_version": pkg_version("graphiti-core"),
            "driver": "embedded Relate, fresh store per conversation",
            "embedder": "fastembed BAAI/bge-small-en-v1.5 (local ONNX, no API key)",
            "ingest": (
                "LLM extraction bypassed: one fact edge per turn with fact text "
                "[session date] Speaker: turn, bulk write path, dummy LLM that "
                "raises if called"
            ),
            "search": f"Graphiti edge search, methods {args.methods}, reciprocal rank fusion, limit 10, sim_min_score 0.0",
        },
        "ingest_seconds_total": round(ingest_s, 2),
        "store_bytes_total_all_conversations": store_bytes,
        "store_bytes_per_turn": round(store_bytes / total_turns, 1),
        "metrics": metrics(rows),
    }
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--out", default="results-graphiti.json")
    ap.add_argument("--methods", default="bm25,cosine_similarity")
    ap.add_argument(
        "--checkpoint",
        default=os.path.expanduser("~/graphiti-bench-work/checkpoint.json"),
    )
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
