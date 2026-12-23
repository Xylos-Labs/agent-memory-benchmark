#!/usr/bin/env python3
"""Letta archival memory in the same LoCoMo retrieval benchmark.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

Same dataset, same ingest text, same questions and same metrics as
benchmark.py. Letta 0.16.8 (the last pip release with the self-hosted
server; the current letta package is a terminal client and the V1 API
server is retired to an archive branch) runs fully local, no API key:

- Letta server subprocess backed by an embedded PostgreSQL 16 with
  pgvector (pgserver wheel, data dir in /tmp), because the 0.16.8 server
  requires Postgres; a temp LETTA_DIR holds the rest.
- Embeddings come from a small local OpenAI-compatible endpoint in this
  script serving fastembed BAAI/bge-small-en-v1.5 (the same embedding
  model agent-memory-mini and the Mem0 run use), presented to Letta as an
  Ollama provider because that is how Letta discovers local embedding
  models. A dummy chat model is listed only so an agent can be created;
  archival insert and search never call the LLM, and the endpoint raises
  the count if chat is ever requested.
- One agent per conversation. Every dialogue turn is inserted as one
  archival passage, text "[session date] Speaker: turn", tagged with its
  dia_id for scoring. Search is Letta's archival-memory search endpoint
  (semantic embedding search, the same code path as the agent
  archival_memory_search tool), top_k 10.

Important limitation: this tests Letta's archival retrieval layer only.
It does not test the agent loop, core memory self-editing, or answer
accuracy, which is where Letta's design differs most from a retrieval
library. No LLM is called at any point.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import requests
from benchmark import load, metrics
from fastembed import TextEmbedding

EMBED_PORT = 11499
LETTA_PORT = 8289
CHAT_CALLS = {"count": 0}


class EmbeddingEndpoint(BaseHTTPRequestHandler):
    model = None

    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json(
                {
                    "models": [
                        {"name": "bge-small-en-v1.5"},
                        {"name": "dummy-chat"},
                    ]
                }
            )
        elif self.path in ("/v1/models", "/models"):
            self._json(
                {
                    "object": "list",
                    "data": [
                        {"id": "bge-small-en-v1.5", "object": "model"},
                        {"id": "dummy-chat", "object": "model"},
                    ],
                }
            )
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/show":
            name = payload.get("name", "")
            if name == "bge-small-en-v1.5":
                self._json(
                    {
                        "capabilities": ["embedding"],
                        "model_info": {
                            "general.architecture": "bert",
                            "bert.embedding_length": 384,
                        },
                    }
                )
            else:
                self._json(
                    {
                        "capabilities": ["tools", "completion"],
                        "model_info": {
                            "general.architecture": "llama",
                            "llama.context_length": 8192,
                        },
                    }
                )
        elif self.path in ("/v1/embeddings", "/embeddings"):
            inputs = payload.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            vectors = [list(v.astype(float)) for v in self.model.embed(inputs)]
            self._json(
                {
                    "object": "list",
                    "model": payload.get("model", "bge-small-en-v1.5"),
                    "data": [
                        {"object": "embedding", "index": i, "embedding": v}
                        for i, v in enumerate(vectors)
                    ],
                    "usage": {"prompt_tokens": 0, "total_tokens": 0},
                }
            )
        elif self.path in ("/v1/chat/completions", "/chat/completions"):
            CHAT_CALLS["count"] += 1
            self._json({"error": "chat must not be called"}, 500)
        else:
            self._json({"error": "not found"}, 404)


def dir_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--out", default="results-letta.json")
    ap.add_argument(
        "--checkpoint",
        default=os.path.expanduser("~/letta-bench-work/checkpoint.json"),
    )
    args = ap.parse_args()

    raw = Path(args.data).read_bytes()
    convs = load(args.data)
    work_root = os.path.expanduser("~/letta-bench-work")
    os.makedirs(work_root, exist_ok=True)
    checkpoint = {}
    if os.path.exists(args.checkpoint):
        checkpoint = json.loads(Path(args.checkpoint).read_text())

    EmbeddingEndpoint.model = TextEmbedding("BAAI/bge-small-en-v1.5")
    embed_server = ThreadingHTTPServer(("127.0.0.1", EMBED_PORT), EmbeddingEndpoint)
    threading.Thread(target=embed_server.serve_forever, daemon=True).start()

    letta_dir = tempfile.mkdtemp(dir=work_root)
    import pgserver

    pgdata = tempfile.mkdtemp(dir="/tmp")
    pg = pgserver.get_server(pgdata)
    pg.psql("CREATE DATABASE letta;")
    # Letta rebuilds the DB URI and drops the user when the host is only a
    # unix socket, so proxy a local TCP port to the Postgres socket and
    # give Letta a plain TCP URI.
    import socket as socket_mod

    pg_socket = os.path.join(pgdata, ".s.PGSQL.5432")

    def proxy():
        listener = socket_mod.socket(socket_mod.AF_INET, socket_mod.SOCK_STREAM)
        listener.setsockopt(socket_mod.SOL_SOCKET, socket_mod.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 15432))
        listener.listen(50)
        while True:
            client, _ = listener.accept()
            upstream = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
            upstream.connect(pg_socket)
            for src, dst in ((client, upstream), (upstream, client)):
                threading.Thread(
                    target=_pump, args=(src, dst), daemon=True
                ).start()

    def _pump(src, dst):
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket_mod.SHUT_WR)
            except OSError:
                pass

    threading.Thread(target=proxy, daemon=True).start()
    env = dict(os.environ)
    env["LETTA_DIR"] = letta_dir
    env["letta_pg_uri"] = "postgresql://postgres:postgres@127.0.0.1:15432/letta"
    env["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{EMBED_PORT}"
    env.pop("OPENAI_API_KEY", None)
    # The pip package ships no migrations (the Docker entrypoint runs
    # them), so create the schema from the ORM metadata directly.
    pg.psql("CREATE EXTENSION IF NOT EXISTS vector;", )
    create_schema = (
        "import letta.orm as orm;"
        "from letta.orm.sqlalchemy_base import SqlalchemyBase;"
        "from sqlalchemy import create_engine;"
        "import os;"
        "engine = create_engine('postgresql+pg8000://postgres:postgres@127.0.0.1:15432/letta');"
        "SqlalchemyBase.metadata.create_all(engine);"
        "from sqlalchemy import text;"
        "c=engine.connect();"
        "c.execute(text('CREATE SEQUENCE IF NOT EXISTS messages_sequence_id_seq'));"
        "c.execute(text(\"ALTER TABLE messages ALTER COLUMN sequence_id SET DEFAULT nextval('messages_sequence_id_seq')\"));"
        "c.commit();"
        "print('schema created', len(SqlalchemyBase.metadata.tables))"
    )
    # extension must exist in the letta database, not the default one
    import subprocess as sp

    sp.run(
        [sys.executable, "-c",
         "from sqlalchemy import create_engine, text;"
         "e=create_engine('postgresql+pg8000://postgres:postgres@127.0.0.1:15432/letta');"
         "c=e.connect(); c.execute(text('CREATE EXTENSION IF NOT EXISTS vector')); c.commit()"],
        check=True,
    )
    sp.run([sys.executable, "-c", create_schema], check=True, env=env)
    letta_bin = str(Path(sys.executable).parent / "letta")
    server = subprocess.Popen(
        [letta_bin, "server", "--port", str(LETTA_PORT), "--host", "127.0.0.1"],
        env=env,
        stdout=open(os.path.join(work_root, "letta-server.log"), "w"),
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{LETTA_PORT}/v1"
    turns_this_run = 0
    try:
        for _ in range(120):
            try:
                r = requests.get(f"{base}/health", timeout=2)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            if server.poll() is not None:
                raise RuntimeError("letta server exited during startup, see log")
            time.sleep(2)
        else:
            raise RuntimeError("letta server did not become healthy")

        for conv in convs:
            key = str(conv["sample_id"])
            if key in checkpoint:
                print(f"skip {key} (checkpoint)", flush=True)
                continue
            r = requests.post(
                f"{base}/agents",
                json={
                    "name": f"locomo-{key}",
                    "model": "ollama/dummy-chat",
                    "embedding": "ollama/bge-small-en-v1.5",
                    "memory_blocks": [
                        {"label": "persona", "value": "benchmark"},
                        {"label": "human", "value": "benchmark"},
                    ],
                },
                timeout=120,
            )
            r.raise_for_status()
            agent_id = r.json()["id"]

            t0 = time.perf_counter()
            for turn in conv["turns"]:
                r = requests.post(
                    f"{base}/agents/{agent_id}/archival-memory",
                    json={
                        "text": f"[{turn['date']}] {turn['text']}",
                        "tags": [turn["dia_id"]],
                    },
                    timeout=120,
                )
                r.raise_for_status()
            ingest_s = time.perf_counter() - t0
            turns_this_run += len(conv["turns"])

            requests.get(
                f"{base}/agents/{agent_id}/archival-memory/search",
                params={"query": "warm up", "top_k": 10},
                timeout=120,
            )
            rows = []
            for q in conv["questions"]:
                t0 = time.perf_counter()
                r = requests.get(
                    f"{base}/agents/{agent_id}/archival-memory/search",
                    params={"query": q["question"], "top_k": 10},
                    timeout=120,
                )
                latency = time.perf_counter() - t0
                r.raise_for_status()
                retrieved = [
                    item["tags"][0]
                    for item in r.json()["results"]
                    if item.get("tags")
                ]
                rows.append([q["evidence"], retrieved, latency, q["category"]])
            checkpoint[key] = {
                "rows": rows,
                "ingest_s": ingest_s,
                "turns": len(conv["turns"]),
                "questions": len(conv["questions"]),
            }
            Path(args.checkpoint).write_text(json.dumps(checkpoint))
            print(
                f"done {key}: {len(conv['turns'])} turns, "
                f"{len(conv['questions'])} questions, ingest {ingest_s:.1f}s",
                flush=True,
            )
        store_bytes = dir_bytes(letta_dir) + dir_bytes(pgdata)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        embed_server.shutdown()
        try:
            pg.cleanup()
        except Exception:
            pass
        shutil.rmtree(letta_dir, ignore_errors=True)
        shutil.rmtree(pgdata, ignore_errors=True)

    if CHAT_CALLS["count"]:
        raise RuntimeError(f"chat endpoint was called {CHAT_CALLS['count']} times")

    rows = []
    ingest_s = 0.0
    total_turns = 0
    for conv in convs:
        part = checkpoint[str(conv["sample_id"])]
        rows.extend([tuple(r) for r in part["rows"]])
        ingest_s += part["ingest_s"]
        total_turns += part["turns"]
    from importlib.metadata import version as pkg_version

    results = {
        "benchmark": "LoCoMo retrieval (locomo10), categories 1-4, gold evidence turns",
        "created_by": "Umesh Tharuka Malaviarachchi at Xylos Labs",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "conversations": len(convs),
        "turns_ingested": total_turns,
        "questions": len(rows),
        "system": "letta-archival-memory",
        "config": {
            "letta_version": pkg_version("letta"),
            "storage": "embedded PostgreSQL 16 + pgvector (pgserver), one agent per conversation",
            "embedder": (
                "fastembed BAAI/bge-small-en-v1.5 served by a local "
                "OpenAI-compatible endpoint, presented to Letta as an "
                "Ollama provider (no API key)"
            ),
            "ingest": "one archival passage per turn, text [session date] Speaker: turn",
            "search": "archival-memory search endpoint, semantic search, top_k 10",
            "llm": "dummy chat model listed for agent creation, never called",
        },
        "ingest_seconds_total": round(ingest_s, 2),
        "store_bytes_total_all_conversations": store_bytes,
        "store_bytes_per_turn": round(store_bytes / max(turns_this_run, 1), 1),
        "store_bytes_note": (
            "store measured on the database built in the final process; "
            "if the run resumed from checkpoint, per-turn divides by the "
            "turns ingested in that process"
        ),
        "metrics": metrics(rows),
    }
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
