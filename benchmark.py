#!/usr/bin/env python3
"""LoCoMo retrieval benchmark for agent-memory-mini. Created by Umesh Tharuka Malaviarachchi at Xylos Labs.

Retrieval only, no LLM and no API key: ingest every dialogue turn of a
conversation as one memory, then ask whether the gold evidence turns appear
in the top-k retrieved memories for each question. Category 5 (adversarial,
correct behaviour is refusal) is excluded, as in most retrieval evaluations.
"""
import argparse, hashlib, json, math, os, re, statistics, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path

from agent_memory import Memory

STOP = set("the a an and or of to in is was were did do does when what who where why how which whom whose at on for with by from as it its he she they them his her their".split())
TOK = re.compile(r"[a-z0-9]+")


def tokens(text):
    return [t for t in TOK.findall(text.lower()) if t not in STOP and len(t) > 1]


def load(path):
    data = json.loads(Path(path).read_text())
    convs = []
    for item in data:
        conv = item["conversation"]
        turns = []
        for key in sorted(conv, key=lambda k: int(k.split("_")[1]) if k.startswith("session_") and k.split("_")[1].isdigit() else 999):
            if key.startswith("session_") and not key.endswith("date_time") and isinstance(conv[key], list):
                date = conv.get(key + "_date_time", "")
                for turn in conv[key]:
                    text = f"{turn['speaker']}: {turn['text']}"
                    if turn.get("blip_caption"):
                        text += f" [image: {turn['blip_caption']}]"
                    turns.append({"dia_id": turn["dia_id"], "session": key, "date": date, "text": text})
        questions = [q for q in item["qa"] if q["category"] != 5 and q.get("evidence")]
        convs.append({"sample_id": item.get("sample_id"), "turns": turns, "questions": questions})
    return convs


class KeywordBaseline:
    """Plain token-overlap ranking, no IDF, no length normalisation."""
    name = "baseline-keyword-overlap"
    def __init__(self, turns):
        self.turns = turns
        self.sets = [set(tokens(t["text"])) for t in turns]
    def search(self, query, k=10):
        q = set(tokens(query))
        scored = [(len(q & s), i) for i, s in enumerate(self.sets)]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.turns[i]["dia_id"] for _, i in scored[:k]]


class TfidfBaseline:
    """Standalone TF-IDF cosine ranking over the same turns."""
    name = "baseline-tfidf-cosine"
    def __init__(self, turns):
        self.turns = turns
        docs = [Counter(tokens(t["text"])) for t in turns]
        df = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vecs = []
        for d in docs:
            v = {t: (1 + math.log(c)) * self.idf[t] for t, c in d.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vecs.append({t: x / norm for t, x in v.items()})
    def search(self, query, k=10):
        q = Counter(tokens(query))
        qv = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in q.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        qv = {t: x / norm for t, x in qv.items()}
        scored = []
        for i, v in enumerate(self.vecs):
            s = sum(qv[t] * v.get(t, 0.0) for t in qv)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.turns[i]["dia_id"] for _, i in scored[:k]]


def metrics(rows):
    """rows: list of (evidence list, retrieved dia_id list, latency s, category)"""
    out = {"questions": len(rows)}
    for k in (1, 5, 10):
        out[f"hit@{k}"] = round(sum(1 for ev, ret, _, _ in rows if set(ev) & set(ret[:k])) / len(rows), 4)
        out[f"evidence_recall@{k}"] = round(
            sum(len(set(ev) & set(ret[:k])) / len(set(ev)) for ev, ret, _, _ in rows) / len(rows), 4)
    rr = []
    for ev, ret, _, _ in rows:
        rank = next((i + 1 for i, d in enumerate(ret) if d in set(ev)), None)
        rr.append(1 / rank if rank else 0.0)
    out["mrr@10"] = round(sum(rr) / len(rr), 4)
    lat = sorted(r[2] * 1000 for r in rows)
    out["latency_ms_mean"] = round(statistics.mean(lat), 2)
    out["latency_ms_p50"] = round(lat[len(lat) // 2], 2)
    out["latency_ms_p95"] = round(lat[int(len(lat) * 0.95)], 2)
    by_cat = {}
    for cat in sorted({r[3] for r in rows}):
        sub = [r for r in rows if r[3] == cat]
        by_cat[str(cat)] = {
            "questions": len(sub),
            "hit@5": round(sum(1 for ev, ret, _, _ in sub if set(ev) & set(ret[:5])) / len(sub), 4),
            "hit@10": round(sum(1 for ev, ret, _, _ in sub if set(ev) & set(ret[:10])) / len(sub), 4),
        }
    out["by_category"] = by_cat
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    raw = Path(args.data).read_bytes()
    convs = load(args.data)
    modes = ["agent-memory-mini-bm25", "agent-memory-mini-semantic", "agent-memory-mini-graph",
             KeywordBaseline.name, TfidfBaseline.name]
    rows = {m: [] for m in modes}
    ingest_s = 0.0
    store_bytes = 0
    total_turns = 0

    for conv in convs:
        total_turns += len(conv["turns"])
        with tempfile.TemporaryDirectory() as td:
            store = os.path.join(td, "memory.jsonl")
            mem = Memory(store)
            id_to_dia = {}
            prev_in_session = {}
            t0 = time.perf_counter()
            for turn in conv["turns"]:
                links = []
                if turn["session"] in prev_in_session:
                    links = [prev_in_session[turn["session"]]]
                note = mem.remember(f"[{turn['date']}] {turn['text']}",
                                    tags=[turn["session"].replace("_", "-")], links=links or None)
                id_to_dia[note["id"]] = turn["dia_id"]
                prev_in_session[turn["session"]] = note["id"]
            ingest_s += time.perf_counter() - t0
            store_bytes += os.path.getsize(store)

            baselines = [KeywordBaseline(conv["turns"]), TfidfBaseline(conv["turns"])]
            for q in conv["questions"]:
                for mode, kwargs in [("agent-memory-mini-bm25", {}),
                                     ("agent-memory-mini-semantic", {"semantic": True}),
                                     ("agent-memory-mini-graph", {"graph": True})]:
                    t0 = time.perf_counter()
                    hits = mem.recall(q["question"], limit=10, **kwargs)
                    rows[mode].append((q["evidence"], [id_to_dia[h["id"]] for h in hits if h["id"] in id_to_dia],
                                       time.perf_counter() - t0, q["category"]))
                for base in baselines:
                    t0 = time.perf_counter()
                    ret = base.search(q["question"], k=10)
                    rows[base.name].append((q["evidence"], ret, time.perf_counter() - t0, q["category"]))
        print(f"done {conv['sample_id']}: {len(conv['turns'])} turns, {len(conv['questions'])} questions", flush=True)

    results = {
        "benchmark": "LoCoMo retrieval (locomo10), categories 1-4, gold evidence turns",
        "created_by": "Umesh Tharuka Malaviarachchi at Xylos Labs",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "conversations": len(convs),
        "turns_ingested": total_turns,
        "questions": len(rows[modes[0]]),
        "ingest_seconds_total": round(ingest_s, 2),
        "store_bytes_total_all_conversations": store_bytes,
        "store_bytes_per_turn": round(store_bytes / total_turns, 1),
        "systems": {m: metrics(rows[m]) for m in modes},
    }
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
