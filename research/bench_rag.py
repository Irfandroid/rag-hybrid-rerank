"""BEIR SciFact retrieval benchmark: BM25, Dense, Hybrid RRF, Hybrid + Rerank.

Run from repo root: python research/bench_rag.py
Writes docs/data/rag-benchmark.json.
"""

import gc
import json
import math
import os
import re
import sys
import time
import urllib.request
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

torch.set_num_threads(max(1, os.cpu_count() or 1))

DATASET_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 10
RRF_K = 60
CANDIDATE_DEPTH = 100
RERANK_POOL = 50
RERANK_BATCH = 12
RERANK_MAXLEN = 256
RERANK_WORKERS = 4
CHUNK = 15

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = SCRIPT_DIR / "data"
ZIP_PATH = DATA_DIR / "scifact.zip"
DATASET_DIR = DATA_DIR / "scifact"
OUT_PATH = REPO_ROOT / "docs" / "data" / "rag-benchmark.json"

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def ensure_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not (DATASET_DIR / "corpus.jsonl").is_file():
        if not ZIP_PATH.is_file():
            print(f"Downloading {DATASET_URL} -> {ZIP_PATH}", flush=True)
            urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print(f"Extracting {ZIP_PATH}", flush=True)
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(DATA_DIR)
        if not (DATASET_DIR / "corpus.jsonl").is_file() and (DATA_DIR / "corpus.jsonl").is_file():
            (DATA_DIR / "corpus.jsonl").rename(DATASET_DIR / "corpus.jsonl")
            for name in ("queries.jsonl",):
                src = DATA_DIR / name
                if src.is_file():
                    src.rename(DATASET_DIR / name)
            if (DATA_DIR / "qrels").is_dir() and not (DATASET_DIR / "qrels").exists():
                (DATA_DIR / "qrels").rename(DATASET_DIR / "qrels")
    for rel in ("corpus.jsonl", "queries.jsonl", os.path.join("qrels", "test.tsv")):
        if not (DATASET_DIR / rel).is_file():
            raise FileNotFoundError(f"Missing dataset file: {DATASET_DIR / rel}")
    return DATASET_DIR


def load_data(ds_dir):
    corpus = []
    with open(ds_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            corpus.append((row["_id"], ((row.get("title") or "") + " " + (row.get("text") or "")).strip()))

    queries = {}
    with open(ds_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            queries[row["_id"]] = row["text"]

    qrels = {}
    qrel_rows = 0
    positive_rows = 0
    with open(ds_dir / "qrels" / "test.tsv", encoding="utf-8") as f:
        header = f.readline()
        if not header.lower().startswith("query-id"):
            f.seek(0)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], int(float(parts[2]))
            qrel_rows += 1
            if score > 0:
                positive_rows += 1
                qrels.setdefault(qid, set()).add(did)

    return corpus, queries, qrels, qrel_rows, positive_rows


def topk_from_scores(scores, k):
    idx = np.argsort(-scores, kind="stable")[:k]
    return idx.tolist()


def rrf_fuse(bm25_idx, dense_idx, k=RRF_K):
    scores = {}
    for rank, idx in enumerate(bm25_idx, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    for rank, idx in enumerate(dense_idx, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def dcg_at_k(rels, k):
    return sum((1.0 / math.log2(i + 2)) for i, r in enumerate(rels[:k]) if r)


def score_ranked(ranked_doc_ids, relevant, k=TOP_K):
    rel_flags = [1 if d in relevant else 0 for d in ranked_doc_ids[:k]]
    dcg = dcg_at_k(rel_flags, k)
    ideal = [1] * min(len(relevant), k)
    idcg = dcg_at_k(ideal, k)
    ndcg = dcg / idcg if idcg > 0 else 0.0
    recall = sum(rel_flags) / len(relevant) if relevant else 0.0
    mrr = 0.0
    for i, flag in enumerate(rel_flags, start=1):
        if flag:
            mrr = 1.0 / i
            break
    return ndcg, recall, mrr


def summarize(name, ndcgs, recalls, mrrs, times_ms):
    result = {
        "name": name,
        "ndcg10": round(float(np.mean(ndcgs)), 4),
        "recall10": round(float(np.mean(recalls)), 4),
        "mrr10": round(float(np.mean(mrrs)), 4),
        "ms_per_query": round(float(np.mean(times_ms)), 2),
    }
    print(
        f"{name}: ndcg10={result['ndcg10']:.4f} recall10={result['recall10']:.4f} "
        f"mrr10={result['mrr10']:.4f} ms/q={result['ms_per_query']:.2f}",
        flush=True,
    )
    return result


def evaluate_system(name, query_ids, qtexts, run_query, relevant_by_qid, doc_ids):
    ndcgs, recalls, mrrs, times = [], [], [], []
    for qid in query_ids:
        t0 = time.perf_counter()
        ranked_idx = run_query(qtexts[qid])
        elapsed = (time.perf_counter() - t0) * 1000.0
        ranked_ids = [doc_ids[i] for i in ranked_idx[:TOP_K]]
        n, r, m = score_ranked(ranked_ids, relevant_by_qid[qid], TOP_K)
        ndcgs.append(n)
        recalls.append(r)
        mrrs.append(m)
        times.append(elapsed)
    return summarize(name, ndcgs, recalls, mrrs, times), times


_CE = None


def _get_cross_encoder():
    global _CE
    if _CE is None:
        torch.set_num_threads(1)
        _CE = CrossEncoder(RERANK_MODEL, device="cpu", max_length=RERANK_MAXLEN)
        _CE.predict([("warmup", "warmup")], batch_size=2, show_progress_bar=False)
    return _CE


def rerank_chunk(chunk):
    ce = _get_cross_encoder()
    out = []
    for qid, qtext, pool in chunk:
        t0 = time.perf_counter()
        # Sort by char length so batches pad less; scores are independent per pair.
        pairs = sorted(((qtext, text, idx) for idx, text in pool), key=lambda x: len(x[0]) + len(x[1]))
        scored = []
        for i in range(0, len(pairs), RERANK_BATCH):
            batch = pairs[i : i + RERANK_BATCH]
            scores = ce.predict([(a, b) for a, b, _ in batch], batch_size=RERANK_BATCH, show_progress_bar=False)
            for (_, _, idx), s in zip(batch, scores):
                scored.append((float(s), idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out.append((qid, [idx for _, idx in scored[:TOP_K]], elapsed_ms))
    return out


def main():
    ds_dir = ensure_dataset()
    corpus, queries, qrels, qrel_rows, positive_rows = load_data(ds_dir)
    doc_ids = [d for d, _ in corpus]
    doc_texts = [t for _, t in corpus]
    doc_id_set = set(doc_ids)

    query_ids = [qid for qid in qrels if qid in queries]
    relevant_by_qid = {qid: set(d for d in qrels[qid] if d in doc_id_set) for qid in query_ids}
    query_ids = [qid for qid in query_ids if relevant_by_qid[qid]]
    qtexts = {qid: queries[qid] for qid in query_ids}

    print(
        f"corpus={len(corpus)} queries_in_qrels={len(qrels)} evaluated={len(query_ids)} "
        f"qrel_rows={qrel_rows} positive_qrels={positive_rows}",
        flush=True,
    )

    # 1. BM25
    print("Tokenizing corpus for BM25...", flush=True)
    tokenized_corpus = [tokenize(t) for t in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    def bm25_idx(qtext, k):
        scores = np.asarray(bm25.get_scores(tokenize(qtext)), dtype=np.float64)
        return topk_from_scores(scores, k)

    bm25_idx("warmup", TOP_K)
    systems = []
    systems.append(
        evaluate_system("BM25", query_ids, qtexts, lambda q: bm25_idx(q, TOP_K), relevant_by_qid, doc_ids)[0]
    )

    # 2. Dense
    print(f"Loading {DENSE_MODEL}...", flush=True)
    dense_model = SentenceTransformer(DENSE_MODEL, device="cpu")
    emb_cache = DATA_DIR / f"scifact_minilm_l6_{len(corpus)}.npy"
    if emb_cache.is_file():
        corpus_emb = np.load(emb_cache).astype(np.float32)
        if corpus_emb.shape != (len(corpus), dense_model.get_sentence_embedding_dimension()):
            raise ValueError(f"Corpus embedding cache shape mismatch: {corpus_emb.shape}")
        print(f"Loaded cached corpus embeddings from {emb_cache}", flush=True)
    else:
        print(f"Encoding {len(corpus)} docs...", flush=True)
        t_enc = time.perf_counter()
        corpus_emb = dense_model.encode(
            doc_texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        print(f"Corpus encoded in {time.perf_counter() - t_enc:.1f}s", flush=True)
        np.save(emb_cache, corpus_emb)

    def dense_idx(qtext, k):
        q_emb = dense_model.encode(
            [qtext], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        ).astype(np.float32)[0]
        return topk_from_scores(corpus_emb @ q_emb, k)

    dense_idx("warmup", TOP_K)
    systems.append(
        evaluate_system("Dense (MiniLM-L6)", query_ids, qtexts, lambda q: dense_idx(q, TOP_K), relevant_by_qid, doc_ids)[0]
    )

    # 3. Hybrid RRF (top-100 each -> top-10)
    def hybrid_full(qtext):
        b = bm25_idx(qtext, CANDIDATE_DEPTH)
        d = dense_idx(qtext, CANDIDATE_DEPTH)
        return [idx for idx, _ in rrf_fuse(b, d, RRF_K)]

    hybrid_full("warmup")
    systems.append(
        evaluate_system(
            "Hybrid RRF (k=60)", query_ids, qtexts, lambda q: hybrid_full(q)[:TOP_K], relevant_by_qid, doc_ids
        )[0]
    )

    # Measure hybrid per-query time and build rerank pools (top-50 of full hybrid ranking).
    hybrid_ms = {}
    pools = {}
    for qid in query_ids:
        qtext = qtexts[qid]
        t0 = time.perf_counter()
        ranked = hybrid_full(qtext)
        hybrid_ms[qid] = (time.perf_counter() - t0) * 1000.0
        pools[qid] = [(idx, doc_texts[idx]) for idx in ranked[:RERANK_POOL]]
    print(f"Hybrid mean {np.mean(list(hybrid_ms.values())):.2f} ms/q; pools built", flush=True)

    # Free retrieval memory before spawning rerank workers (box has ~8 GB RAM).
    del dense_model, corpus_emb, bm25, tokenized_corpus, hybrid_full, dense_idx, bm25_idx
    gc.collect()

    # 4. Hybrid + Rerank (top-50 cross-encoder -> top-10), cached per query in research/data.
    cache_path = DATA_DIR / "rerank_cache_scifact.json"
    rerank_results = {}
    if cache_path.is_file():
        try:
            rerank_results = json.loads(cache_path.read_text(encoding="utf-8"))
            print(f"Loaded {len(rerank_results)} cached rerank results", flush=True)
        except Exception:
            rerank_results = {}
    missing = [qid for qid in query_ids if qid not in rerank_results or len(rerank_results[qid].get("top10", [])) != TOP_K]

    if missing:
        print(f"Reranking {len(missing)} queries with {RERANK_WORKERS} workers...", flush=True)
        tasks = [
            [(qid, qtexts[qid], pools[qid]) for qid in missing[i : i + CHUNK]]
            for i in range(0, len(missing), CHUNK)
        ]
        t_pool = time.perf_counter()
        done = 0
        with Pool(RERANK_WORKERS) as pool:
            for chunk_out in pool.imap_unordered(rerank_chunk, tasks):
                for qid, top10_idx, elapsed_ms in chunk_out:
                    rerank_results[qid] = {"top10": [doc_ids[i] for i in top10_idx], "ms": elapsed_ms}
                done += len(chunk_out)
                cache_path.write_text(json.dumps(rerank_results), encoding="utf-8")
                print(f"  reranked {done}/{len(missing)} ({time.perf_counter() - t_pool:.0f}s)", flush=True)

    ndcgs, recalls, mrrs, times = [], [], [], []
    for qid in query_ids:
        n, r, m = score_ranked(rerank_results[qid]["top10"], relevant_by_qid[qid], TOP_K)
        ndcgs.append(n)
        recalls.append(r)
        mrrs.append(m)
        times.append(hybrid_ms[qid] + float(rerank_results[qid]["ms"]))
    systems.append(summarize("Hybrid + Rerank (top-50)", ndcgs, recalls, mrrs, times))

    payload = {
        "dataset": {
            "name": "BEIR SciFact",
            "url": DATASET_URL,
            "license": "SciFact CC BY 4.0; BEIR code Apache-2.0",
            "corpus_docs": len(corpus),
            "test_queries": len(query_ids),
            "test_qrels": positive_rows,
            "accessed": "2026-12-25",
        },
        "models": {
            "dense": DENSE_MODEL,
            "reranker": RERANK_MODEL,
        },
        "metric": "NDCG@10 (binary relevance, score>0), averaged over test queries",
        "timing_note": (
            "ms_per_query = mean wall-clock query phase per query over 300 test queries. "
            "BM25/Dense/Hybrid timed in main process (torch default threads); "
            "Hybrid + Rerank = measured hybrid time + cross-encoder rerank time measured in 4 "
            "single-thread worker processes (pairs sorted by length, batch 12, max_length 256). "
            "Excludes one-time corpus embedding, model loading, and one untimed warmup call per system. "
            "CPU-only shared 4-vCPU machine; latency measured under background load, not throughput."
        ),
        "systems": systems,
        "command": "python research/bench_rag.py",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
