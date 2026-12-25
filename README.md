# RAG: hybrid search, rerank, dan skala 10 juta dokumen

Apakah hybrid + rerank benar-benar menaikkan NDCG, dan berapa memori vektor di 10 juta dokumen?

**Live:** <https://irfandroid.github.io/rag-hybrid-rerank/>

Bagian 1 dari 10 seri **AI System Design Lab**. Tiap desain dari post [@bhavs.ai](https://www.instagram.com/p/DhHaLqfExGo/) (18 Des 2026) berdiri sebagai repo sendiri: kalkulator statis dengan rumus terbuka, test, dan batas yang ditulis eksplisit.

> RAG at 10M documents: Hybrid search + reranking (NDCG 48.4 -> 60.1)

## Yang dihitung

```text
NDCG@10 terukur di BEIR SciFact (300 query uji, 5.183 dokumen) + memori = dokumen x dimensi x byte per nilai
```

Output default (semua input bisa digeser di halaman live):

| Besaran | Nilai default |
|---|---|
| **NDCG@10 Hybrid + Rerank** | **68,6%** |
| BM25 NDCG@10 | 65,2% |
| Hybrid RRF NDCG@10 | 67,9% |
| Gain BM25 ke Hybrid + Rerank | +3,3 poin |
| Memori vektor | 30,72 GB (dokumen x 768 dimensi x 4 byte) |
| Pasangan rerank / 1.000 query | 50.000 |
| Latensi rerank di CPU ini | 13,8 s/query (terukur di mesin 4 vCPU; bukan GPU) |

Verdict default: Di SciFact, NDCG@10 terukur 65,2% untuk BM25, 67,9% untuk hybrid RRF, dan 68,6% setelah rerank top-50 (+3,3 poin dari BM25). Klaim post 48,4 -> 60,1 tidak bisa diverifikasi karena setup-nya tidak dicantumkan; ini angka pengukuran sendiri di SciFact terbuka.

## Asumsi dan batas

- SciFact hanya sekitar 5,2 ribu dokumen, bukan 10 juta dokumen; NDCG di korpus besar bisa berbeda.
- Hanya satu model embedding (all-MiniLM-L6-v2) dan satu reranker (ms-marco-MiniLM-L-6-v2).
- Memori vektor hanya vektor mentah; belum termasuk indeks HNSW, metadata, dan overhead runtime.
- GB dihitung desimal (1 GB = 1e9 byte), bukan GiB.
- Modul mengimpor JSON lewat ES module import, jadi butuh http(s) (file:// tidak jalan di sebagian browser; GitHub Pages ok).

## Jalan lokal

```bash
npm test          # node --test (Node 24 atau lebih baru)
npm run serve     # http://127.0.0.1:8787/ (PORT=xxxx untuk ganti)
```

Tanpa dependensi runtime dan tanpa build step. Halaman statis di `docs/`; GitHub Pages menyajikan `main` / `docs`.

## Diukur di BEIR SciFact

Split test: 300 query, 5183 dokumen, 339 pasangan qrels (relevansi biner). Model: `sentence-transformers/all-MiniLM-L6-v2` (dense 384-d) dan `cross-encoder/ms-marco-MiniLM-L-6-v2` (cross-encoder, top-50). Metrik NDCG@10, Recall@10, MRR@10, rata-rata waktu fase query (ms, mesin ini, tidak sebanding antar mesin).

| Sistem | NDCG@10 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|
| BM25 | 65,2% | 77,6% | 0,618 | 30,9 |
| Dense (MiniLM-L6) | 64,5% | 78,3% | 0,605 | 25,1 |
| Hybrid RRF (k=60) | 67,9% | 80,6% | 0,644 | 73,6 |
| Hybrid + Rerank (top-50) | 68,6% | 81,6% | 0,652 | 13.821,8 |

Hasil mentah: [`docs/data/rag-benchmark.json`](docs/data/rag-benchmark.json). Laporan: [`research/REPORT.md`](research/REPORT.md). Ulang: `python -m pip install -r research/requirements.txt` lalu `python research/bench_rag.py` (mengunduh SciFact ke `research/data/` yang tidak di-commit).

Sumber dataset: [BEIR SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) (Thakur et al., NeurIPS 2021), lisensi SciFact CC BY 4.0, kode BEIR Apache-2.0.

## Struktur

```text
docs/index.html             halaman (statis, self-contained)
docs/styles.css             gaya, font lokal di docs/fonts/
docs/app.js                 render input + readout + grafik
docs/lab/rag-scale.js       modul: metadata, input, compute()
tests/lab/rag-scale.test.mjstest node:test
scripts/serve.mjs           server statis lokal
```

## Seri

01. **RAG: hybrid search, rerank, dan skala 10 juta dokumen** — repo ini
02. [KV cache: bottleneck yang tumbuh per token](https://irfandroid.github.io/kv-cache-budget/) ([repo](https://github.com/Irfandroid/kv-cache-budget))
03. [Agent: 10 langkah menelan 110K token](https://irfandroid.github.io/agent-context-growth/) ([repo](https://github.com/Irfandroid/agent-context-growth))
04. [Multi-agent: 90% mutu, 15x token?](https://irfandroid.github.io/multi-agent-cost/) ([repo](https://github.com/Irfandroid/multi-agent-cost))
05. [LLM gateway: 70% rute, hemat 63%](https://irfandroid.github.io/llm-gateway-routing/) ([repo](https://github.com/Irfandroid/llm-gateway-routing))
06. [Vector search 1B: 3,1 TB ke 64 GB](https://irfandroid.github.io/vector-memory-scale/) ([repo](https://github.com/Irfandroid/vector-memory-scale))
07. [Recsys: 10 juta item ke 20 rekomendasi <200 ms](https://irfandroid.github.io/recsys-latency-budget/) ([repo](https://github.com/Irfandroid/recsys-latency-budget))
08. [Fraud detection: matematika base-rate](https://irfandroid.github.io/fraud-baserate/) ([repo](https://github.com/Irfandroid/fraud-baserate))
09. [Prompt, RAG, fine-tune: urutan dan titik impasnya](https://irfandroid.github.io/finetune-breakeven/) ([repo](https://github.com/Irfandroid/finetune-breakeven))
10. [Eval 200 kasus bisa melewatkan drop 2 poin](https://irfandroid.github.io/eval-sample-size/) ([repo](https://github.com/Irfandroid/eval-sample-size))

## Sumber dan lisensi

- Klaim: post [@bhavs.ai](https://www.instagram.com/p/DhHaLqfExGo/), 18 Des 2026.
- Kode: MIT ([LICENSE](LICENSE)).
- Font: Space Grotesk dan IBM Plex Mono, SIL Open Font License 1.1 (file lokal di `docs/fonts/`, tanpa CDN).
