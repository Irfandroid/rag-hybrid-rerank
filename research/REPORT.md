# Benchmark Retrieval: BEIR SciFact

Dijalankan 2026-12-25 di repo `10-ai-system-design-lab`. Semua angka di bawah hasil pengukuran nyata oleh `research/bench_rag.py` pada dataset terbuka BEIR SciFact, bukan angka dari post sumber.

## Hasil

| Sistem | NDCG@10 | Recall@10 | MRR@10 | ms/query |
|---|---:|---:|---:|---:|
| BM25 | 0,6523 | 0,7757 | 0,6184 | 30,92 |
| Dense (MiniLM-L6) | 0,6451 | 0,7833 | 0,6047 | 25,12 |
| Hybrid RRF (k=60) | 0,6792 | 0,8059 | 0,6436 | 73,55 |
| Hybrid + Rerank (top-50) | 0,6856 | 0,8156 | 0,6519 | 13.821,79 |

- Gain BM25 -> Hybrid + Rerank: +3,3 poin NDCG@10 (0,6523 -> 0,6856).
- Rerank di atas hybrid RRF hanya menambah +0,64 poin NDCG@10 (0,6792 -> 0,6856) dengan biaya latensi sangat besar di CPU.
- Klaim post "NDCG 48.4 -> 60.1" tidak bisa diverifikasi: setup (dataset, jumlah dokumen, model, kedalaman rerank) tidak dicantumkan. Di SciFact milik kami, angkanya 65,2 -> 68,6.

## Metode

- Dataset: BEIR SciFact (`scifact.zip`), 5.183 dokumen korpus (teks = `title + " " + text`), 300 query uji, 339 pasangan qrels positif (`qrels/test.tsv`, relevansi biner `score > 0`). Jumlah sesuai file yang diunduh.
- Metrik @10: NDCG@10 (DCG = `sum rel_i / log2(i+1)`, IDCG ideal biner), Recall@10 (rata-rata makro `|rel di top10| / |rel|`), MRR@10 (kebalikan rank relevan pertama, 0 kalau tidak ada).
- Sistem:
  1. `BM25`: `rank_bm25.BM25Okapi`, token lowercase `[a-z0-9]+` atas title + text.
  2. `Dense (MiniLM-L6)`: `SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')`, embedding dinormalisasi, skor dot produk kosinus.
  3. `Hybrid RRF (k=60)`: Reciprocal Rank Fusion top-100 BM25 + top-100 Dense, ambil top-10.
  4. `Hybrid + Rerank (top-50)`: ranking hybrid penuh (gabungan top-100 BM25 dan Dense, skor RRF), ambil 50 kandidat, rerank dengan `CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')`, ambil top-10.
- `ms_per_query` = rata-rata wall-clock fase query atas 300 query: tokenisasi/encode query, retrieval, fusi RRF, rerank cross-encoder. Di luar waktu encoding korpus sekali jalan, loading model, dan satu warmup per sistem.

## Perintah

```powershell
python -m pip install -r research/requirements.txt
python research/bench_rag.py
```

Output: `docs/data/rag-benchmark.json`. Data mentah, cache embedding korpus (`scifact_minilm_l6_5183.npy`), dan cache hasil rerank (`rerank_cache_scifact.json`) ada di `research/data/` (gitignored). Hapus cache itu untuk mengukur ulang penuh dari nol.

## Catatan mesin dan timing

- Mesin CPU-only 4 vCPU, RAM 8 GB, Windows, Python 3.12, `sentence-transformers` 3.4.1. Mesin dipakai bersama proses lain saat pengukuran (load latar tinggi), jadi latensi absolut tidak mewakili server produksi.
- Encoding korpus 5.183 dokumen memakan ~400 detik di CPU ini dan tidak dihitung dalam `ms_per_query`.
- Tahap rerank memakai `max_length=256`, pasangan diurutkan berdasarkan panjang, batch 12, dijalankan di 4 proses worker single-thread; `ms_per_query` rerank adalah `waktu hybrid terukur + waktu rerank per query`, bukan throughput teragregasi. Angka ~13,8 detik/query adalah latensi CPU single-thread di mesin ini, bukan angka GPU.
- Dense dan BM25 diukur di proses utama dengan thread default torch.

## Keterbatasan

- Korpus kecil (5.183 dokumen), bukan 10 juta dokumen seperti klaim post; perilaku retrieval dan rerank di skala 10 juta bisa berbeda.
- Hanya satu model embedding dan satu reranker; model lain bisa memberi selisih berbeda.
- Relevansi biner dari qrels; tidak ada uji signifikansi statistik antar sistem.
- Timing tidak diulang dan tidak dikontrol terhadap noise mesin; selisih milidetik kecil pada BM25/Dense/Hybrid tidak bisa dianggap signifikan.
- Rerank dipotong ke 256 token per pasangan query-dokumen (default model 512).
