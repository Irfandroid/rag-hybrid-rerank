import bench from '../data/rag-benchmark.json' with { type: 'json' };

const fmt = (x, d = 0) =>
  x.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });

const BYTE = { fp32: 4, fp16: 2, int8: 1 };

const pct = (x) => fmt(x * 100, 1) + '%';
const signedPts = (x) => (x >= 0 ? '+' : '') + fmt(x * 100, 1) + ' poin';

const byName = (name) => bench.systems.find((s) => s.name === name);
const bm25 = byName('BM25');
const hybrid = byName('Hybrid RRF (k=60)');
const rerank = byName('Hybrid + Rerank (top-50)');

export default {
  id: 'rag-scale',
  n: 1,
  category: 'Retrieval',
  title: 'RAG: hybrid search, rerank, dan skala 10 juta dokumen',
  sourceClaim: 'RAG at 10M documents: Hybrid search + reranking (NDCG 48.4 -> 60.1)',
  question: 'Apakah hybrid + rerank benar-benar menaikkan NDCG, dan berapa memori vektor di 10 juta dokumen?',
  formula: 'NDCG@10 terukur di BEIR SciFact (300 query uji, 5.183 dokumen) + memori = dokumen x dimensi x byte per nilai',
  inputs: [
    { key: 'docs_m', label: 'Dokumen', unit: 'juta', min: 1, max: 100, step: 1, value: 10 },
    {
      key: 'dim',
      label: 'Dimensi vektor',
      type: 'select',
      value: '768',
      options: [
        { value: '384', label: '384' },
        { value: '768', label: '768' },
        { value: '1024', label: '1024' },
        { value: '1536', label: '1536' }
      ]
    },
    {
      key: 'precision',
      label: 'Presisi',
      type: 'select',
      value: 'fp32',
      options: [
        { value: 'fp32', label: 'FP32 (4 byte)' },
        { value: 'fp16', label: 'FP16 (2 byte)' },
        { value: 'int8', label: 'INT8 (1 byte)' }
      ]
    },
    {
      key: 'rerank_k',
      label: 'Kandidat di-rerank',
      type: 'select',
      value: '50',
      options: [
        { value: '10', label: '10' },
        { value: '50', label: '50' },
        { value: '100', label: '100' }
      ]
    }
  ],
  compute(v) {
    const docsM = Number(v.docs_m);
    const dim = Number(v.dim);
    const bytes = BYTE[v.precision] ?? 4;
    const rerankK = Number(v.rerank_k);
    const memGB = (docsM * 1e6 * dim * bytes) / 1e9;
    const gain = rerank.ndcg10 - bm25.ndcg10;

    return {
      primary: { label: 'NDCG@10 Hybrid + Rerank', display: pct(rerank.ndcg10) },
      metrics: [
        { label: 'BM25 NDCG@10', display: pct(bm25.ndcg10) },
        { label: 'Hybrid RRF NDCG@10', display: pct(hybrid.ndcg10) },
        { label: 'Gain BM25 ke Hybrid + Rerank', display: signedPts(gain) },
        {
          label: 'Memori vektor',
          display: fmt(memGB, 2) + ' GB',
          note: `dokumen x ${dim} dimensi x ${bytes} byte`
        },
        { label: 'Pasangan rerank / 1.000 query', display: fmt(1000 * rerankK) },
        {
          label: 'Latensi rerank di CPU ini',
          display: fmt(rerank.ms_per_query / 1000, 1) + ' s/query',
          note: 'terukur di mesin 4 vCPU; bukan GPU'
        }
      ],
      bars: bench.systems.map((s) => ({ label: s.name, value: s.ndcg10, display: pct(s.ndcg10) })),
      verdict:
        `Di SciFact, NDCG@10 terukur ${pct(bm25.ndcg10)} untuk BM25, ${pct(hybrid.ndcg10)} untuk hybrid RRF, ` +
        `dan ${pct(rerank.ndcg10)} setelah rerank top-50 (${signedPts(gain)} dari BM25). ` +
        'Klaim post 48,4 -> 60,1 tidak bisa diverifikasi karena setup-nya tidak dicantumkan; ini angka pengukuran sendiri di SciFact terbuka.',
      caveats: [
        'SciFact hanya sekitar 5,2 ribu dokumen, bukan 10 juta dokumen; NDCG di korpus besar bisa berbeda.',
        'Hanya satu model embedding (all-MiniLM-L6-v2) dan satu reranker (ms-marco-MiniLM-L-6-v2).',
        'Memori vektor hanya vektor mentah; belum termasuk indeks HNSW, metadata, dan overhead runtime.',
        'GB dihitung desimal (1 GB = 1e9 byte), bukan GiB.',
        'Modul mengimpor JSON lewat ES module import, jadi butuh http(s) (file:// tidak jalan di sebagian browser; GitHub Pages ok).'
      ]
    };
  }
};
