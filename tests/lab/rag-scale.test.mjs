import test from 'node:test';
import assert from 'node:assert/strict';
import mod from '../../docs/lab/rag-scale.js';
import bench from '../../docs/data/rag-benchmark.json' with { type: 'json' };

const defaults = () => Object.fromEntries(mod.inputs.map((i) => [i.key, i.value]));

const pctExpected = (x) =>
  (x * 100).toLocaleString('id-ID', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + '%';

const parseIdNumber = (display) =>
  Number(String(display).replace(/[^0-9,.-]/g, '').replace(/\./g, '').replace(',', '.'));

const metric = (out, needle) => out.metrics.find((m) => m.label.includes(needle));

const memGB = (out) => parseIdNumber(metric(out, 'Memori').display);

test('default: 4 batang sama persis dengan NDCG@10 di JSON benchmark', () => {
  const out = mod.compute(defaults());
  assert.equal(out.bars.length, 4);
  out.bars.forEach((bar, i) => {
    assert.equal(bar.label, bench.systems[i].name);
    assert.equal(bar.value, bench.systems[i].ndcg10);
    assert.equal(bar.display, pctExpected(bench.systems[i].ndcg10));
    assert.ok(bar.display.length > 0);
  });
  const rerank = bench.systems.find((s) => s.name === 'Hybrid + Rerank (top-50)');
  assert.equal(out.primary.display, pctExpected(rerank.ndcg10));
});

test('default: memori vektor 30,72 GB dan 50.000 pasangan rerank', () => {
  const out = mod.compute(defaults());
  const expected = (10e6 * 768 * 4) / 1e9;
  assert.equal(expected, 30.72);
  assert.match(metric(out, 'Memori').display, /30,72/);
  assert.equal(memGB(out), expected);
  assert.equal(metric(out, 'rerank').display, '50.000');
});

test('invarian: memori naik monoton terhadap dokumen, dimensi, dan presisi', () => {
  const base = defaults();
  let prev = -1;
  for (const docs_m of [1, 10, 50, 100]) {
    const v = memGB(mod.compute({ ...base, docs_m }));
    assert.ok(v > prev);
    prev = v;
  }
  prev = -1;
  for (const dim of ['384', '768', '1024', '1536']) {
    const v = memGB(mod.compute({ ...base, dim }));
    assert.ok(v > prev);
    prev = v;
  }
  const int8 = memGB(mod.compute({ ...base, precision: 'int8' }));
  const fp16 = memGB(mod.compute({ ...base, precision: 'fp16' }));
  const fp32 = memGB(mod.compute({ ...base, precision: 'fp32' }));
  assert.ok(int8 < fp16 && fp16 < fp32);
  assert.equal(fp32 / int8, 4);
});

test('batas: semua kombinasi ekstrem finite dan display tidak kosong', () => {
  const options = Object.fromEntries(
    mod.inputs.filter((i) => i.type === 'select').map((i) => [i.key, i.options.map((o) => o.value)])
  );
  const docsRange = mod.inputs.find((i) => i.key === 'docs_m');
  assert.deepEqual([docsRange.min, docsRange.max, docsRange.step, docsRange.value], [1, 100, 1, 10]);
  const combos = [];
  for (const docs_m of [docsRange.min, docsRange.max]) {
    for (const dim of options.dim) {
      for (const precision of options.precision) {
        for (const rerank_k of options.rerank_k) {
          combos.push({ docs_m, dim, precision, rerank_k });
        }
      }
    }
  }
  assert.equal(combos.length, 72);
  for (const v of combos) {
    const out = mod.compute(v);
    assert.ok(out.primary.display.length > 0);
    assert.ok(out.verdict.length > 0);
    assert.ok(out.caveats.length >= 1);
    assert.equal(out.bars.length, 4);
    for (const bar of out.bars) {
      assert.ok(Number.isFinite(bar.value) && bar.value >= 0);
      assert.ok(bar.display.length > 0);
    }
    for (const m of out.metrics) {
      assert.ok(m.display.length > 0);
      assert.ok(Number.isFinite(parseIdNumber(m.display)), `${m.label}: ${m.display}`);
    }
    assert.ok(Number.isFinite(memGB(out)));
    assert.ok(!/NaN|undefined|Infinity/.test(JSON.stringify(out)));
  }
});
