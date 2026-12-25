import mod from './lab/rag-scale.js';

const root = document.getElementById('instrument-root');

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function inputDisplay(input, value) {
  if (input.type === 'select') {
    const opt = input.options.find((o) => String(o.value) === String(value));
    return opt ? opt.label : String(value);
  }
  const decimals = (String(input.step).split('.')[1] || '').length;
  const text = Number(value).toLocaleString('id-ID', {
    maximumFractionDigits: decimals,
    minimumFractionDigits: 0
  });
  return input.unit ? `${text} ${input.unit}` : text;
}

function buildInstrument(module) {
  const inst = el('div', 'instrument');
  const rlabel = el('div', 'readout-label');
  const rvalue = el('div', 'readout-value');
  rvalue.setAttribute('aria-live', 'polite');
  const verdict = el('p', 'verdict');
  const metrics = el('div', 'metrics');
  const bars = el('div', 'bars');
  const controls = el('div', 'controls');
  const caveats = el('details', 'caveats');
  caveats.append(el('summary', '', 'Asumsi dan batas'));
  const caveatList = el('ul');
  caveats.append(caveatList);
  const formula = el('p', 'formula', module.formula);
  inst.append(rlabel, rvalue, verdict, metrics, bars, controls, caveats, formula);

  const state = Object.fromEntries(module.inputs.map((i) => [i.key, i.value]));

  function render() {
    let out;
    try {
      out = module.compute({ ...state });
    } catch (err) {
      rlabel.textContent = 'Galat';
      rvalue.textContent = '—';
      verdict.textContent = `Modul gagal menghitung: ${err.message}`;
      return;
    }

    rlabel.textContent = out.primary.label;
    rvalue.textContent = out.primary.display;
    verdict.textContent = out.verdict;

    metrics.replaceChildren();
    for (const m of out.metrics || []) {
      const cell = el('div', 'metric');
      cell.append(el('div', 'metric-label', m.label), el('div', 'metric-value', m.display));
      if (m.note) cell.append(el('span', 'note', m.note));
      metrics.append(cell);
    }

    if (out.bars && out.bars.length) {
      bars.hidden = false;
      const max = Math.max(...out.bars.map((b) => Number(b.value) || 0), 0);
      bars.replaceChildren(
        ...out.bars.map((b) => {
          const row = el('div', 'bar-row');
          const track = el('div', 'bar-track');
          const fill = el('div', 'bar-fill');
          const value = Number(b.value) || 0;
          const pct = max > 0 ? Math.max((value / max) * 100, value > 0 ? 1.5 : 0) : 0;
          fill.style.width = `${pct.toFixed(2)}%`;
          track.append(fill);
          row.append(el('span', 'bar-label', b.label), track, el('span', 'bar-value', b.display));
          return row;
        })
      );
      bars.setAttribute('role', 'img');
      bars.setAttribute(
        'aria-label',
        `Grafik batang. ${out.bars.map((b) => `${b.label}: ${b.display}`).join('; ')}`
      );
    } else {
      bars.hidden = true;
      bars.replaceChildren();
      bars.removeAttribute('aria-label');
    }

    caveatList.replaceChildren(...(out.caveats || []).map((c) => el('li', '', c)));
  }

  for (const input of module.inputs) {
    const wrap = el('div', 'control');
    const top = el('div', 'control-top');
    const id = `in-${module.id}-${input.key}`;
    const label = el('label', '', input.label);
    label.htmlFor = id;
    top.append(label);

    if (input.type === 'select') {
      const select = el('select');
      select.id = id;
      for (const opt of input.options) {
        const option = el('option', '', opt.label);
        option.value = String(opt.value);
        select.append(option);
      }
      select.value = String(state[input.key]);
      select.addEventListener('change', () => {
        const picked = input.options.find((o) => String(o.value) === select.value);
        state[input.key] = picked ? picked.value : select.value;
        render();
      });
      wrap.append(top, select);
    } else {
      const output = el('output');
      output.htmlFor = id;
      top.append(output);
      const range = el('input');
      range.type = 'range';
      range.id = id;
      range.min = input.min;
      range.max = input.max;
      range.step = input.step;
      range.value = state[input.key];
      const syncFill = () => {
        const pct = ((Number(range.value) - input.min) / (input.max - input.min)) * 100;
        range.style.setProperty('--fill', `${pct.toFixed(2)}%`);
      };
      range.addEventListener('input', () => {
        state[input.key] = Number(range.value);
        output.textContent = inputDisplay(input, state[input.key]);
        syncFill();
        render();
      });
      output.textContent = inputDisplay(input, state[input.key]);
      syncFill();
      wrap.append(top, range);
    }

    controls.append(wrap);
  }

  render();
  return inst;
}

if (root) {
  root.append(buildInstrument(mod));
  document.documentElement.dataset.labReady = 'true';
}
