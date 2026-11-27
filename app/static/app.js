/* ==========================================================================
   SIH26172 / G7 — Minimal Audio Representations
   Dark Acoustic-Lab Studio Frontend
   ========================================================================== */

'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const nf = new Intl.NumberFormat('en-US');
const int = (n) => nf.format(Math.round(n));
const fixed = (n, d = 2) => (n === null || n === undefined || Number.isNaN(n) ? '—' : Number(n).toFixed(d));
const pct = (n, d = 1) => (n === null || n === undefined || Number.isNaN(n) ? '—' : `${(Number(n) * 100).toFixed(d)}%`);

function fmtBytes(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  if (n < 1024) return `${int(n)} B`;
  const kb = n / 1024;
  return `${nf.format(kb >= 100 ? Math.round(kb) : Math.round(kb * 100) / 100)} KB`;
}

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') {
      for (const [sk, sv] of Object.entries(v)) {
        if (sk.startsWith('--')) el.style.setProperty(sk, sv);
        else el.style[sk] = sv;
      }
    } else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

async function getJSON(path) {
  const res = await fetch(path, { headers: { Accept: 'application/json' } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j);
    } catch (_) { /* keep statusText */ }
    throw new Error(`${path}: ${detail}`);
  }
  return res.json();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const COLORS = {
  A: '#14B8A6', B: '#3B82F6', C: '#A855F7', D: '#F59E0B', E: '#F43F5E',
  text: '#F8FAFC', text2: '#CBD5E1', text3: '#94A3B8',
  grid: '#1E293B', line: '#334155',
  target: '#F97316', hardneg: '#3B82F6', noise: '#64748B', general: '#475569',
};

const FAMILIES = [
  { key: 'A', label: 'A · DSP Pruning', long: 'Family A (DSP Pruning)', color: COLORS.A },
  { key: 'B', label: 'B · PCA', long: 'Family B (PCA)', color: COLORS.B },
  { key: 'C', label: 'C · Conv-AE', long: 'Family C (Conv-AE)', color: COLORS.C },
  { key: 'D', label: 'D · Random Proj.', long: 'Family D (Random Projection)', color: COLORS.D },
  { key: 'E', label: 'E · UMAP', long: 'Family E (UMAP)', color: COLORS.E },
];

const DATA = {}; // filled at boot

/* -------------------------------------------------------------------------
   2. Plotly helpers (Dark Acoustic-Lab Studio Theme)
   ------------------------------------------------------------------------- */

const PLOT_CFG = { displayModeBar: false, responsive: true, scrollZoom: false, doubleClick: 'reset' };

const INFERNO_COLORSCALE = [
  [0.0, '#000004'],
  [0.1, '#1b0c41'],
  [0.2, '#4a0c6b'],
  [0.3, '#781c6d'],
  [0.4, '#a52c60'],
  [0.5, '#cf4446'],
  [0.6, '#ed6925'],
  [0.7, '#fb9b06'],
  [0.8, '#f7d13d'],
  [1.0, '#fcffa4']
];

function isPlain(o) { return o && typeof o === 'object' && !Array.isArray(o); }
function merge(base, extra) {
  const out = { ...base };
  for (const [k, v] of Object.entries(extra || {})) {
    out[k] = isPlain(v) && isPlain(base[k]) ? merge(base[k], v) : v;
  }
  return out;
}

function baseLayout(extra = {}) {
  return merge({
    font: { family: 'Inter, system-ui, sans-serif', size: 12.5, color: '#CBD5E1' },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#0D1321',
    margin: { l: 56, r: 24, t: 24, b: 48 },
    xaxis: {
      gridcolor: '#1E293B',
      linecolor: '#334155',
      tickcolor: '#334155',
      tickfont: { color: '#94A3B8' },
      title: { font: { color: '#CBD5E1' } },
      zerolinecolor: '#1E293B'
    },
    yaxis: {
      gridcolor: '#1E293B',
      linecolor: '#334155',
      tickcolor: '#334155',
      tickfont: { color: '#94A3B8' },
      title: { font: { color: '#CBD5E1' } },
      zerolinecolor: '#1E293B'
    },
    legend: {
      font: { color: '#CBD5E1' }
    }
  }, extra);
}

function plot(id, traces, layout) {
  const el = typeof id === 'string' ? $(`#${id}`) : id;
  if (!el || !window.Plotly) return Promise.resolve(null);
  return window.Plotly.react(el, traces, layout, PLOT_CFG);
}

function resizeCharts(root) {
  if (!window.Plotly) return;
  $$('.js-plotly-plot', root).forEach((el) => { try { window.Plotly.Plots.resize(el); } catch (_) { /* detached */ } });
}

const rowsOf = () => DATA.results;
const rowByConfig = (cfg) => DATA.results.find((r) => r.config === cfg);
const tickLabelD = (d) => `${nf.format(d)}<br><span style="font-size:10px;color:#94A3B8">${nf.format(d)} B</span>`;

/* -------------------------------------------------------------------------
   3. Tab controller
   ------------------------------------------------------------------------- */

const TAB_ORDER = ['structure', 'manifold', 'tester', 'audit'];
const initializers = {};
const initialised = new Set();
let activeTab = null;

function activateTab(name, { updateHash = true, focus = false } = {}) {
  if (!TAB_ORDER.includes(name)) name = 'structure';
  if (activeTab === 'tester' && name !== 'tester') Tester.onHide();

  $$('.tab').forEach((btn) => {
    const on = btn.dataset.tab === name;
    btn.setAttribute('aria-selected', String(on));
    btn.tabIndex = on ? 0 : -1;
    if (on && focus) btn.focus();
  });
  $$('.panel').forEach((p) => {
    const on = p.dataset.panel === name;
    p.hidden = !on;
    p.classList.toggle('active', on);
  });
  activeTab = name;
  if (updateHash && location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);

  if (!initialised.has(name)) {
    initialised.add(name);
    Promise.resolve(initializers[name]()).catch((err) => showPanelError(name, err));
  } else {
    requestAnimationFrame(() => resizeCharts($(`#panel-${name}`)));
  }
  window.scrollTo({ top: 0 });
}

function showPanelError(name, err) {
  console.error(err);
  $(`#panel-${name}`).prepend(h('div', { class: 'banner error', role: 'alert' }, `Could not render this section: ${err.message || err}`));
}

function setupTabs() {
  const tabs = $$('.tab');
  tabs.forEach((btn) => btn.addEventListener('click', () => activateTab(btn.dataset.tab)));
  $('.tabs').addEventListener('keydown', (e) => {
    const i = TAB_ORDER.indexOf(activeTab);
    if (e.key === 'ArrowRight') { e.preventDefault(); activateTab(TAB_ORDER[(i + 1) % TAB_ORDER.length], { focus: true }); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); activateTab(TAB_ORDER[(i + TAB_ORDER.length - 1) % TAB_ORDER.length], { focus: true }); }
  });
  window.addEventListener('hashchange', () => {
    const name = location.hash.slice(1);
    if (TAB_ORDER.includes(name) && name !== activeTab) activateTab(name, { updateHash: false });
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) Tester.onHide(); });
}

/* -------------------------------------------------------------------------
   4. TAB 1 — Structure vs. Size
   ------------------------------------------------------------------------- */

const METRICS = [
  { key: 'test_pr_auc', label: 'Test PR-AUC', tick: '.2f' },
  { key: 'val_calib_tpr_1pct_far', label: 'Val-Calib TPR @ 1% FAR', tick: '.0%' },
  { key: 'variance_explained_r2', label: 'Out-of-Sample Variance Explained (R²)', tick: '.2f' },
  { key: 'trustworthiness_k15', label: 'Trustworthiness (k=15)', tick: '.2f' },
  { key: 'continuity_k15', label: 'Continuity (k=15)', tick: '.2f' },
  { key: 'knn15_overlap', label: 'k=15 Neighbourhood Overlap', tick: '.2f' },
  { key: 'hard_neg_fpr_1pct', label: 'Hard-Negative FPR', tick: '.1%', lowerBetter: true },
];

const Structure = {
  metric: METRICS[0],
  visible: new Set(['A', 'B', 'C', 'D', 'E']),
  snrMetric: 'val_calib_tpr_1pct_far',

  init() {
    this.renderKPIs();
    this.buildControls();
    this.drawMain();
    this.drawDivergence();
    this.buildSnrControls();
    this.drawSnr();
  },

  renderKPIs() {
    const k = DATA.summary.kpis;
    const cards = [
      { label: 'Full MFCC Baseline', value: `${int(k.baseline.dim_d)} dims`, sub: `${fixed(k.baseline.kb_fp32, 2)} KB FP32` },
      { label: 'Participation Ratio (PR)', value: fixed(k.participation_ratio, 2), sub: 'Intrinsic linear dimension' },
      { label: 'Optimal Edge Elbow', value: `${k.elbow.C} × ${k.elbow.T}`, sub: `${int(k.elbow.bytes_int8)} B INT8 · ${fixed(k.elbow.vs_pcm, 2)}× vs. PCM`, accent: true },
      { label: 'Optimal Test PR-AUC', value: fixed(k.pr_auc.elbow, 4), sub: `+${fixed(k.pr_auc.delta_points, 1)} pts over baseline` },
    ];
    $('#kpi-strip').replaceChildren(...cards.map((c) => h('div', { class: `kpi${c.accent ? ' accent' : ''}` },
      h('span', { class: 'label' }, c.label),
      h('span', { class: 'value' }, c.value),
      h('span', { class: 'sub' }, c.sub))));
  },

  buildControls() {
    const sel = $('#metric-select');
    sel.replaceChildren(...METRICS.map((m) => h('option', { value: m.key }, m.label)));
    sel.addEventListener('change', () => {
      this.metric = METRICS.find((m) => m.key === sel.value);
      this.drawMain();
    });

    const pills = $('#family-pills');
    pills.replaceChildren(...FAMILIES.map((f) => h('button', {
      type: 'button', class: 'pill', 'aria-pressed': 'true', style: { '--c': f.color }, 'data-family': f.key,
      onclick: (e) => {
        const btn = e.currentTarget;
        if (this.visible.has(f.key)) { if (this.visible.size === 1) return; this.visible.delete(f.key); } else this.visible.add(f.key);
        btn.setAttribute('aria-pressed', String(this.visible.has(f.key)));
        this.drawMain();
      },
    }, h('span', { class: 'dot' }), f.label)));
  },

  drawMain() {
    const m = this.metric;
    const traces = [];
    for (const f of FAMILIES) {
      if (!this.visible.has(f.key)) continue;
      const rows = rowsOf().filter((r) => r.family_key === f.key && r[m.key] !== null).sort((a, b) => a.dim_d - b.dim_d);
      const isA = f.key === 'A';
      traces.push({
        type: 'scatter', mode: 'lines+markers', name: f.long, showlegend: false,
        x: rows.map((r) => r.dim_d), y: rows.map((r) => r[m.key]),
        customdata: rows.map((r) => [r.config, r.bytes_int8]),
        line: { color: f.color, width: isA ? 3.2 : 2, shape: 'linear' },
        marker: { color: f.color, size: isA ? 9 : 7, line: { color: '#FFFFFF', width: 1.2 } },
        opacity: isA ? 1 : 0.9,
        hovertemplate: `<b>%{customdata[0]}</b><br>d = %{x:,} · %{customdata[1]:,} B INT8<br>${m.label}: <b>%{y:.4f}</b><extra>${f.long}</extra>`,
      });
    }

    const c = DATA.summary.constants;
    const ref = (x, color) => ({
      type: 'scatter', mode: 'lines', x: [x, x], y: [0, 1], yaxis: 'y2', showlegend: false, hoverinfo: 'skip',
      line: { color, width: 1.4, dash: 'dash' },
    });
    traces.push({
      type: 'scatter', mode: 'lines', x: [1.6, c.collapse_cliff_d, c.collapse_cliff_d, 1.6], y: [0, 0, 1, 1], yaxis: 'y2',
      fill: 'toself', fillcolor: 'rgba(100,116,139,0.12)', line: { width: 0 }, showlegend: false, hoverinfo: 'skip',
    });
    traces.push(ref(c.collapse_cliff_d, COLORS.text3), ref(c.elbow_d, COLORS.A), ref(c.participation_ratio, COLORS.text));
    const tag = (x, text, color, xanchor, xshift) => ({
      x: Math.log10(x), y: 1, yref: 'paper', text, showarrow: false, xanchor, yanchor: 'bottom', xshift, yshift: 4,
      font: { size: 11.5, color, family: 'JetBrains Mono, monospace' },
    });

    const ticks = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4040];
    plot('chart-main', traces, baseLayout({
      margin: { l: 70, r: 28, t: 44, b: 84 },
      annotations: [
        tag(c.collapse_cliff_d, `Collapse cliff d < ${c.collapse_cliff_d}`, COLORS.text3, 'right', -6),
        tag(c.elbow_d, `Elbow d = ${c.elbow_d} (8×26)`, COLORS.A, 'right', -3),
        tag(c.participation_ratio, `PR = ${fixed(c.participation_ratio, 2)}`, COLORS.text, 'left', 3),
      ],
      xaxis: {
        type: 'log', range: [Math.log10(1.6), Math.log10(5600)], tickvals: ticks, ticktext: ticks.map(tickLabelD),
        title: { text: 'Representation dimension d  ·  INT8 bytes per 1.0 s window (log scale)', font: { color: '#CBD5E1' } },
      },
      yaxis: { title: { text: m.label + (m.lowerBetter ? '  (lower is better)' : ''), font: { color: '#CBD5E1' } }, tickformat: m.tick, rangemode: 'tozero' },
      yaxis2: { overlaying: 'y', range: [0, 1], visible: false, fixedrange: true },
    }));
  },

  drawDivergence() {
    const traces = FAMILIES.map((f) => {
      const rows = rowsOf().filter((r) => r.family_key === f.key);
      return {
        type: 'scatter', mode: 'markers', name: f.label,
        x: rows.map((r) => r.variance_explained_r2), y: rows.map((r) => r.test_pr_auc),
        customdata: rows.map((r) => [r.config, r.dim_d]),
        marker: { color: f.color, size: f.key === 'A' ? 10 : 8, opacity: f.key === 'A' ? 0.95 : 0.8, line: { color: '#111827', width: 1 } },
        hovertemplate: '<b>%{customdata[0]}</b> (d=%{customdata[1]:,})<br>R²: <b>%{x:.3f}</b><br>PR-AUC: <b>%{y:.3f}</b><extra></extra>',
      };
    });
    const e = rowByConfig('pruned_8x26'); const b = rowByConfig('pruned_40x101'); const p = rowByConfig('pca_d512');
    const note = (r, text, ax, ay, color) => ({
      x: r.variance_explained_r2, y: r.test_pr_auc, text, showarrow: true, arrowhead: 0, arrowwidth: 1, arrowcolor: color,
      ax, ay, font: { size: 11, color: '#F8FAFC' }, bgcolor: '#111827', bordercolor: '#334155', borderpad: 5, align: 'left',
    });
    plot('chart-diverge', traces, baseLayout({
      margin: { l: 64, r: 24, t: 50, b: 60 },
      legend: { font: { size: 11.5, color: '#CBD5E1' }, entrywidth: 0, tracegroupgap: 4 },
      xaxis: { title: { text: 'Out-of-sample variance explained (R²)', font: { color: '#CBD5E1' } }, range: [-0.03, 1.08], tickformat: '.1f' },
      yaxis: { title: { text: 'Wake-word test PR-AUC', font: { color: '#CBD5E1' } }, range: [-0.02, 1.14], tickformat: '.1f' },
      annotations: [
        note(e, `<b>Pruned 8×26</b><br>R² ${fixed(e.variance_explained_r2, 2)} → PR-AUC ${fixed(e.test_pr_auc, 2)}`, 64, -24, COLORS.A),
        note(b, `<b>Full MFCC</b><br>R² ≈ ${fixed(b.variance_explained_r2, 2)} → ${fixed(b.test_pr_auc, 2)}`, -64, 54, COLORS.A),
        note(p, `<b>PCA d=512</b><br>R² ${fixed(p.variance_explained_r2, 2)} → ${fixed(p.test_pr_auc, 2)}`, -30, 64, COLORS.B),
      ],
    }));
  },

  buildSnrControls() {
    $$('#snr-metric-seg button').forEach((btn) => btn.addEventListener('click', () => {
      this.snrMetric = btn.dataset.metric;
      $$('#snr-metric-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      this.drawSnr();
    }));
  },

  drawSnr() {
    const order = ['Clean', '15 dB', '5 dB', '0 dB'];
    const series = [
      { key: 'pruned_40x101', name: 'Full (40×101)', color: '#64748B', dash: 'solid', width: 2.2 },
      { key: 'pruned_10x51', name: 'Mid (10×51)', color: '#2BA79B', dash: 'dot', width: 2.4 },
      { key: 'pruned_8x26', name: 'Elbow (8×26) · Winner', color: COLORS.A, dash: 'solid', width: 3.6 },
      { key: 'pruned_4x7', name: 'Near-Collapse (4×7)', color: '#EF4444', dash: 'dash', width: 2.2 },
    ];
    const metric = this.snrMetric;
    const label = metric === 'test_pr_auc' ? 'Test PR-AUC' : 'TPR @ 1% FAR';
    const traces = series.map((s) => {
      const y = order.map((cond) => {
        const row = DATA.snr.find((r) => r.cfg_key === s.key && r.snr_condition === cond);
        return row ? row[metric] : null;
      });
      return {
        type: 'scatter', mode: 'lines+markers', name: s.name, x: order, y,
        line: { color: s.color, width: s.width, dash: s.dash },
        marker: { color: s.color, size: s.key === 'pruned_8x26' ? 10 : 8, line: { color: '#111827', width: 1.2 } },
        hovertemplate: metric === 'test_pr_auc' ? '%{y:.3f}' : '%{y:.1%}',
      };
    });
    plot('chart-snr', traces, baseLayout({
      margin: { l: 64, r: 24, t: 56, b: 60 },
      hovermode: 'x unified',
      xaxis: { title: { text: 'Additive White Gaussian Noise SNR', font: { color: '#CBD5E1' } }, type: 'category', categoryarray: order, fixedrange: true },
      yaxis: { title: { text: label, font: { color: '#CBD5E1' } }, range: [0, 1.05], tickformat: metric === 'test_pr_auc' ? '.1f' : '.0%', fixedrange: true },
    }));
  },
};
initializers.structure = () => Structure.init();

/* -------------------------------------------------------------------------
   5. TAB 2 — Manifold Geometry (2D WebGL | 3D Cloud Toggle)
   ------------------------------------------------------------------------- */

const CLUSTER_PALETTE = ['#38BDF8', '#FB923C', '#4ADE80', '#C084FC', '#2DD4BF', '#FACC15', '#A78BFA', '#94A3B8', '#F87171', '#818CF8'];
const K2_PALETTE = ['#64748B', '#14B8A6'];

const GROUND = [
  { key: 'general_speech', name: 'general speech', color: COLORS.general, size: 4, opacity: 0.35 },
  { key: 'noise_silence', name: 'noise / silence', color: COLORS.noise, size: 5, opacity: 0.70 },
  { key: 'hard_negative', name: 'hard negative', color: COLORS.hardneg, size: 5, opacity: 0.70 },
  { key: 'target', name: 'marvin (target)', color: COLORS.target, size: 7, opacity: 0.95 },
];

const Manifold = {
  family: 'A',
  idx: 1,
  proj: 'umap',
  dim: '2d',
  color: 'ground',
  cache: new Map(),
  token: 0,

  reps(family) {
    return DATA.catalog.filter((c) => c.family_key === family).sort((a, b) => b.dim_d - a.dim_d);
  },
  current() { return this.reps(this.family)[this.idx]; },

  async init() {
    $$('#m-dim-seg button').forEach((btn) => btn.addEventListener('click', () => {
      this.dim = btn.dataset.dim;
      $$('#m-dim-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      this.update();
    }));

    $$('#m-family button').forEach((btn) => btn.addEventListener('click', () => {
      this.family = btn.dataset.family;
      const list = this.reps(this.family);
      this.idx = Math.min(1, list.length - 1);
      this.syncFamilyButtons();
      this.buildScrubber();
      this.update();
    }));

    $$('#m-proj button').forEach((btn) => btn.addEventListener('click', () => {
      this.proj = btn.dataset.proj;
      $$('#m-proj button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      this.update();
    }));

    $$('#m-color button').forEach((btn) => btn.addEventListener('click', () => {
      this.color = btn.dataset.color;
      $$('#m-color button').forEach((b) => b.setAttribute('aria-checked', String(b === btn)));
      this.update();
    }));

    $('#m-range').addEventListener('input', (e) => {
      this.idx = Number(e.target.value);
      this.update();
    });

    this.syncFamilyButtons();
    this.buildScrubber();
    this.update();
  },

  syncFamilyButtons() {
    $$('#m-family button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.family === this.family)));
  },

  buildScrubber() {
    const list = this.reps(this.family);
    const range = $('#m-range');
    range.max = String(list.length - 1);
    range.value = String(this.idx);
    $('#m-scrub-label').textContent = this.family === 'A' ? 'Front-end size (C × T)' : 'PCA latent dimension';
    $('#m-ticks').replaceChildren(...list.map((c, i) => h('button', {
      type: 'button', 'aria-label': `${c.shape_label}, ${c.int8_bytes} bytes`,
      onclick: () => { this.idx = i; range.value = String(i); this.update(); },
    }, this.family === 'A' ? c.shape_label : String(c.dim_d))));
  },

  async load(rep) {
    if (!this.cache.has(rep)) {
      const p = getJSON(`/api/embeddings?representation=${encodeURIComponent(rep)}`).then((d) => this.prepare(d));
      p.catch(() => this.cache.delete(rep));
      this.cache.set(rep, p);
    }
    return this.cache.get(rep);
  },

  prepare(d) {
    const groups = {};
    d.sub_group.forEach((g, i) => { (groups[g] ||= []).push(i); });
    const byK = (key, n) => {
      const out = Array.from({ length: n }, () => []);
      d[key].forEach((c, i) => { if (out[c]) out[c].push(i); });
      return out;
    };
    d._groups = groups;
    d._k2 = byK('cluster_k2', 2);
    d._k10 = byK('cluster_k10', 10);
    d._custom = d.word.map((w, i) => [w, d.sub_group[i], d.speaker_id[i], d.cluster_k10[i]]);
    return d;
  },

  async update() {
    const c = this.current();
    if (!c) return;
    const ticks = $$('#m-ticks button');
    ticks.forEach((b, i) => b.setAttribute('aria-current', String(i === this.idx)));

    $('#m-big').textContent = this.family === 'A' ? c.shape_label.replace('×', ' × ') : `d = ${c.dim_d}`;
    $('#m-small').textContent = `d = ${int(c.dim_d)} · ${fmtBytes(c.int8_bytes)} INT8`;
    this.renderGeometry(c);

    const mine = ++this.token;
    let d;
    try { d = await this.load(c.representation); } catch (err) {
      $('#chart-manifold').replaceChildren(h('div', { class: 'banner error' }, `Could not load embeddings: ${err.message}`));
      return;
    }
    if (mine !== this.token) return;
    this.draw(c, d);
  },

  renderGeometry(c) {
    const g = c.geometry; const k10 = c.clustering && c.clustering.k10;
    const mini = (k, v, s, na) => h('div', { class: 'mini' }, h('span', { class: 'k' }, k), h('span', { class: `v${na ? ' na' : ''}` }, v), h('span', { class: 's' }, s));
    $('#m-geo').replaceChildren(
      g ? mini('Continuity (k=15)', fixed(g.continuity_k15, 3), 'higher = neighbours kept') : mini('Continuity (k=15)', 'n/a', '', true),
      g ? mini('Wake Silhouette', fixed(g.silhouette_wake, 3), 'wake vs. rest separation') : mini('Wake Silhouette', 'n/a', '', true),
      k10 ? mini('K=10 Wake Purity', pct(k10.top_cluster_wake_purity, 1), `vs. ${pct(c.wake_prevalence, 2)} random`) : mini('K=10 Wake Purity', 'n/a', 'not in clustering sweep', true),
      k10 ? mini('Multiclass Word NMI', fixed(k10.nmi_multiclass_word, 3), 'K-Means, K=10') : mini('Multiclass Word NMI', 'n/a', 'not in clustering sweep', true),
    );
  },

  draw(c, d) {
    const is3D = this.dim === '3d';
    const xs = this.proj === 'umap' ? d.umap_x : d.pca_x;
    const ys = this.proj === 'umap' ? d.umap_y : d.pca_y;
    const zs = this.proj === 'umap' ? (d.umap_z || d.umap_x) : (d.pca_z || d.pca_x);
    const hover = '<b>%{customdata[0]}</b><br>sub-group: %{customdata[1]}<br>speaker: %{customdata[2]}<extra></extra>';

    const pick = (idxs) => {
      const obj = {
        x: idxs.map((i) => xs[i]),
        y: idxs.map((i) => ys[i]),
        customdata: idxs.map((i) => d._custom[i]),
      };
      if (is3D) obj.z = idxs.map((i) => zs[i]);
      return obj;
    };

    const traces = [];
    const traceType = is3D ? 'scatter3d' : 'scattergl';

    if (this.color === 'ground') {
      GROUND.forEach((g, rank) => {
        const idxs = d._groups[g.key] || [];
        traces.push({
          type: traceType, mode: 'markers', name: g.name, legendrank: 4 - rank, ...pick(idxs),
          marker: { color: g.color, size: is3D ? Math.max(3, g.size - 1.5) : g.size, opacity: is3D ? 0.75 : g.opacity },
          hovertemplate: hover,
        });
      });
    } else {
      const sets = this.color === 'k10' ? d._k10 : d._k2;
      const palette = this.color === 'k10' ? CLUSTER_PALETTE : K2_PALETTE;
      sets.forEach((idxs, k) => {
        traces.push({
          type: traceType, mode: 'markers', name: `cluster ${k}`, ...pick(idxs),
          marker: { color: palette[k], size: is3D ? 3.5 : 5, opacity: is3D ? 0.72 : 0.72 }, hovertemplate: hover,
        });
      });
      traces.push({
        type: traceType, mode: 'markers', name: 'marvin (target)', ...pick(d._groups.target || []),
        marker: { symbol: is3D ? 'circle' : 'circle-open', color: COLORS.target, size: is3D ? 5 : 9, opacity: 1, line: { color: COLORS.target, width: 1.4 } },
        hovertemplate: hover,
      });
    }

    const label = this.proj === 'umap' ? 'UMAP' : 'PCA';
    let layout;

    if (is3D) {
      layout = baseLayout({
        margin: { l: 20, r: 20, t: 24, b: 24 },
        uirevision: `${c.representation}|${this.proj}|${this.dim}`,
        legend: { y: 0.98, font: { color: '#CBD5E1', size: 11 } },
        scene: {
          xaxis: { title: `${label}-1`, backgroundcolor: '#0D1321', gridcolor: '#1E293B', showbackground: true, zerolinecolor: '#334155', color: '#94A3B8' },
          yaxis: { title: `${label}-2`, backgroundcolor: '#0D1321', gridcolor: '#1E293B', showbackground: true, zerolinecolor: '#334155', color: '#94A3B8' },
          zaxis: { title: `${label}-3`, backgroundcolor: '#0D1321', gridcolor: '#1E293B', showbackground: true, zerolinecolor: '#334155', color: '#94A3B8' },
          camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } },
        },
      });
    } else {
      const axis = (t) => ({ title: { text: t, standoff: 8, font: { color: '#CBD5E1' } }, showticklabels: false, zeroline: false, gridcolor: '#1E293B', linecolor: '#334155', showline: true, mirror: false });
      layout = baseLayout({
        margin: { l: 38, r: 16, t: 44, b: 40 },
        dragmode: 'pan',
        uirevision: `${c.representation}|${this.proj}|${this.dim}`,
        xaxis: axis(`${label}-1`), yaxis: axis(`${label}-2`),
        legend: { y: 1.02, font: { color: '#CBD5E1' } },
      });
    }

    plot('chart-manifold', traces, layout).then(() => {
      const el = $('#chart-manifold');
      if (!is3D && el.layout && el.layout.dragmode !== 'pan') window.Plotly.relayout(el, { dragmode: 'pan' });
    });

    const how = this.color === 'ground' ? 'Colours are ground-truth sub-groups (never seen by the projection).' : `Colours are unsupervised K-Means clusters (${this.color === 'k10' ? 'K=10' : 'K=2'}); orange marks true "marvin" clips.`;
    $('#m-foot').textContent = `${c.representation} · ${int(d.n)} anchor clips · ${is3D ? '3D Cloud' : '2D WebGL'} · ${how}`;
  },
};
initializers.manifold = () => Manifold.init();

/* -------------------------------------------------------------------------
   6. TAB 3 — Live Audio Workbench (+ Always-On Listener)
   ------------------------------------------------------------------------- */

function encodeWav16(float32, sampleRate) {
  const n = float32.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, 'data'); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    v.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, Math.round(s * 32768))), true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}

function resampleSinc(x, srIn, srOut) {
  if (srIn === srOut) return Float32Array.from(x);
  const ratio = srIn / srOut;
  const outLen = Math.round(x.length / ratio);
  const out = new Float32Array(outLen);
  const fc = 0.5 * Math.min(1, 1 / ratio) * 0.94;
  const half = Math.ceil(8 * Math.max(1, ratio));
  for (let i = 0; i < outLen; i++) {
    const centre = i * ratio;
    const k0 = Math.floor(centre) - half + 1;
    let acc = 0; let wsum = 0;
    for (let k = k0; k <= k0 + 2 * half - 1; k++) {
      const t = k - centre;
      const a = 2 * Math.PI * fc * t;
      const sinc = t === 0 ? 1 : Math.sin(a) / a;
      const w = sinc * 2 * fc * (0.5 + 0.5 * Math.cos(Math.PI * t / half));
      wsum += w;
      if (k >= 0 && k < x.length) acc += w * x[k];
    }
    out[i] = acc / wsum;
  }
  return out;
}

const Mic = (() => {
  let ctx = null; let stream = null; let analyser = null; let node = null; let sink = null; let raf = 0;
  let collecting = false; let chunks = []; let collected = 0; let target = 0; let onDone = null;
  let recStart = 0; let recording = false; let frozen = null;
  let ring = null; let ringPtr = 0; let ringLen = 0;
  const buf = new Float32Array(2048);
  const canvas = () => $('#scope');

  function fitCanvas() {
    const c = canvas(); const dpr = window.devicePixelRatio || 1;
    const w = Math.max(10, Math.round(c.clientWidth * dpr)); const hh = Math.max(10, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== hh) { c.width = w; c.height = hh; }
  }

  function drawWave(samples, { gain = 1, color = COLORS.A } = {}) {
    fitCanvas();
    const c = canvas(); const g = c.getContext('2d'); const W = c.width; const H = c.height; const mid = H / 2;
    g.clearRect(0, 0, W, H);
    g.strokeStyle = '#1E293B'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, mid); g.lineTo(W, mid); g.stroke();
    if (!samples) return;
    g.strokeStyle = color; g.lineWidth = Math.max(1.5, (window.devicePixelRatio || 1) * 1.3); g.lineJoin = 'round'; g.beginPath();
    const step = samples.length / W;
    for (let x = 0; x < W; x++) {
      const a = Math.floor(x * step); const b = Math.min(samples.length, Math.max(a + 1, Math.floor((x + 1) * step)));
      let lo = 1; let hi = -1;
      for (let i = a; i < b; i++) { const s = samples[i]; if (s < lo) lo = s; if (s > hi) hi = s; }
      g.moveTo(x + 0.5, mid - Math.max(-1, Math.min(1, hi * gain)) * mid * 0.92);
      g.lineTo(x + 0.5, mid - Math.max(-1, Math.min(1, lo * gain)) * mid * 0.92);
    }
    g.stroke();
  }

  function drawEnvelope(env) {
    if (!env || !env.length) return;
    fitCanvas();
    const c = canvas(); const g = c.getContext('2d'); const W = c.width; const H = c.height; const mid = H / 2;
    g.clearRect(0, 0, W, H);
    g.strokeStyle = '#1E293B'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, mid); g.lineTo(W, mid); g.stroke();
    g.strokeStyle = '#14B8A6'; g.lineWidth = Math.max(1.5, (window.devicePixelRatio || 1) * 1.5);
    g.beginPath();
    const step = env.length / W;
    for (let x = 0; x < W; x++) {
      const idx = Math.min(env.length - 1, Math.floor(x * step));
      const val = Math.max(-1, Math.min(1, env[idx]));
      const y = mid - val * mid * 0.90;
      if (x === 0) g.moveTo(x + 0.5, y);
      else g.lineTo(x + 0.5, y);
    }
    g.stroke();
    frozen = env;
  }

  function loop() {
    if (!analyser) return;
    if (!frozen) {
      analyser.getFloatTimeDomainData(buf);
      drawWave(buf, { gain: 5, color: recording ? COLORS.target : COLORS.A });
    }
    if (recording) {
      const p = Math.min(1, (performance.now() - recStart) / 1000);
      $('#scope-progress').style.width = `${p * 100}%`;
    }
    raf = requestAnimationFrame(loop);
  }

  function onChunk(c) {
    if (ring) {
      for (let i = 0; i < c.length; i++) {
        ring[ringPtr] = c[i];
        ringPtr = (ringPtr + 1) % ring.length;
      }
      if (ringLen < ring.length) ringLen = Math.min(ring.length, ringLen + c.length);
    }
    if (!collecting) return;
    chunks.push(c); collected += c.length;
    if (collected >= target) { collecting = false; const done = onDone; onDone = null; if (done) done(); }
  }

  async function enable() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Microphone access is not supported or requires a secure context (http://localhost:8000 or HTTPS).');
    }
    const constraintsList = [
      { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } },
      { audio: { channelCount: 1 } },
      { audio: true },
    ];
    let lastErr = null;
    for (const c of constraintsList) {
      try {
        stream = await navigator.mediaDevices.getUserMedia(c);
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!stream) throw lastErr || new Error('Could not access microphone.');

    const AC = window.AudioContext || window.webkitAudioContext;
    ctx = new AC({ latencyHint: 'interactive' });
    if (ctx.state === 'suspended') await ctx.resume();

    ring = new Float32Array(Math.round(ctx.sampleRate * 1.0));
    ringPtr = 0; ringLen = 0;

    const src = ctx.createMediaStreamSource(stream);
    analyser = ctx.createAnalyser(); analyser.fftSize = 2048; src.connect(analyser);

    // Keep sink gain slightly above 0 to prevent Chromium from pausing or optimizing away the audio node
    sink = ctx.createGain(); sink.gain.value = 0.00001; sink.connect(ctx.destination);

    node = null;
    if (ctx.audioWorklet && window.AudioWorkletNode) {
      try {
        const code = "class Cap extends AudioWorkletProcessor{process(i,o){const c=i[0]&&i[0][0];if(c){this.port.postMessage(c.slice(0));if(o[0]&&o[0][0])o[0][0].set(c);}return true;}}registerProcessor('cap-proc',Cap);";
        const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
        await ctx.audioWorklet.addModule(url);
        URL.revokeObjectURL(url);
        node = new AudioWorkletNode(ctx, 'cap-proc', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
        node.port.onmessage = (e) => onChunk(e.data);
      } catch (e) {
        console.warn('AudioWorklet registration failed, falling back to ScriptProcessorNode:', e);
        node = null;
      }
    }
    if (!node) {
      node = ctx.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = (e) => onChunk(new Float32Array(e.inputBuffer.getChannelData(0)));
    }
    src.connect(node); node.connect(sink);
    frozen = null;
    cancelAnimationFrame(raf); loop();
  }

  async function capture(ui) {
    if (!ctx) throw new Error('Microphone is not enabled.');
    if (ctx.state === 'suspended') await ctx.resume();
    frozen = null;
    for (const n of [3, 2, 1]) { ui.count(n); await sleep(380); }
    ui.count(0);
    chunks = []; collected = 0; target = Math.round(ctx.sampleRate);
    await new Promise((resolve) => {
      onDone = resolve; collecting = true; recording = true; recStart = performance.now(); ui.start();
      setTimeout(() => {
        if (collecting) {
          collecting = false;
          const done = onDone; onDone = null;
          if (done) done();
        }
      }, 1250);
    });
    recording = false;
    const raw = new Float32Array(target);
    let o = 0;
    for (const c of chunks) { const take = Math.min(c.length, target - o); raw.set(c.subarray(0, take), o); o += take; if (o >= target) break; }
    const sr = ctx.sampleRate;
    const pcm16k = resampleSinc(raw, sr, 16000);
    const out = new Float32Array(16000); out.set(pcm16k.subarray(0, 16000));

    let peak = 0;
    for (let i = 0; i < out.length; i++) {
      const a = Math.abs(out[i]);
      if (a > peak) peak = a;
    }
    if (peak > 0.015 && peak < 0.6) {
      const boost = Math.min(8.0, 0.70 / peak);
      for (let i = 0; i < out.length; i++) {
        out[i] = Math.max(-1, Math.min(1, out[i] * boost));
      }
    }

    frozen = out; drawWave(out, { gain: 1, color: COLORS.A });
    return { samples: out, sourceRate: sr };
  }

  function getRolling1sClip() {
    if (!ctx || !ring || ringLen < Math.round(ctx.sampleRate * 0.5)) return null;
    const sr = ctx.sampleRate;
    const len = ring.length;
    const raw = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      raw[i] = ring[(ringPtr + i) % len];
    }
    const pcm16k = resampleSinc(raw, sr, 16000);
    const out = new Float32Array(16000);
    out.set(pcm16k.subarray(0, 16000));

    let peak = 0;
    for (let i = 0; i < out.length; i++) {
      const a = Math.abs(out[i]);
      if (a > peak) peak = a;
    }
    if (peak > 0.015 && peak < 0.6) {
      const boost = Math.min(8.0, 0.70 / peak);
      for (let i = 0; i < out.length; i++) {
        out[i] = Math.max(-1, Math.min(1, out[i] * boost));
      }
    }
    return { samples: out, sourceRate: sr, peak };
  }

  function disable() {
    cancelAnimationFrame(raf); raf = 0; recording = false; collecting = false; onDone = null;
    try { if (node) { node.disconnect(); if (node.port) node.port.onmessage = null; node.onaudioprocess = null; } } catch (_) { /* noop */ }
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (ctx && ctx.state !== 'closed') ctx.close().catch(() => {});
    ctx = stream = analyser = node = sink = null; frozen = null; ring = null; ringPtr = 0; ringLen = 0;
  }

  return {
    enable, capture, getRolling1sClip, disable, drawWave, drawEnvelope, fitCanvas,
    get active() { return !!ctx; },
    clearFrozen() { frozen = null; },
  };
})();

/* ---- 6c. Tester controller ---------------------------------------------- */

const Tester = {
  source: 'samples',
  sampleId: null,
  blob: null,
  blobLabel: '',
  snr: 'Clean',
  busy: false,
  result: null,
  playerObjectUrl: null,
  hmMode: '2d',
  lastFeatures: null,
  listenActive: false,
  listenTimer: null,
  listenInFlight: false,

  init() {
    this.renderSamples();
    this.bindSource();
    this.bindNoise();
    this.bindMic();
    this.bindUpload();
    this.bindHeatmapMode();
    $('#run-btn').addEventListener('click', () => this.run());
    this.renderVerdicts(DATA.thresholds.models, null);
    if (!DATA.thresholds.inference_ready) {
      $('#run-error').hidden = false;
      $('#run-error').textContent = `Live inference is unavailable: ${DATA.thresholds.inference_error || 'model assets not loaded'}.`;
      $('#run-btn').disabled = true;
    }
    const preferred = DATA.samples.samples.find((s) => s.sample_id === 2)
      || DATA.samples.samples.find((s) => s.sub_group === 'target')
      || DATA.samples.samples[0];
    if (preferred) this.selectSample(preferred.sample_id);
  },

  onHide() {
    if (this.listenActive) this.stopListen();
    if (Mic.active) { Mic.disable(); this.resetMicUi(); }
  },

  bindHeatmapMode() {
    $$('#hm-mode-seg button').forEach((btn) => btn.addEventListener('click', () => {
      this.hmMode = btn.dataset.mode;
      $$('#hm-mode-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      if (this.lastFeatures) this.drawHeatmaps(this.lastFeatures);
    }));
  },

  bindSource() {
    $$('#src-seg button').forEach((btn) => btn.addEventListener('click', () => this.setSource(btn.dataset.src)));
  },

  setSource(src) {
    if (this.source === 'mic' && src !== 'mic') {
      if (this.listenActive) this.stopListen();
      if (Mic.active) { Mic.disable(); this.resetMicUi(); }
    }
    this.source = src;
    $$('#src-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.src === src)));
    $('#src-samples').hidden = src !== 'samples';
    $('#src-mic').hidden = src !== 'mic';
    $('#src-upload').hidden = src !== 'upload';
    if (src === 'mic') requestAnimationFrame(() => { Mic.fitCanvas(); Mic.drawWave(null); });
    this.syncRunState();
    this.markStale();
    this.refreshPreview();
  },

  hasClip() {
    if (this.source === 'samples') return this.sampleId !== null;
    return !!this.blob && this.blobSource === this.source;
  },

  syncRunState() {
    $('#run-btn').disabled = this.busy || !this.hasClip() || !DATA.thresholds.inference_ready;
  },

  refreshPreview() {
    const player = $('#player'); const cap = $('#player-cap');
    this.revokePlayerUrl();
    if (this.source === 'samples' && this.sampleId !== null) {
      const s = DATA.samples.samples.find((x) => x.sample_id === this.sampleId);
      player.src = s.audio_url;
      cap.textContent = 'Source clip, before any noise. Run evaluation to hear the exact evaluated buffer.';
    } else if (this.hasClip()) {
      this.playerObjectUrl = URL.createObjectURL(this.blob);
      player.src = this.playerObjectUrl;
      cap.textContent = `${this.blobLabel} · preview before noise. Run evaluation to hear the exact buffer.`;
    } else {
      player.removeAttribute('src'); player.load();
      cap.textContent = this.source === 'mic' ? 'Enable microphone and record a clip.' : this.source === 'upload' ? 'Choose a .wav file to preview it.' : 'Select a clip to preview it.';
    }
  },

  revokePlayerUrl() { if (this.playerObjectUrl) { URL.revokeObjectURL(this.playerObjectUrl); this.playerObjectUrl = null; } },

  renderSamples() {
    const root = $('#src-samples');
    root.replaceChildren(...DATA.samples.groups.map((g) => h('div', { class: 'chip-group' },
      h('h4', {}, g.title),
      h('div', { class: 'chips' }, g.items.map((s) => h('button', {
        type: 'button', class: 'chip', 'aria-pressed': 'false', 'data-id': s.sample_id, title: s.description,
        onclick: () => this.selectSample(s.sample_id),
      }, s.word, h('small', {}, s.synthetic ? '' : s.speaker), s.synthetic ? h('span', { class: 'tag' }, 'synthetic') : null))))));
  },

  selectSample(id) {
    this.sampleId = id;
    $$('#src-samples .chip').forEach((c) => c.setAttribute('aria-pressed', String(Number(c.dataset.id) === id)));
    this.syncRunState(); this.markStale(); this.refreshPreview();
  },

  bindNoise() {
    $$('#noise-seg button').forEach((btn) => btn.addEventListener('click', () => {
      this.snr = btn.dataset.snr;
      $$('#noise-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      this.markStale();
    }));
  },

  bindMic() {
    const enableBtn = $('#mic-enable'); const recBtn = $('#mic-record'); const listenBtn = $('#mic-listen');
    enableBtn.addEventListener('click', async () => {
      if (Mic.active) {
        if (this.listenActive) this.stopListen();
        Mic.disable(); this.resetMicUi(); return;
      }
      enableBtn.disabled = true;
      try {
        await Mic.enable();
        enableBtn.textContent = 'Turn microphone off';
        recBtn.disabled = false;
        listenBtn.disabled = false;
        $('#scope-overlay').textContent = '';
        $('#mic-status').textContent = 'Listening! Say something to see the live wave, then record or listen.';
      } catch (err) {
        $('#mic-status').textContent = err.name === 'NotAllowedError' ? 'Microphone permission denied. Allow it in your browser address bar.' : err.message;
        Mic.disable();
      } finally { enableBtn.disabled = false; }
    });

    recBtn.addEventListener('click', async () => {
      if (this.listenActive) this.stopListen();
      const overlay = $('#scope-overlay'); const prog = $('#scope-progress');
      recBtn.disabled = true; enableBtn.disabled = true; listenBtn.disabled = true;
      prog.style.width = '0';
      try {
        const { samples, sourceRate } = await Mic.capture({
          count: (n) => { overlay.className = 'scope-overlay big'; overlay.textContent = n > 0 ? String(n) : ''; },
          start: () => { overlay.className = 'scope-overlay rec'; overlay.textContent = '● Say “marvin” now'; },
        });
        overlay.className = 'scope-overlay'; overlay.textContent = ''; prog.style.width = '0';
        this.blob = encodeWav16(samples, 16000); this.blobSource = 'mic';
        this.blobLabel = `Microphone · 1.0 s · ${(sourceRate / 1000).toFixed(sourceRate % 1000 ? 1 : 0)} kHz → 16 kHz mono`;
        $('#mic-status').textContent = '1.0 s clip captured! Click "Run 4-Model Edge Evaluation" below or record again.';
        this.syncRunState(); this.markStale(); this.refreshPreview();
      } catch (err) {
        overlay.className = 'scope-overlay'; overlay.textContent = '';
        $('#mic-status').textContent = `Recording failed: ${err.message}`;
      } finally {
        recBtn.disabled = !Mic.active; enableBtn.disabled = false; listenBtn.disabled = !Mic.active;
      }
    });

    listenBtn.addEventListener('click', () => this.toggleListen());
  },

  toggleListen() {
    if (this.listenActive) this.stopListen();
    else this.startListen();
  },

  async startListen() {
    const btn = $('#mic-listen');
    if (!Mic.active) {
      try {
        await Mic.enable();
        $('#mic-enable').textContent = 'Turn microphone off';
        $('#mic-record').disabled = false;
        $('#mic-listen').disabled = false;
        $('#scope-overlay').textContent = '';
      } catch (err) {
        this.showError(`Microphone error: ${err.message}`);
        return;
      }
    }
    this.listenActive = true;
    btn.textContent = 'Stop Always-On';
    btn.classList.add('pulse-active');
    btn.setAttribute('aria-pressed', 'true');
    const banner = $('#live-listener-banner');
    banner.hidden = false;
    banner.className = 'live-banner active';
    $('#live-banner-text').textContent = 'ALWAYS-ON LISTENER ACTIVE · LISTENING FOR "MARVIN"...';

    this.listenTimer = setInterval(async () => {
      if (this.listenInFlight || !this.listenActive) return;
      const clip = Mic.getRolling1sClip();
      if (!clip) return;
      this.listenInFlight = true;
      try {
        const blob = encodeWav16(clip.samples, 16000);
        const res = await fetch('/api/infer?snr=Clean', {
          method: 'POST',
          headers: { 'Content-Type': 'audio/wav' },
          body: blob
        });
        if (res.ok) {
          const r = await res.json();
          this.renderVerdicts(r.models, r);
          const elbowModel = r.models.find(m => m.key === 'pruned_8x26');
          if (elbowModel && elbowModel.wake_detected) {
            banner.className = 'live-banner wake';
            $('#live-banner-text').textContent = `● WAKE DETECTED! ("marvin" identified with ${(elbowModel.probability * 100).toFixed(1)}% confidence)`;
            setTimeout(() => {
              if (this.listenActive) {
                banner.className = 'live-banner active';
                $('#live-banner-text').textContent = 'ALWAYS-ON LISTENER ACTIVE · LISTENING FOR "MARVIN"...';
              }
            }, 1800);
          }
        }
      } catch (_) {
      } finally {
        this.listenInFlight = false;
      }
    }, 600);
  },

  stopListen() {
    this.listenActive = false;
    if (this.listenTimer) {
      clearInterval(this.listenTimer);
      this.listenTimer = null;
    }
    const btn = $('#mic-listen');
    if (btn) {
      btn.textContent = 'Always-On Listen (Live)';
      btn.classList.remove('pulse-active');
      btn.setAttribute('aria-pressed', 'false');
    }
    const banner = $('#live-listener-banner');
    if (banner) {
      banner.hidden = true;
      banner.className = 'live-banner';
    }
  },

  resetMicUi() {
    $('#mic-enable').textContent = 'Enable microphone';
    $('#mic-record').disabled = true;
    $('#mic-listen').disabled = true;
    if (this.listenActive) this.stopListen();
    const o = $('#scope-overlay'); o.className = 'scope-overlay'; o.textContent = 'Microphone is off';
    $('#scope-progress').style.width = '0';
    $('#mic-status').textContent = this.blob && this.blobSource === 'mic' ? 'Clip captured. Re-enable microphone to record again.' : 'Captures 1.0 s, resampled to 16 kHz mono in your browser.';
    Mic.drawWave(null);
  },

  bindUpload() {
    const drop = $('#drop'); const input = $('#file-input');
    const take = (file) => {
      if (!file) return;
      const ok = /\.wav$/i.test(file.name) || /wav/i.test(file.type);
      if (!ok) { this.showError('Please choose a .wav file.'); return; }
      if (file.size > 32 * 1024 * 1024) { this.showError('File exceeds 32 MB limit.'); return; }
      this.showError('');
      this.blob = file; this.blobSource = 'upload';
      this.blobLabel = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
      const fn = $('#file-name'); fn.hidden = false; fn.textContent = this.blobLabel;
      this.syncRunState(); this.markStale(); this.refreshPreview();
    };
    input.addEventListener('change', () => take(input.files[0]));
    ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
    drop.addEventListener('drop', (e) => take(e.dataTransfer.files[0]));
    drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  },

  showError(msg) {
    const box = $('#run-error');
    box.hidden = !msg; box.textContent = msg || '';
  },

  markStale() {
    if (!this.result) return;
    $('#verdicts').classList.add('stale');
    $('#run-btn').textContent = 'Re-run 4-Model Edge Evaluation';
  },

  async run() {
    if (this.busy || !this.hasClip()) return;
    this.busy = true; this.showError('');
    const btn = $('#run-btn');
    btn.disabled = true; btn.replaceChildren(h('span', { class: 'spinner' }), 'Evaluating on 4 models…');
    try {
      const q = new URLSearchParams({ snr: this.snr });
      let init = { method: 'POST' };
      if (this.source === 'samples') q.set('sample_id', String(this.sampleId));
      else init = { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: this.blob };
      const res = await fetch(`/api/infer?${q}`, init);
      if (!res.ok) {
        let detail = res.statusText;
        try { const j = await res.json(); detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch (_) { }
        throw new Error(detail);
      }
      this.result = await res.json();
      this.renderResult(this.result);
    } catch (err) {
      this.showError(`Evaluation failed: ${err.message}`);
    } finally {
      this.busy = false;
      btn.textContent = 'Run 4-Model Edge Evaluation';
      this.syncRunState();
    }
  },

  renderResult(r) {
    this.revokePlayerUrl();
    $('#player').src = `data:audio/wav;base64,${r.audio_wav_b64}`;
    const noisy = r.snr_db !== null && r.snr_db !== undefined;
    $('#player-cap').innerHTML = `Exact evaluated buffer · <span class="num mono">16 kHz mono · ${int(r.n_samples)} samples</span> · ${noisy ? `white noise at <span class="num mono">${fixed(r.noise.measured_snr_db, 2)} dB</span> SNR` : 'clean'}`;

    if (r.waveform_preview) {
      Mic.drawEnvelope(r.waveform_preview);
      this.drawWaveformPreview(r.waveform_preview);
    }

    this.drawHeatmaps(r.features);
    $('#verdicts').classList.remove('stale');
    this.renderVerdicts(r.models, r);

    const s = r.source || {};
    const bits = [];
    if (s.original_sample_rate) {
      const conv = [];
      if (s.resampled) conv.push(`${(s.original_sample_rate / 1000).toFixed(s.original_sample_rate % 1000 ? 1 : 0)} kHz → 16 kHz`);
      if (s.original_channels > 1) conv.push(`${s.original_channels} ch → mono`);
      if (s.length_action && s.length_action !== 'exact') conv.push(`${s.length_action} from ${fixed(s.original_duration_s, 2)} s`);
      if (s.peak_limited) conv.push('peak-limited');
      bits.push(['Input', conv.length ? conv.join(' · ') : 'already 16 kHz mono, 1.0 s']);
    }
    bits.push(['Level', `${fixed(r.input_stats.rms_dbfs, 1)} dBFS RMS · peak ${fixed(r.input_stats.peak, 3)}`]);
    bits.push(['MFCC front-end', `${fixed(r.mfcc_ms, 2)} ms`]);
    if (noisy && r.noise.silence_floor_used) bits.push(['Note', 'digital silence: noise referenced to −80 dBFS']);
    $('#result-meta').replaceChildren(...bits.map(([k, v]) => h('span', {}, `${k}: `, h('span', { class: 'num mono' }, v))), h('span', {}, 'Latency measured on server CPU.'));
  },

  drawWaveformPreview(pts) {
    const cvs = $('#eval-waveform');
    if (!cvs || !pts || !pts.length) return;
    const ctx = cvs.getContext('2d');
    const w = cvs.width;
    const h = cvs.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0D1321';
    ctx.fillRect(0, 0, w, h);

    // Center zero line
    ctx.strokeStyle = '#1E293B';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    // Waveform trace
    ctx.strokeStyle = '#14B8A6';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    const n = pts.length;
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * w;
      const y = ((1 - pts[i]) / 2) * (h - 6) + 3;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  },

  drawHeatmaps(features) {
    this.lastFeatures = features;
    const is3D = this.hmMode === '3d';
    const pctl = (flat, p) => { const a = Float32Array.from(flat).sort(); return a[Math.min(a.length - 1, Math.max(0, Math.round(p * (a.length - 1))))]; };
    for (const key of ['pruned_40x101', 'pruned_8x26', 'pruned_4x7']) {
      const z = features[key]; if (!z) continue;
      const host = $(`.hm[data-hm="${key}"]`);
      $('.empty', host).hidden = true;
      const flat = z.flat(); let zmin = pctl(flat, 0.02); let zmax = pctl(flat, 0.98);
      if (zmax - zmin < 1e-6) { zmin -= 0.5; zmax += 0.5; }
      const small = z.length * z[0].length <= 220;

      if (is3D) {
        Plotly.newPlot(`hm-${key}`, [{
          type: 'surface',
          z: z,
          colorscale: INFERNO_COLORSCALE,
          cmin: zmin,
          cmax: zmax,
          showscale: false,
          contours: {
            z: { show: true, usecolormap: true, highlightcolor: '#fff', project: { z: false } }
          }
        }], {
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor: '#0D1321',
          margin: { l: 20, r: 20, t: 10, b: 20 },
          scene: {
            xaxis: { title: 'Frames', showgrid: true, gridcolor: '#1E293B', color: '#94A3B8', tickfont: { size: 9, color: '#94A3B8' } },
            yaxis: { title: 'Coeffs', showgrid: true, gridcolor: '#1E293B', color: '#94A3B8', tickfont: { size: 9, color: '#94A3B8' } },
            zaxis: { title: '', showgrid: true, gridcolor: '#1E293B', color: '#94A3B8', showticklabels: false },
            camera: { eye: { x: 1.4, y: -1.3, z: 0.9 } },
          }
        }, PLOT_CFG);
      } else {
        plot(`hm-${key}`, [{
          type: 'heatmap', z, colorscale: INFERNO_COLORSCALE, zmin, zmax, showscale: false, zsmooth: false, xgap: small ? 1 : 0, ygap: small ? 1 : 0,
          hovertemplate: 'coeff %{y} · frame %{x}<br>z = <b>%{z:.2f}</b><extra></extra>',
        }], baseLayout({
          margin: { l: 44, r: 8, t: 6, b: 42 },
          xaxis: { title: { text: `frames (T = ${z[0].length})`, standoff: 6, font: { color: '#CBD5E1' } }, showgrid: false, tickfont: { size: 10.5, color: '#94A3B8' }, constrain: 'domain' },
          yaxis: { title: { text: `MFCC coeff (C = ${z.length})`, standoff: 6, font: { color: '#CBD5E1' } }, showgrid: false, tickfont: { size: 10.5, color: '#94A3B8' }, autorange: true },
        }));
      }
    }
  },

  renderVerdicts(models, result) {
    const root = $('#verdicts');
    root.replaceChildren(...models.map((m) => {
      const live = result ? result.models.find((x) => x.key === m.key) : null;
      const prob = live ? live.probability : null;
      const wake = !!(live && live.wake_detected);
      const thr = m.threshold;
      return h('div', { class: `verdict${m.recommended ? ' rec' : ''}${wake ? ' wake' : ''}` },
        h('header', {},
          h('h4', {}, m.label),
          m.recommended ? h('span', { class: 'rec-badge' }, 'Recommended') : null,
          h('span', { class: 'bytes mono', style: { fontSize: '11px', color: '#94A3B8' } }, `${m.C}×${m.T} · ${int(m.dim_d)}d`)
        ),
        h('div', { style: { display: 'flex', justifyContent: 'space-between', alignItems: 'center' } },
          h('span', { class: `status ${live ? (wake ? 'wake' : 'non') : ''}` }, live ? (wake ? 'WAKE DETECTED' : 'NON-WAKE') : 'AWAITING RUN'),
          h('span', { class: 'badge mono', style: { fontSize: '11px', padding: '2px 8px' } }, live ? `${fixed(live.latency_ms, 2)} ms CPU` : '— ms')
        ),
        h('div', { class: 'score num' }, prob === null ? '—' : pct(prob, 2)),
        h('div', {},
          h('div', { class: 'bar', role: 'img', 'aria-label': prob === null ? 'No score yet' : `Score ${pct(prob, 2)}, threshold ${pct(thr, 2)}` },
            h('div', { class: 'fill', style: { width: prob === null ? '0%' : `${Math.max(0, Math.min(1, prob)) * 100}%` } }),
            h('div', { class: 'tick', style: { left: `${thr * 100}%` }, title: `Threshold: ${pct(thr, 2)}` })),
          h('div', { class: 'thr', style: { marginTop: '8px' } }, `Threshold @ 1.0% FAR: ${pct(thr, 2)}`)),
        h('div', { class: 'vstats' },
          h('div', { class: 'vstat' }, 'INT8 footprint', h('span', { class: 'num' }, `${int(m.int8_bytes)} B`)),
          h('div', { class: 'vstat' }, 'Inference latency', h('span', { class: 'num' }, live ? `${fixed(live.latency_ms, 2)} ms` : '— ms'))));
    }));
  },
};
initializers.tester = () => Tester.init();

/* -------------------------------------------------------------------------
   7. TAB 4 — Edge Spec & Audit (+ Multi-Seed Verification Table)
   ------------------------------------------------------------------------- */

const Audit = {
  init() {
    this.renderMultiseed();
    this.drawOverhead();
    this.drawEigen();
    this.renderTable();
    this.renderDrawers();
    const drawer = $('#drawer-report');
    const load = async () => {
      if (drawer.dataset.loaded) return;
      drawer.dataset.loaded = '1';
      try {
        const { markdown } = await getJSON('/api/recommendation');
        $('#report-body').innerHTML = mdToHtml(markdown);
      } catch (e) {
        $('#report-body').textContent = `Could not load report: ${e.message}`;
      }
    };
    drawer.addEventListener('toggle', () => { if (drawer.open) load(); });
  },

  async renderMultiseed() {
    const root = $('#multiseed-table');
    try {
      const data = await getJSON('/api/multiseed');
      const records = data.records || [];
      if (!records.length) {
        root.innerHTML = '<div class="banner">Multi-seed verification data unavailable.</div>';
        return;
      }
      const byPipeline = {};
      records.forEach(r => { (byPipeline[r.pipeline] ||= []).push(r); });

      const stats = (vals) => {
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        const std = Math.sqrt(vals.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / vals.length);
        return { mean, std };
      };

      const order = [
        { key: 'Full MFCC (40×101)', ci: 'Baseline (0.00)', desc: '40×101 Standard MFCC · 85,130 clips', rec: false },
        { key: 'Post-hoc Pruned (8×26)', ci: '+0.0124 [-0.0268, +0.0517]', desc: '8×26 Adaptive Averaging · 19.4× smaller', rec: true },
        { key: 'Native Compact DSP (8×26)', ci: '+0.0075 [-0.0325, +0.0493]', desc: '8×26 Direct PCM Stride (hop=640) · zero intermediate', rec: true },
      ];

      const rows = [];
      for (const item of order) {
        const runs = byPipeline[item.key] || [];
        if (!runs.length) continue;
        const pr = stats(runs.map(r => r.test_pr_auc));
        const roc = stats(runs.map(r => r.test_roc_auc));
        const tpr = stats(runs.map(r => r.val_calib_tpr_1pct_far));
        const d = runs[0].dim_d;
        rows.push(h('tr', { class: item.rec ? 'rec' : '' },
          h('td', {}, h('strong', {}, item.key), h('br'), h('small', { class: 'muted' }, item.desc)),
          h('td', { class: 'num' }, `${int(d)}`),
          h('td', { class: 'num' }, `${pr.mean.toFixed(4)} ± ${pr.std.toFixed(4)}`),
          h('td', { class: 'num' }, `${roc.mean.toFixed(4)} ± ${roc.std.toFixed(4)}`),
          h('td', { class: 'num' }, `${(tpr.mean * 100).toFixed(2)}% ± ${(tpr.std * 100).toFixed(2)}%`),
          h('td', { class: 'num mono' }, item.ci)
        ));
      }

      root.replaceChildren(h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {},
          h('th', {}, 'Pipeline Representation'),
          h('th', {}, 'Dim (d)'),
          h('th', {}, 'Test PR-AUC (3-Seed)'),
          h('th', {}, 'Test ROC-AUC (3-Seed)'),
          h('th', {}, 'Calibrated TPR@1%FAR'),
          h('th', {}, 'Paired Bootstrap 95% CI (ΔPR-AUC)')
        )),
        h('tbody', {}, ...rows)
      ));
    } catch (e) {
      root.innerHTML = `<div class="banner error">Could not load multiseed results: ${e.message}</div>`;
    }
  },

  drawOverhead() {
    const pick = [
      { cfg: 'pruned_8x26', name: 'A · DSP Pruning (8×26)', fam: 'A' },
      { cfg: 'pca_d64', name: 'B · PCA d=64', fam: 'B' },
      { cfg: 'convae_d128', name: 'C · Conv-AE d=128', fam: 'C' },
      { cfg: 'umap_d32', name: 'E · UMAP', fam: 'E' },
      { cfg: 'pca_d512', name: 'B · PCA d=512', fam: 'B' },
    ].map((p) => ({ ...p, bytes: rowByConfig(p.cfg).extra_frontend_bytes_fp32 })).sort((a, b) => a.bytes - b.bytes);

    const labels = pick.map((p) => (p.bytes === 0 ? '0 B' : `${int(p.bytes / 1024)} KB`));
    const budget = 512;
    plot('chart-overhead', [{
      type: 'bar', orientation: 'h', y: pick.map((p) => p.name), x: pick.map((p) => p.bytes / 1024),
      marker: { color: pick.map((p) => COLORS[p.fam]) }, text: labels, textposition: 'outside', cliponaxis: false,
      textfont: { family: 'JetBrains Mono, monospace', size: 12, color: '#F8FAFC' },
      hovertemplate: '%{y}: <b>%{x:,.1f} KB</b><extra></extra>',
    }], baseLayout({
      margin: { l: 180, r: 40, t: 18, b: 64 },
      xaxis: { title: { text: 'Extra on-device storage before classification (KB)', font: { color: '#CBD5E1' } }, range: [0, 5200] },
      yaxis: { autorange: 'reversed', tickfont: { size: 12, color: '#CBD5E1' } },
      shapes: [{
        type: 'line', x0: budget, x1: budget, y0: -0.5, y1: pick.length - 0.5,
        line: { color: '#EF4444', width: 1.4, dash: 'dash' },
      }],
      annotations: [{
        x: budget, y: pick.length - 0.5, text: `Cortex-M4 typical SRAM (${budget} KB)`,
        showarrow: false, yanchor: 'bottom', xanchor: 'left', xshift: 4, yshift: 4,
        font: { size: 11, color: '#EF4444', family: 'JetBrains Mono, monospace' },
      }],
    }));
  },

  drawEigen() {
    const eig = DATA.eigen;
    const knee = DATA.summary.constants.variance_knee_d;
    plot('chart-eigen', [{
      type: 'scatter', mode: 'lines', x: eig.component, y: eig.cumulative,
      line: { color: COLORS.A, width: 2.8 }, fill: 'tozeroy', fillcolor: 'rgba(20, 184, 166, 0.08)',
      hovertemplate: 'd = %{x:,}<br>cumulative variance: <b>%{y:.2%}</b><extra></extra>',
    }], baseLayout({
      margin: { l: 56, r: 24, t: 18, b: 54 },
      xaxis: { type: 'log', title: { text: 'Component index (log scale)', font: { color: '#CBD5E1' } }, range: [0, Math.log10(512)] },
      yaxis: { title: { text: 'Cumulative variance ratio', font: { color: '#CBD5E1' } }, range: [0, 1.05], tickformat: '.0%' },
      shapes: [
        { type: 'line', x0: knee, x1: knee, y0: 0, y1: 0.5, line: { color: '#F97316', width: 1.4, dash: 'dash' } },
        { type: 'line', x0: 1, x1: knee, y0: 0.5, y1: 0.5, line: { color: '#F97316', width: 1.4, dash: 'dash' } },
      ],
      annotations: [{
        x: Math.log10(knee), y: 0.5, text: `50% variance knee d = ${knee}`,
        showarrow: true, arrowhead: 0, arrowwidth: 1, arrowcolor: '#F97316', ax: 60, ay: 20,
        font: { size: 11, color: '#F8FAFC' }, bgcolor: '#111827', bordercolor: '#334155', borderpad: 5,
      }],
    }));
  },

  renderTable() {
    const root = $('#rec-table');
    const cols = [
      { key: 'name', label: 'Representation' },
      { key: 'shape', label: 'Shape' },
      { key: 'dim_d', label: 'Dimensions', num: true },
      { key: 'bytes_int8', label: 'INT8 Size', num: true, fmt: (v) => fmtBytes(v) },
      { key: 'vs_pcm', label: 'vs. Raw PCM', num: true, fmt: (v) => `${fixed(v, 1)}×` },
      { key: 'vs_mfcc', label: 'vs. Full MFCC', num: true, fmt: (v) => `${fixed(v, 1)}×` },
      { key: 'test_pr_auc', label: 'Test PR-AUC', num: true, fmt: (v) => fixed(v, 4) },
      { key: 'tpr', label: 'TPR @ 1% FAR', num: true, fmt: (v) => pct(v, 2) },
      { key: 'overhead', label: 'Frontend Storage', num: true, fmt: (v) => fmtBytes(v) },
    ];
    root.replaceChildren(h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, ...cols.map((c) => h('th', {}, c.label)))),
      h('tbody', {}, ...DATA.summary.table.map((row) => h('tr', { class: row.recommended ? 'rec' : '' },
        ...cols.map((c) => {
          const val = row[c.key];
          return h('td', { class: c.num ? 'num' : '' }, c.fmt ? c.fmt(val) : String(val ?? '—'));
        }))))));
  },

  renderDrawers() {
    const a = DATA.summary.audit;
    $('#drawer-leak').replaceChildren(
      h('p', {}, 'Held-out test performance is verified to have zero data leakage:'),
      h('div', { class: 'stat-trio' },
        h('div', { class: 'mini' }, h('span', { class: 'k' }, 'Train speakers'), h('span', { class: 'v' }, int(a.speakers.train)), h('span', { class: 's' }, 'disjoint split')),
        h('div', { class: 'mini' }, h('span', { class: 'k' }, 'Validation speakers'), h('span', { class: 'v' }, int(a.speakers.val)), h('span', { class: 's' }, 'for threshold calibration')),
        h('div', { class: 'mini' }, h('span', { class: 'k' }, 'Held-out test speakers'), h('span', { class: 'v' }, int(a.speakers.test)), h('span', { class: 's' }, 'for final evaluation'))),
      h('div', { class: 'zero-line' }, h('span', { class: 'num' }, '0'), h('span', {}, 'speaker overlap between splits · calibrated white Gaussian noise (no babble leakage).'))
    );

    $('#drawer-forensic').replaceChildren(
      h('p', {}, 'During Phase 4 forensic audit, Family C (Conv-AE) configurations were evaluated under strict alignment to confirm true out-of-sample representation performance.'),
      h('p', {}, 'All latent dimensions maintain reproducible checkpoint seeds and frozen evaluation splits matching Families A, B, D, and E.')
    );
  },
};
initializers.audit = () => Audit.init();

/* -------------------------------------------------------------------------
   8. Bootloader
   ------------------------------------------------------------------------- */

function escapeHtml(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

function texLite(src) {
  let s = escapeHtml(src.trim());
  const braces = (re, fn) => { for (let i = 0; i < 12; i++) { const next = s.replace(re, fn); if (next === s) break; s = next; } };
  braces(/\\(?:text|mathrm|operatorname)\{([^{}]*)\}/g, (_, a) => a);
  braces(/\\mathbf\{([^{}]*)\}/g, (_, a) => `<b>${a}</b>`);
  braces(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, (_, a, b) => { const simple = (t) => /^[\w.,]+$/.test(t.trim()); return `${simple(a) ? a : `(${a})`}/${simple(b) ? b : `(${b})`}`; });
  braces(/\^\{([^{}]*)\}/g, (_, a) => `<sup>${a}</sup>`);
  braces(/_\{([^{}]*)\}/g, (_, a) => `<sub>${a}</sub>`);
  const sym = {
    times: '×', cdot: '·', rightarrow: '→', to: '→', approx: '≈', sum: 'Σ', lambda: 'λ', sigma: 'σ', le: '≤', ge: '≥', leq: '≤', geq: '≥',
    sim: '~', quad: ' ', qquad: '  ', left: '', right: '', ldots: '…', dots: '…', pm: '±', infty: '∞', ll: '≪', gg: '≫', neq: '≠',
  };
  s = s.replace(/\\([A-Za-z]+)/g, (_, w) => (w in sym ? sym[w] : w));
  s = s.replace(/\\[;,! ]/g, ' ').replace(/\\%/g, '%').replace(/\\_/g, '_').replace(/\\&/g, '&amp;');
  s = s.replace(/\^([A-Za-z0-9*+-])/g, '<sup>$1</sup>').replace(/_([A-Za-z0-9])/g, '<sub>$1</sub>');
  return s.replace(/[{}]/g, '');
}

function mdToHtml(md) {
  const lines = md.replace(/\r/g, '').split('\n');
  const store = [];
  const stash = (html) => { store.push(html); return `\u0000${store.length - 1}\u0000`; };

  const inline = (t) => {
    t = t.replace(/\$([^$\n]+?)\$/g, (_, m) => stash(`<span class="math">${texLite(m)}</span>`));
    t = escapeHtml(t)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^*\w])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
    return t.replace(/\u0000(\d+)\u0000/g, (_, n) => store[Number(n)]);
  };

  const isListItem = (l) => /^\s*(?:[-*]|\d+\.)\s+/.test(l);
  const isTableStart = (i) => /^\s*\|/.test(lines[i]) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1]);

  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const hm = line.match(/^(#{1,6})\s+(.*)$/);
    if (hm) { const lvl = Math.min(4, hm[1].length); out.push(`<h${lvl}>${inline(hm[2])}</h${lvl}>`); i++; continue; }
    if (/^---+\s*$/.test(line)) { out.push('<hr>'); i++; continue; }

    if (/^\s*\$\$/.test(line)) {
      let body = line.trim().replace(/^\$\$/, '');
      if (/\$\$\s*$/.test(body)) body = body.replace(/\$\$\s*$/, '');
      else { i++; while (i < lines.length && !/\$\$/.test(lines[i])) { body += ` ${lines[i]}`; i++; } if (i < lines.length) body += ` ${lines[i].replace(/\$\$.*$/, '')}`; }
      out.push(`<div class="math-block">${texLite(body)}</div>`); i++; continue;
    }

    if (isTableStart(i)) {
      const split = (l) => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
      const head = split(lines[i]);
      const align = split(lines[i + 1]).map((c) => (/^:-+:$/.test(c) ? 'center' : /-+:$/.test(c) ? 'right' : 'left'));
      i += 2; const body = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) { body.push(split(lines[i])); i++; }
      const cell = (tag, c, k) => `<${tag} style="text-align:${align[k] || 'left'}">${inline(c)}</${tag}>`;
      out.push(`<div class="tbl-wrap"><table><thead><tr>${head.map((c, k) => cell('th', c, k)).join('')}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c, k) => cell('td', c, k)).join('')}</tr>`).join('')}</tbody></table></div>`);
      continue;
    }

    if (isListItem(line)) {
      const items = [];
      while (i < lines.length && lines[i].trim() && (isListItem(lines[i]) || /^\s{2,}\S/.test(lines[i]))) {
        const m = lines[i].match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
        if (m) items.push({ indent: m[1].length, ordered: /\d/.test(m[2]), text: m[3], extra: [] });
        else if (items.length) {
          const t = lines[i].trim();
          items[items.length - 1].extra.push(/^\$\$/.test(t) ? `<div class="math-block">${texLite(t.replace(/^\$\$|\$\$$/g, ''))}</div>` : ` ${inline(t)}`);
        }
        i++;
      }
      let html = ''; const stack = [];
      for (const it of items) {
        while (stack.length && it.indent < stack[stack.length - 1].indent) html += `</li></${stack.pop().tag}>`;
        const top = stack[stack.length - 1];
        if (!top || it.indent > top.indent) { const tag = it.ordered ? 'ol' : 'ul'; stack.push({ indent: it.indent, tag }); html += `<${tag}><li>`; } else html += '</li><li>';
        html += inline(it.text) + it.extra.join('');
      }
      while (stack.length) html += `</li></${stack.pop().tag}>`;
      out.push(html); continue;
    }

    const para = [];
    while (i < lines.length && lines[i].trim() && !/^#{1,6}\s/.test(lines[i]) && !/^---+\s*$/.test(lines[i]) && !isListItem(lines[i]) && !/^\s*\$\$/.test(lines[i]) && !isTableStart(i)) {
      para.push(lines[i]); i++;
    }
    out.push(`<p>${inline(para.join(' '))}</p>`);
  }
  return out.join('\n');
}

async function boot() {
  try {
    const [results, snr, eigen, summary, thresholds, catalog, samples] = await Promise.all([
      getJSON('/api/results'),
      getJSON('/api/snr'),
      getJSON('/api/eigenspectrum'),
      getJSON('/api/summary'),
      getJSON('/api/thresholds'),
      getJSON('/api/representations'),
      getJSON('/api/samples'),
    ]);
    DATA.results = results;
    DATA.snr = snr;
    DATA.eigen = eigen;
    DATA.summary = summary;
    DATA.thresholds = thresholds;
    DATA.catalog = catalog;
    DATA.samples = samples;

    setupTabs();
    const initial = location.hash.slice(1);
    activateTab(TAB_ORDER.includes(initial) ? initial : 'structure', { updateHash: false });
  } catch (err) {
    console.error('Fatal boot error:', err);
    $('#main').replaceChildren(h('div', { class: 'banner error boot-error' },
      h('h3', {}, 'Could not initialize Acoustic Studio'),
      h('p', {}, err.message),
      h('p', { class: 'cap' }, 'Check that the FastAPI server is running with all demo assets loaded.')
    ));
  }
}

document.addEventListener('DOMContentLoaded', boot);
