/* ==========================================================================
   SIH26172 / G7 — Minimal Audio Representations · frontend
   Vanilla ES2020 module. No build step. Plotly (CDN) for every chart.

   Sections
     1. Utilities & design constants
     2. Plotly helpers
     3. Tab controller
     4. Tab 1  Structure vs. Size
     5. Tab 2  Manifold Collapse
     6. Tab 3  Live Audio Tester (+ microphone recorder, 16 kHz WAV encoder)
     7. Tab 4  Edge Spec & Audit (+ tiny markdown/TeX renderer)
     8. Boot
   ========================================================================== */

/* -------------------------------------------------------------------------
   1. Utilities & design constants
   ------------------------------------------------------------------------- */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const nf = new Intl.NumberFormat('en-US');
const int = (n) => nf.format(Math.round(n));
const pct = (v, d = 2) => `${(v * 100).toFixed(d)}%`;
const fixed = (v, d = 2) => Number(v).toFixed(d);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function fmtBytes(n) {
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
    else if (k === 'style' && typeof v === 'object') { for (const [sk, sv] of Object.entries(v)) { if (sk.startsWith('--')) el.style.setProperty(sk, sv); else el.style[sk] = sv; } }
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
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

const COLORS = {
  A: '#0F766E', B: '#2563EB', C: '#7C3AED', D: '#D97706', E: '#E11D48',
  text: '#0F172A', text2: '#475569', text3: '#64748B',
  grid: '#EEF2F7', line: '#CBD5E1',
  target: '#EA580C', hardneg: '#2563EB', noise: '#334155', general: '#CBD5E1',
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
   2. Plotly helpers
   ------------------------------------------------------------------------- */

const PLOT_CFG = { displayModeBar: false, responsive: true, scrollZoom: false, doubleClick: 'reset' };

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
    font: { family: 'Inter, system-ui, sans-serif', size: 12.5, color: COLORS.text2 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 64, r: 22, t: 40, b: 62 },
    hovermode: 'closest',
    hoverlabel: {
      bgcolor: '#FFFFFF', bordercolor: '#E2E8F0',
      font: { family: 'JetBrains Mono, monospace', size: 12, color: COLORS.text },
    },
    xaxis: { gridcolor: COLORS.grid, linecolor: COLORS.line, zeroline: false, tickfont: { size: 11.5 }, automargin: true, title: { standoff: 12 } },
    yaxis: { gridcolor: COLORS.grid, linecolor: COLORS.line, zeroline: false, tickfont: { size: 11.5 }, automargin: true, title: { standoff: 10 } },
    legend: { orientation: 'h', x: 0, xanchor: 'left', y: 1.04, yanchor: 'bottom', font: { size: 12 }, itemsizing: 'constant' },
  }, extra);
}

function plot(id, traces, layout) {
  const el = typeof id === 'string' ? document.getElementById(id) : id;
  if (!window.Plotly) {
    el.replaceChildren(h('div', { class: 'banner warn' }, 'Plotly could not be loaded from the CDN. Check your internet connection and reload.'));
    return Promise.resolve();
  }
  return window.Plotly.react(el, traces, layout, PLOT_CFG);
}

function resizeCharts(root) {
  if (!window.Plotly) return;
  $$('.js-plotly-plot', root).forEach((el) => { try { window.Plotly.Plots.resize(el); } catch (_) { /* detached */ } });
}

const rowsOf = () => DATA.results;
const rowByConfig = (cfg) => DATA.results.find((r) => r.config === cfg);
const tickLabelD = (d) => `${nf.format(d)}<br><span style="font-size:10px;color:${COLORS.text3}">${nf.format(d)} B</span>`;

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
      { label: 'Optimal Test PR-AUC', value: fixed(k.pr_auc.elbow, 4), sub: `+${fixed(k.pr_auc.delta_points, 1)} pts over full baseline` },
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

    // Reference lines are traces on a hidden 0..1 overlay axis (data coordinates stay valid on a log x-axis);
    // their labels sit above the plot as annotations (annotation x on a log axis is log10 of the value).
    const c = DATA.summary.constants;
    const ref = (x, color) => ({
      type: 'scatter', mode: 'lines', x: [x, x], y: [0, 1], yaxis: 'y2', showlegend: false, hoverinfo: 'skip',
      line: { color, width: 1.4, dash: 'dash' },
    });
    traces.push({
      type: 'scatter', mode: 'lines', x: [1.6, c.collapse_cliff_d, c.collapse_cliff_d, 1.6], y: [0, 0, 1, 1], yaxis: 'y2',
      fill: 'toself', fillcolor: 'rgba(100,116,139,0.07)', line: { width: 0 }, showlegend: false, hoverinfo: 'skip',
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
        title: { text: 'Representation dimension d  ·  INT8 bytes per 1.0 s window (log scale)' },
      },
      yaxis: { title: { text: m.label + (m.lowerBetter ? '  (lower is better)' : '') }, tickformat: m.tick, rangemode: 'tozero' },
      yaxis2: { overlaying: 'y', range: [0, 1], visible: false, fixedrange: true },
    }));
    $('#main-chart-cap').innerHTML = `Every one of the ${rowsOf().length} configurations, plotted against dimension <span class="mono">d</span> (INT8 bytes = <span class="mono">d</span>). Toggle families to isolate a method.`;
  },

  drawDivergence() {
    const traces = FAMILIES.map((f) => {
      const rows = rowsOf().filter((r) => r.family_key === f.key);
      return {
        type: 'scatter', mode: 'markers', name: f.label,
        x: rows.map((r) => r.variance_explained_r2), y: rows.map((r) => r.test_pr_auc),
        customdata: rows.map((r) => [r.config, r.dim_d]),
        marker: { color: f.color, size: f.key === 'A' ? 10 : 8, opacity: f.key === 'A' ? 0.95 : 0.8, line: { color: '#fff', width: 1 } },
        hovertemplate: '<b>%{customdata[0]}</b> (d=%{customdata[1]:,})<br>R²: <b>%{x:.3f}</b><br>PR-AUC: <b>%{y:.3f}</b><extra></extra>',
      };
    });
    const e = rowByConfig('pruned_8x26'); const b = rowByConfig('pruned_40x101'); const p = rowByConfig('pca_d512');
    const note = (r, text, ax, ay, color) => ({
      x: r.variance_explained_r2, y: r.test_pr_auc, text, showarrow: true, arrowhead: 0, arrowwidth: 1, arrowcolor: color,
      ax, ay, font: { size: 11, color: COLORS.text }, bgcolor: 'rgba(255,255,255,0.92)', bordercolor: '#E2E8F0', borderpad: 4, align: 'left',
    });
    plot('chart-diverge', traces, baseLayout({
      margin: { l: 64, r: 24, t: 50, b: 60 },
      legend: { font: { size: 11.5 }, entrywidth: 0, tracegroupgap: 4 },
      xaxis: { title: { text: 'Out-of-sample variance explained (R²)' }, range: [-0.03, 1.08], tickformat: '.1f' },
      yaxis: { title: { text: 'Wake-word test PR-AUC' }, range: [-0.02, 1.14], tickformat: '.1f' },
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
      { key: 'pruned_40x101', name: 'Full (40×101)', color: '#334155', dash: 'solid', width: 2.2 },
      { key: 'pruned_10x51', name: 'Mid (10×51)', color: '#2BA79B', dash: 'dot', width: 2.4 },
      { key: 'pruned_8x26', name: 'Elbow (8×26)', color: COLORS.A, dash: 'solid', width: 3.6 },
      { key: 'pruned_4x7', name: 'Near-Collapse (4×7)', color: '#94A3B8', dash: 'dash', width: 2.2 },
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
        line: { color: s.color, width: s.width, dash: s.dash }, marker: { color: s.color, size: s.key === 'pruned_8x26' ? 10 : 8, line: { color: '#fff', width: 1.2 } },
        hovertemplate: metric === 'test_pr_auc' ? '%{y:.3f}' : '%{y:.1%}',
      };
    });
    plot('chart-snr', traces, baseLayout({
      margin: { l: 64, r: 24, t: 56, b: 60 },
      hovermode: 'x unified',
      xaxis: { title: { text: 'White-noise SNR' }, type: 'category', categoryarray: order, fixedrange: true },
      yaxis: { title: { text: label }, range: [0, 1.02], tickformat: metric === 'test_pr_auc' ? '.1f' : '.0%', fixedrange: true },
    }));
  },
};
initializers.structure = () => Structure.init();

/* -------------------------------------------------------------------------
   5. TAB 2 — Manifold Collapse
   ------------------------------------------------------------------------- */

const CLUSTER_PALETTE = ['#4E79A7', '#F28E2B', '#59A14F', '#B07AA1', '#76B7B2', '#EDC948', '#9C755F', '#BAB0AC', '#E15759', '#2F4B7C'];
const K2_PALETTE = ['#64748B', '#0891B2'];

const GROUND = [ // drawing order: back -> front (target on top)
  { key: 'general_speech', name: 'general speech', color: COLORS.general, size: 4, opacity: 0.35 },
  { key: 'noise_silence', name: 'noise / silence', color: COLORS.noise, size: 5, opacity: 0.70 },
  { key: 'hard_negative', name: 'hard negative', color: COLORS.hardneg, size: 5, opacity: 0.65 },
  { key: 'target', name: 'marvin (target)', color: COLORS.target, size: 7, opacity: 0.92 },
];

const Manifold = {
  family: 'A',
  idx: 1,
  proj: 'umap',
  color: 'ground',
  cache: new Map(),
  token: 0,

  reps(family) {
    return DATA.catalog.filter((c) => c.family_key === family).sort((a, b) => b.dim_d - a.dim_d);
  },
  current() { return this.reps(this.family)[this.idx]; },

  async init() {
    $$('#m-family button').forEach((btn) => btn.addEventListener('click', () => {
      this.family = btn.dataset.family;
      const list = this.reps(this.family);
      this.idx = this.family === 'A' ? Math.min(1, list.length - 1) : Math.min(1, list.length - 1);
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
    $('#m-range').addEventListener('input', (e) => { this.idx = Number(e.target.value); this.update(); });

    this.buildScrubber();
    await this.update();
    // Warm the cache for instant scrubbing.
    DATA.catalog.forEach((c) => this.load(c.representation).catch(() => {}));
  },

  syncFamilyButtons() {
    $$('#m-family button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.family === this.family)));
  },

  buildScrubber() {
    const list = this.reps(this.family);
    const range = $('#m-range');
    range.max = String(list.length - 1);
    range.value = String(this.idx);
    $('#m-scrub-label').textContent = this.family === 'A' ? 'Front-end size  (C × T)' : 'PCA latent dimension';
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
    if (mine !== this.token) return; // a newer selection superseded this one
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
    const xs = this.proj === 'umap' ? d.umap_x : d.pca_x;
    const ys = this.proj === 'umap' ? d.umap_y : d.pca_y;
    const hover = '<b>%{customdata[0]}</b><br>sub-group: %{customdata[1]}<br>speaker: %{customdata[2]}<br>cluster (K=10): %{customdata[3]}<extra></extra>';
    const pick = (idxs) => ({
      x: idxs.map((i) => xs[i]), y: idxs.map((i) => ys[i]), customdata: idxs.map((i) => d._custom[i]),
    });
    const traces = [];

    if (this.color === 'ground') {
      GROUND.forEach((g, rank) => {
        const idxs = d._groups[g.key] || [];
        traces.push({
          type: 'scattergl', mode: 'markers', name: g.name, legendrank: 4 - rank, ...pick(idxs),
          marker: { color: g.color, size: g.size, opacity: g.opacity },
          hovertemplate: hover,
        });
      });
    } else {
      const sets = this.color === 'k10' ? d._k10 : d._k2;
      const palette = this.color === 'k10' ? CLUSTER_PALETTE : K2_PALETTE;
      sets.forEach((idxs, k) => {
        traces.push({
          type: 'scattergl', mode: 'markers', name: `cluster ${k}`, ...pick(idxs),
          marker: { color: palette[k], size: 5, opacity: 0.72 }, hovertemplate: hover,
        });
      });
      // Ring the true wake-word clips so the reader can see where they fall among the clusters.
      traces.push({
        type: 'scattergl', mode: 'markers', name: 'marvin (target)', ...pick(d._groups.target || []),
        marker: { symbol: 'circle-open', color: COLORS.target, size: 9, opacity: 1, line: { color: COLORS.target, width: 1.4 } },
        hovertemplate: hover,
      });
    }

    const axis = (t) => ({ title: { text: t, standoff: 8 }, showticklabels: false, zeroline: false, gridcolor: COLORS.grid, linecolor: COLORS.line, showline: true, mirror: false });
    const label = this.proj === 'umap' ? 'UMAP' : 'PCA';
    plot('chart-manifold', traces, baseLayout({
      margin: { l: 38, r: 16, t: 44, b: 40 },
      dragmode: 'pan',
      uirevision: `${c.representation}|${this.proj}`,
      xaxis: axis(`${label}-1`), yaxis: axis(`${label}-2`),
      legend: { y: 1.02 },
    })).then(() => { const el = $('#chart-manifold'); if (el.layout && el.layout.dragmode !== 'pan') window.Plotly.relayout(el, { dragmode: 'pan' }); });

    const how = this.color === 'ground' ? 'Colours are ground-truth sub-groups (never seen by the projection).' : `Colours are unsupervised K-Means clusters (${this.color === 'k10' ? 'K=10' : 'K=2'}); orange rings mark true "marvin" clips.`;
    $('#m-foot').textContent = `${c.representation} · ${int(d.n)} held-out anchor clips · ${how}`;
  },
};
initializers.manifold = () => Manifold.init();

/* -------------------------------------------------------------------------
   6. TAB 3 — Live Audio Tester
   ------------------------------------------------------------------------- */

/* ---- 6a. WAV encoding + anti-aliased resampling (pure JS) --------------- */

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

/** Windowed-sinc resampler with a low-pass at 94% of the output Nyquist (no aliasing). */
function resampleSinc(x, srIn, srOut) {
  if (srIn === srOut) return Float32Array.from(x);
  const ratio = srIn / srOut;
  const outLen = Math.round(x.length / ratio);
  const out = new Float32Array(outLen);
  const fc = 0.5 * Math.min(1, 1 / ratio) * 0.94;      // cycles per input sample
  const half = Math.ceil(8 * Math.max(1, ratio));        // kernel half-width in input samples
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

/* ---- 6b. Microphone (Web Audio API) ------------------------------------- */

const Mic = (() => {
  let ctx = null; let stream = null; let analyser = null; let node = null; let sink = null; let raf = 0;
  let collecting = false; let chunks = []; let collected = 0; let target = 0; let onDone = null;
  let recStart = 0; let recording = false; let frozen = null;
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
    g.strokeStyle = '#E2E8F0'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, mid); g.lineTo(W, mid); g.stroke();
    if (!samples) return;
    g.strokeStyle = color; g.lineWidth = Math.max(1.5, (window.devicePixelRatio || 1) * 1.3); g.lineJoin = 'round'; g.beginPath();
    const step = samples.length / W;
    for (let x = 0; x < W; x++) {
      // min/max envelope per pixel column keeps short transients visible
      const a = Math.floor(x * step); const b = Math.min(samples.length, Math.max(a + 1, Math.floor((x + 1) * step)));
      let lo = 1; let hi = -1;
      for (let i = a; i < b; i++) { const s = samples[i]; if (s < lo) lo = s; if (s > hi) hi = s; }
      g.moveTo(x + 0.5, mid - Math.max(-1, Math.min(1, hi * gain)) * mid * 0.92);
      g.lineTo(x + 0.5, mid - Math.max(-1, Math.min(1, lo * gain)) * mid * 0.92);
    }
    g.stroke();
  }

  function loop() {
    if (!analyser) return;
    if (!frozen) {
      analyser.getFloatTimeDomainData(buf);
      drawWave(buf, { gain: 3, color: recording ? COLORS.target : COLORS.A });
    }
    if (recording) {
      const p = Math.min(1, (performance.now() - recStart) / 1000);
      $('#scope-progress').style.width = `${p * 100}%`;
    }
    raf = requestAnimationFrame(loop);
  }

  function onChunk(c) {
    if (!collecting) return;
    chunks.push(c); collected += c.length;
    if (collected >= target) { collecting = false; const done = onDone; onDone = null; if (done) done(); }
  }

  async function enable() {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Microphone access needs a secure context. Open the app at http://localhost:8000 (not a LAN IP address).');
    }
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const AC = window.AudioContext || window.webkitAudioContext;
    ctx = new AC({ latencyHint: 'interactive' });
    await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    analyser = ctx.createAnalyser(); analyser.fftSize = 2048; src.connect(analyser);
    sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination); // keeps the graph pulled, stays silent

    if (ctx.audioWorklet && window.AudioWorkletNode) {
      const code = "class Cap extends AudioWorkletProcessor{process(i){const c=i[0]&&i[0][0];if(c)this.port.postMessage(c.slice(0));return true;}}registerProcessor('cap-proc',Cap);";
      const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
      try { await ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
      node = new AudioWorkletNode(ctx, 'cap-proc', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
      node.port.onmessage = (e) => onChunk(e.data);
    } else { // legacy fallback
      node = ctx.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = (e) => onChunk(new Float32Array(e.inputBuffer.getChannelData(0)));
    }
    src.connect(node); node.connect(sink);
    frozen = null;
    cancelAnimationFrame(raf); loop();
  }

  /** Counts in, then records exactly 1.0 s of samples at the context rate. */
  async function capture(ui) {
    if (!ctx) throw new Error('Microphone is not enabled.');
    frozen = null;
    for (const n of [3, 2, 1]) { ui.count(n); await sleep(380); }
    ui.count(0);
    chunks = []; collected = 0; target = Math.round(ctx.sampleRate);
    await new Promise((resolve) => {
      onDone = resolve; collecting = true; recording = true; recStart = performance.now(); ui.start();
    });
    recording = false;
    const raw = new Float32Array(target);
    let o = 0;
    for (const c of chunks) { const take = Math.min(c.length, target - o); raw.set(c.subarray(0, take), o); o += take; if (o >= target) break; }
    const sr = ctx.sampleRate;
    const pcm16k = resampleSinc(raw, sr, 16000);
    const out = new Float32Array(16000); out.set(pcm16k.subarray(0, 16000));
    frozen = out; drawWave(out, { gain: 1, color: COLORS.A });
    return { samples: out, sourceRate: sr };
  }

  function disable() {
    cancelAnimationFrame(raf); raf = 0; recording = false; collecting = false; onDone = null;
    try { if (node) { node.disconnect(); if (node.port) node.port.onmessage = null; node.onaudioprocess = null; } } catch (_) { /* noop */ }
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (ctx && ctx.state !== 'closed') ctx.close().catch(() => {});
    ctx = stream = analyser = node = sink = null; frozen = null;
  }

  return {
    enable, capture, disable, drawWave, fitCanvas,
    get active() { return !!ctx; },
    clearFrozen() { frozen = null; },
  };
})();

/* ---- 6c. Tester controller ---------------------------------------------- */

const Tester = {
  source: 'samples',
  sampleId: null,
  blob: null,        // mic / upload WAV bytes
  blobLabel: '',
  snr: 'Clean',
  busy: false,
  result: null,
  playerObjectUrl: null,

  init() {
    this.renderSamples();
    this.bindSource();
    this.bindNoise();
    this.bindMic();
    this.bindUpload();
    $('#run-btn').addEventListener('click', () => this.run());
    this.renderVerdicts(DATA.thresholds.models, null);
    if (!DATA.thresholds.inference_ready) {
      $('#run-error').hidden = false;
      $('#run-error').textContent = `Live inference is unavailable: ${DATA.thresholds.inference_error || 'model assets not loaded'}. The other tabs still work.`;
      $('#run-btn').disabled = true;
    }
    // Pre-select sample_id === 2 (sample_02_target_marvin.wav) by default if present (fallback to first target clip)
    const preferred = DATA.samples.samples.find((s) => s.sample_id === 2)
      || DATA.samples.samples.find((s) => s.sub_group === 'target')
      || DATA.samples.samples[0];
    if (preferred) this.selectSample(preferred.sample_id);
  },

  onHide() {
    if (Mic.active) { Mic.disable(); this.resetMicUi(); }
  },

  /* -- source switching -- */
  bindSource() {
    $$('#src-seg button').forEach((btn) => btn.addEventListener('click', () => this.setSource(btn.dataset.src)));
  },

  setSource(src) {
    if (this.source === 'mic' && src !== 'mic' && Mic.active) { Mic.disable(); this.resetMicUi(); }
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
      cap.textContent = 'Source clip, before any noise. Run the evaluation to hear the exact buffer sent to the models.';
    } else if (this.hasClip()) {
      this.playerObjectUrl = URL.createObjectURL(this.blob);
      player.src = this.playerObjectUrl;
      cap.textContent = `${this.blobLabel} · preview before noise. Run the evaluation to hear the exact evaluated buffer.`;
    } else {
      player.removeAttribute('src'); player.load();
      cap.textContent = this.source === 'mic' ? 'Enable the microphone and record a 1.0 s clip.' : this.source === 'upload' ? 'Choose a .wav file to preview it.' : 'Select a clip to preview it.';
    }
  },

  revokePlayerUrl() { if (this.playerObjectUrl) { URL.revokeObjectURL(this.playerObjectUrl); this.playerObjectUrl = null; } },

  /* -- held-out clips -- */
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

  /* -- noise -- */
  bindNoise() {
    $$('#noise-seg button').forEach((btn) => btn.addEventListener('click', () => {
      this.snr = btn.dataset.snr;
      $$('#noise-seg button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      this.markStale();
    }));
  },

  /* -- microphone -- */
  bindMic() {
    const enableBtn = $('#mic-enable'); const recBtn = $('#mic-record');
    enableBtn.addEventListener('click', async () => {
      if (Mic.active) { Mic.disable(); this.resetMicUi(); return; }
      enableBtn.disabled = true;
      try {
        await Mic.enable();
        enableBtn.textContent = 'Turn microphone off';
        recBtn.disabled = false;
        $('#scope-overlay').textContent = '';
        $('#mic-status').textContent = 'Listening. Press record, wait for the count-in, then say “marvin”.';
      } catch (err) {
        $('#mic-status').textContent = err.name === 'NotAllowedError' ? 'Microphone permission was denied. Allow it in the browser address bar and try again.' : err.message;
        Mic.disable();
      } finally { enableBtn.disabled = false; }
    });

    recBtn.addEventListener('click', async () => {
      const overlay = $('#scope-overlay'); const prog = $('#scope-progress');
      recBtn.disabled = true; enableBtn.disabled = true;
      prog.style.width = '0';
      try {
        const { samples, sourceRate } = await Mic.capture({
          count: (n) => { overlay.className = 'scope-overlay big'; overlay.textContent = n > 0 ? String(n) : ''; },
          start: () => { overlay.className = 'scope-overlay rec'; overlay.textContent = '● Recording — speak now'; },
        });
        overlay.className = 'scope-overlay'; overlay.textContent = ''; prog.style.width = '0';
        this.blob = encodeWav16(samples, 16000); this.blobSource = 'mic';
        this.blobLabel = `Microphone · 1.0 s · ${(sourceRate / 1000).toFixed(sourceRate % 1000 ? 1 : 0)} kHz → 16 kHz mono`;
        $('#mic-status').textContent = 'Captured. Record again any time, or run the evaluation.';
        this.syncRunState(); this.markStale(); this.refreshPreview();
      } catch (err) {
        overlay.className = 'scope-overlay'; overlay.textContent = '';
        $('#mic-status').textContent = `Recording failed: ${err.message}`;
      } finally { recBtn.disabled = !Mic.active; enableBtn.disabled = false; }
    });
  },

  resetMicUi() {
    $('#mic-enable').textContent = 'Enable microphone';
    $('#mic-record').disabled = true;
    const o = $('#scope-overlay'); o.className = 'scope-overlay'; o.textContent = 'Microphone is off';
    $('#scope-progress').style.width = '0';
    $('#mic-status').textContent = this.blob && this.blobSource === 'mic' ? 'Clip captured. Re-enable the microphone to record again.' : 'Captures exactly 1.0 s, resampled to 16 kHz mono in your browser.';
    Mic.drawWave(null);
  },

  /* -- upload -- */
  bindUpload() {
    const drop = $('#drop'); const input = $('#file-input');
    const take = (file) => {
      if (!file) return;
      const ok = /\.wav$/i.test(file.name) || /wav/i.test(file.type);
      if (!ok) { this.showError('Please choose a .wav file.'); return; }
      if (file.size > 32 * 1024 * 1024) { this.showError('That file is larger than the 32 MB limit.'); return; }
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

  /* -- running -- */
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
        try { const j = await res.json(); detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch (_) { /* keep */ }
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
    // exact evaluated buffer -> player
    this.revokePlayerUrl();
    $('#player').src = `data:audio/wav;base64,${r.audio_wav_b64}`;
    const noisy = r.snr_db !== null && r.snr_db !== undefined;
    $('#player-cap').innerHTML = `Exact buffer sent to the models · <span class="num">16 kHz mono · ${int(r.n_samples)} samples</span> · ${noisy ? `white noise at <span class="num">${fixed(r.noise.measured_snr_db, 2)} dB</span> SNR` : 'clean (no noise)'}`;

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
    $('#result-meta').replaceChildren(...bits.map(([k, v]) => h('span', {}, `${k}: `, h('span', { class: 'num' }, v))), h('span', {}, 'Latency is measured on the server CPU, not on a microcontroller.'));
  },

  drawHeatmaps(features) {
    const pctl = (flat, p) => { const a = Float32Array.from(flat).sort(); return a[Math.min(a.length - 1, Math.max(0, Math.round(p * (a.length - 1))))]; };
    for (const key of ['pruned_40x101', 'pruned_8x26', 'pruned_4x7']) {
      const z = features[key]; if (!z) continue;
      const host = $(`.hm[data-hm="${key}"]`);
      $('.empty', host).hidden = true;
      const flat = z.flat(); let zmin = pctl(flat, 0.02); let zmax = pctl(flat, 0.98);
      if (zmax - zmin < 1e-6) { zmin -= 0.5; zmax += 0.5; }
      const small = z.length * z[0].length <= 220;
      plot(`hm-${key}`, [{
        type: 'heatmap', z, colorscale: 'Viridis', zmin, zmax, showscale: false, zsmooth: false, xgap: small ? 1 : 0, ygap: small ? 1 : 0,
        hovertemplate: 'coeff %{y} · frame %{x}<br>z = <b>%{z:.2f}</b><extra></extra>',
      }], baseLayout({
        margin: { l: 44, r: 8, t: 6, b: 42 },
        xaxis: { title: { text: `frames (T = ${z[0].length})`, standoff: 6 }, showgrid: false, tickfont: { size: 10.5 }, constrain: 'domain' },
        yaxis: { title: { text: `MFCC coeff (C = ${z.length})`, standoff: 6 }, showgrid: false, tickfont: { size: 10.5 }, autorange: true },
      }));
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
        h('header', {}, h('h4', {}, m.label), m.recommended ? h('span', { class: 'rec-badge' }, 'Recommended') : null),
        h('span', { class: `status ${live ? (wake ? 'wake' : 'non') : ''}` }, live ? (wake ? 'WAKE DETECTED' : 'NON-WAKE') : 'AWAITING RUN'),
        h('div', { class: 'score num' }, prob === null ? '—' : pct(prob, 2)),
        h('div', {},
          h('div', { class: 'bar', role: 'img', 'aria-label': prob === null ? 'No score yet' : `Score ${pct(prob, 2)}, threshold ${pct(thr, 2)}` },
            h('div', { class: 'fill', style: { width: prob === null ? '0%' : `${Math.max(0, Math.min(1, prob)) * 100}%` } }),
            h('div', { class: 'tick', style: { left: `${thr * 100}%` } })),
          h('div', { class: 'thr', style: { marginTop: '8px' } }, `Threshold @ 1.0% FAR: ${pct(thr, 2)}`)),
        h('div', { class: 'vstats' },
          h('div', { class: 'vstat' }, 'INT8 footprint', h('span', { class: 'num' }, `${int(m.int8_bytes)} B`)),
          h('div', { class: 'vstat' }, 'Inference latency', h('span', { class: 'num' }, live ? `${fixed(live.latency_ms, 2)} ms` : '— ms'))));
    }));
  },
};
initializers.tester = () => Tester.init();

/* -------------------------------------------------------------------------
   7. TAB 4 — Edge Spec & Audit
   ------------------------------------------------------------------------- */

const Audit = {
  init() {
    this.drawOverhead();
    this.drawEigen();
    this.renderTable();
    this.renderDrawers();
    const drawer = $('#drawer-report');
    const load = async () => {
      if (drawer.dataset.loaded) return;
      drawer.dataset.loaded = '1';
      try { const { markdown } = await getJSON('/api/recommendation'); $('#report-body').innerHTML = mdToHtml(markdown); } catch (e) { $('#report-body').textContent = `Could not load report: ${e.message}`; }
    };
    drawer.addEventListener('toggle', () => { if (drawer.open) load(); });
  },

  drawOverhead() {
    const pick = [
      { cfg: 'pruned_8x26', name: 'A · DSP Pruning (8×26)', fam: 'A' },
      { cfg: 'pca_d64', name: 'B · PCA d=64', fam: 'B' },
      { cfg: 'convae_d128', name: 'C · Conv-AE d=128', fam: 'C' },
      { cfg: 'umap_d32', name: 'E · UMAP', fam: 'E' },
      { cfg: 'pca_d512', name: 'B · PCA d=512', fam: 'B' },
    ].map((p) => ({ ...p, bytes: rowByConfig(p.cfg).extra_frontend_bytes_fp32 })).sort((a, b) => a.bytes - b.bytes);

    const labels = pick.map((p) => (p.bytes === 0 ? '0 B  ' : `${int(p.bytes / 1024)} KB`));
    const budget = 512;
    plot('chart-overhead', [{
      type: 'bar', orientation: 'h', y: pick.map((p) => p.name), x: pick.map((p) => p.bytes / 1024),
      marker: { color: pick.map((p) => COLORS[p.fam]) }, text: labels, textposition: 'outside', cliponaxis: false,
      textfont: { family: 'JetBrains Mono, monospace', size: 12, color: COLORS.text },
      customdata: pick.map((p) => p.bytes),
      hovertemplate: '<b>%{y}</b><br>%{customdata:,} B extra FP32 storage<extra></extra>',
    }], baseLayout({
      margin: { l: 156, r: 74, t: 40, b: 56 },
      xaxis: { title: { text: 'Extra on-device storage before classification (KB)' }, range: [0, 9400], tickformat: ',', fixedrange: true },
      yaxis: { autorange: 'reversed', gridcolor: 'rgba(0,0,0,0)', fixedrange: true, tickfont: { size: 12, color: COLORS.text } },
      shapes: [{ type: 'line', x0: budget, x1: budget, y0: 0, y1: 1, yref: 'paper', line: { color: COLORS.text3, width: 1.2, dash: 'dot' } }],
      annotations: [{
        x: budget, y: 1.04, yref: 'paper', text: 'Cortex-M4 ≈ 256–512 KB', showarrow: false,
        xanchor: 'left', yanchor: 'bottom', xshift: 6,
        bgcolor: '#FFFFFF', borderpad: 3,
        font: { size: 11, color: COLORS.text3 },
      }],
      bargap: 0.42,
    }));
  },

  drawEigen() {
    const e = DATA.eigen; const c = DATA.summary.constants;
    const yAt = (d) => e.cumulative[Math.min(e.cumulative.length - 1, Math.max(0, Math.round(d) - 1))] * 100;
    const kneeY = yAt(c.variance_knee_d); const prY = yAt(c.participation_ratio);
    plot('chart-eigen', [
      {
        type: 'scatter', mode: 'lines', x: e.component, y: e.cumulative.map((v) => v * 100), name: 'Cumulative variance',
        line: { color: COLORS.A, width: 3 }, fill: 'tozeroy', fillcolor: 'rgba(15,118,110,0.07)',
        hovertemplate: 'top %{x} components<br><b>%{y:.1f}%</b> of variance<extra></extra>',
      },
      {
        type: 'scatter', mode: 'markers', x: [c.variance_knee_d, c.participation_ratio], y: [kneeY, prY], showlegend: false,
        marker: { color: ['#FFFFFF', '#FFFFFF'], size: 10, line: { color: [COLORS.text, COLORS.A], width: 2.4 } }, hoverinfo: 'skip',
      },
    ], baseLayout({
      margin: { l: 64, r: 24, t: 20, b: 60 },
      showlegend: false,
      xaxis: { title: { text: 'Principal component index (top 512 stored)' }, range: [0, 512] },
      yaxis: { title: { text: 'Cumulative variance explained (%)' }, range: [0, 78], ticksuffix: '%' },
      shapes: [
        { type: 'line', x0: c.participation_ratio, x1: c.participation_ratio, y0: 0, y1: 1, yref: 'paper', line: { color: COLORS.A, width: 1.4, dash: 'dash' } },
        { type: 'line', x0: c.variance_knee_d, x1: c.variance_knee_d, y0: 0, y1: 1, yref: 'paper', line: { color: COLORS.text3, width: 1.2, dash: 'dot' } },
      ],
      annotations: [
        { x: c.variance_knee_d, y: kneeY, text: `<b>50% variance knee</b><br>d = ${c.variance_knee_d}`, ax: -64, ay: 52, showarrow: true, arrowwidth: 1, arrowcolor: COLORS.text3, font: { size: 11.5, color: COLORS.text }, align: 'right', bgcolor: 'rgba(255,255,255,0.92)', borderpad: 4 },
        { x: c.participation_ratio, y: prY, text: `<b>Participation ratio</b><br>PR = ${fixed(c.participation_ratio, 2)} ≈ elbow d = ${c.elbow_d}`, ax: 88, ay: 62, showarrow: true, arrowwidth: 1, arrowcolor: COLORS.A, font: { size: 11.5, color: COLORS.A }, align: 'left', bgcolor: 'rgba(255,255,255,0.92)', borderpad: 4 },
      ],
    }));
  },

  renderTable() {
    const rows = DATA.summary.table;
    const cols = ['Representation', 'Shape', 'Elements d', 'FP32', 'INT8 / PCM', 'vs. Full MFCC', 'vs. PCM', 'Test PR-AUC', 'TPR @ 1% FAR'];
    const mult = (v) => (v >= 100 ? `${nf.format(Math.round(v * 100) / 100)}×` : `${fixed(v, 2)}×`);
    const dash = h('span', { class: 'muted' }, '—');
    const tr = (r) => h('tr', { class: r.recommended ? 'rec' : '' },
      h('td', {}, r.name),
      h('td', { class: 'num' }, r.shape),
      h('td', { class: 'num' }, int(r.dim_d)),
      h('td', { class: 'num' }, r.pcm_note ? dash.cloneNode(true) : `${int(r.bytes_fp32)} B`),
      h('td', { class: 'num' }, `${int(r.bytes_int8)} B`),
      h('td', { class: 'num' }, mult(r.vs_mfcc)),
      h('td', { class: 'num' }, r.vs_pcm === 1 ? 'reference' : mult(r.vs_pcm)),
      h('td', { class: 'num' }, r.test_pr_auc === null ? dash.cloneNode(true) : fixed(r.test_pr_auc, 4)),
      h('td', { class: 'num' }, r.tpr === null ? dash.cloneNode(true) : pct(r.tpr, 2)));
    $('#rec-table').replaceChildren(h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, cols.map((c) => h('th', {}, c)))),
      h('tbody', {}, rows.map(tr))));
  },

  renderDrawers() {
    const a = DATA.summary.audit;
    $('#drawer-leak').replaceChildren(
      h('p', {}, 'Every split is speaker-disjoint, so a model can never be rewarded for recognising a voice it has already heard.'),
      h('div', { class: 'stat-trio' },
        ...[['Train speakers', a.speakers.train], ['Validation speakers', a.speakers.val], ['Test speakers', a.speakers.test]]
          .map(([k, v]) => h('div', { class: 'mini' }, h('span', { class: 'k' }, k), h('span', { class: 'v' }, int(v))))),
      h('div', { class: 'zero-line' }, h('span', { class: 'num' }, `${a.overlap}`), h('span', {}, `speaker overlap across all ${int(a.total_clips)} clips`)),
      h('ul', {},
        h('li', {}, 'The feature standardiser (scaler_full_mfcc.npz) is fitted on the training split only.'),
        h('li', {}, 'Decision thresholds are calibrated on the validation split at 1.0% FAR, then frozen and applied unchanged to test.'),
        h('li', {}, 'Stress-test noise is synthesised at a calibrated SNR (a deterministic seed per clip in this app), so no noise recording can be shared between splits.')));

    $('#drawer-forensic').replaceChildren(
      h('p', {}, h('strong', {}, 'What was found. '), 'During Phase 4, the Family C (Conv2D autoencoder) encoding pass iterated its DataLoader with ', h('code', {}, 'shuffle=True'), '. Latent codes therefore came out in a different order from the labels, word tags and sample indices they were later joined with.'),
      h('p', {}, h('strong', {}, 'Why it matters. '), 'A permuted join silently decouples each latent vector from its label. Every label-dependent metric (wake PR-AUC, silhouette, cluster purity) would have been computed on misaligned rows and read as near-chance without raising any error.'),
      h('p', {}, h('strong', {}, 'The fix. '), 'Latents are now extracted with an order-preserving loader (', h('code', {}, 'shuffle=False'), ') so row i of the latent matrix always corresponds to row i of the label vector. All Family C figures shown in this app come from the corrected pipeline.'));
  },
};
initializers.audit = () => Audit.init();

/* ---- 7b. Minimal markdown + TeX-lite renderer (no dependencies) ---------- */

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
  const isSpecial = (l, i) => /^#{1,6}\s/.test(l) || /^---+\s*$/.test(l) || isListItem(l) || /^\s*\$\$/.test(l) || isTableStart(i);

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

    // paragraph (lines ending in two spaces keep a hard break)
    const para = [];
    while (i < lines.length && lines[i].trim() && !isSpecial(lines[i], i)) {
      para.push(inline(lines[i].replace(/\s+$/, '')) + (/ {2,}$/.test(lines[i]) ? '<br>' : ' '));
      i++;
    }
    if (para.length) out.push(`<p>${para.join('').trim()}</p>`); else i++;
  }
  return out.join('\n');
}

/* -------------------------------------------------------------------------
   8. Boot
   ------------------------------------------------------------------------- */

async function boot() {
  setupTabs();
  try {
    const [summary, results, snr, eigen, catalog, samples, thresholds] = await Promise.all([
      getJSON('/api/summary'), getJSON('/api/results'), getJSON('/api/snr'), getJSON('/api/eigenspectrum'),
      getJSON('/api/representations'), getJSON('/api/samples'), getJSON('/api/thresholds'),
    ]);
    Object.assign(DATA, { summary, results, snr, eigen, catalog, samples, thresholds });
  } catch (err) {
    console.error(err);
    $('#main').replaceChildren(h('div', { class: 'card boot-error' },
      h('h3', {}, 'The data service did not respond'),
      h('p', { class: 'cap', style: { margin: '8px 0 14px' } }, 'Start the server from the project root with:'),
      h('pre', { class: 'mono', style: { margin: '0 0 14px', whiteSpace: 'pre-wrap' } }, 'uvicorn app.main:app --host 0.0.0.0 --port 8000'),
      h('div', { class: 'banner error' }, String(err.message || err))));
    return;
  }
  const start = location.hash.slice(1);
  activateTab(TAB_ORDER.includes(start) ? start : 'structure', { updateHash: false });
}

boot();
