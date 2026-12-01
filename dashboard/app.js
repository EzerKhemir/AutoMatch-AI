'use strict';

/* ------------------------------------------------------------------ *
 * AutoMatch — local dashboard
 * Reads the published artefacts and reproduces the deterministic
 * recommendation ranking in the browser. No model is retrained.
 * ------------------------------------------------------------------ */

const PATHS = {
  results: '/reports/results/mission003_20261129T195903294550Z/results.json',
  mlp: '/reports/results/mlp_metrics.json',
  demo: '/reports/results/mission005_20261129T205320449536Z/recommendation_demo.json',
  audit: '/data/audit_summary.json',
  provenance: '/data/provenance.json',
  catalogue: '/data/processed/mission003_20261129T195903294550Z_cleaned.csv',
};

const CLASS_COLORS = ['#0f766e', '#b98325', '#6f8f6a'];
const SCORE_FIELDS = ['price', 'mileage', 'year', 'mpg'];
const SCORE_LABELS = { price: 'Prix', mileage: 'Kilométrage', year: 'Année', mpg: 'MPG' };
const FEATURE_LABELS = {
  mileage: 'Kilométrage', model: 'Modèle', year: 'Année', transmission: 'Transmission',
  engineSize: 'Cylindrée', mpg: 'MPG', brand: 'Marque', tax: 'Taxe', fuelType: 'Carburant',
};
const FUEL_NAMES = {
  Petrol: 'Essence (Petrol)', Diesel: 'Diesel', Hybrid: 'Hybride (Hybrid)',
  Electric: 'Électrique (Electric)', Other: 'Autre (Other)',
};
const TRANS_NAMES = {
  Manual: 'manuelle (Manual)', Automatic: 'automatique (Automatic)',
  'Semi-Auto': 'semi-automatique (Semi-Auto)', Other: 'autre (Other)',
};
const PRIORITY_FOCUS = {
  'Économie de carburant': 'mpg', 'Faible kilométrage': 'mileage',
  'Véhicule récent': 'year', 'Budget économique': 'price', 'Équilibré': null,
};
const FUELS = new Set(['Petrol', 'Diesel', 'Hybrid', 'Electric', 'Other']);
const TRANSMISSIONS = new Set(['Manual', 'Automatic', 'Semi-Auto', 'Other']);

const METRICS = [
  ['accuracy', 'Accuracy'], ['macro_f1', 'F1 macro'],
  ['macro_precision', 'Précision'], ['macro_recall', 'Rappel'],
];
const MODEL_ORDER = ['DummyClassifier', 'RandomForestClassifier', 'MLPClassifier'];
const MODEL_LABELS = { DummyClassifier: 'Dummy', RandomForestClassifier: 'Random Forest', MLPClassifier: 'MLP' };

const VIEW_META = {
  overview: ["Vue d'ensemble", 'AutoMatch'],
  models: ['Modèles', 'Random Forest & réseau de neurones'],
  segments: ['Segments de prix', 'Classes cibles et distribution'],
  recommender: ['Recommandations', 'Annonces historiques filtrées'],
  data: ['Données', 'Provenance, nettoyage et qualité'],
};

const state = {
  results: null, mlp: null, demo: null, audit: null, provenance: null,
  catalogue: null, bounds: null,
  metric: 'macro_f1', confusionModel: 'MLPClassifier',
  catalogueLoading: false,
};

const nf = new Intl.NumberFormat('fr-FR');
const nf1 = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 2 });
const $ = (sel, root = document) => root.querySelector(sel);

/* ------------------------------- utils ---------------------------- */

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

function pct(value, digits = 1) {
  if (!Number.isFinite(value)) return '—';
  return (value * 100).toFixed(digits).replace('.', ',') + ' %';
}

function num(value) {
  return Number.isFinite(value) ? nf.format(value) : '—';
}

function setStatus(text, mode = '') {
  $('#status-text').textContent = text;
  const pill = $('#status-pill');
  pill.classList.toggle('is-ready', mode === 'ready');
  pill.classList.toggle('is-error', mode === 'error');
}

let toastTimer = null;
function showToast(message, isError = false) {
  const toast = $('#toast');
  toast.textContent = message;
  toast.classList.toggle('is-error', isError);
  toast.classList.add('is-visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('is-visible'), 5200);
}

function animateBars(root) {
  requestAnimationFrame(() => {
    root.querySelectorAll('.bar-fill[data-w]').forEach((bar) => {
      bar.style.width = bar.dataset.w + '%';
    });
  });
}

async function getJSON(path) {
  const response = await fetch(path, { cache: 'no-store' });
  if (!response.ok) throw new Error(`${path} → HTTP ${response.status}`);
  return response.json();
}

/* ----------------------------- navigation ------------------------- */

function setView(view) {
  document.querySelectorAll('.nav-item').forEach((item) => {
    item.classList.toggle('is-active', item.dataset.view === view);
  });
  document.querySelectorAll('.view').forEach((section) => {
    section.classList.toggle('is-active', section.dataset.view === view);
  });
  const meta = VIEW_META[view];
  if (meta) {
    $('#view-eyebrow').textContent = meta[0];
    $('#view-title').textContent = meta[1];
  }
  const active = document.querySelector(`.nav-item[data-view="${view}"]`);
  if (active && window.innerWidth <= 820) {
    active.scrollIntoView({ inline: 'nearest', block: 'nearest' });
  }
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function wireNavigation() {
  document.querySelectorAll('.nav-item').forEach((item) => {
    item.addEventListener('click', () => setView(item.dataset.view));
  });
  $('#refresh-btn').addEventListener('click', () => window.location.reload());
}

/* ----------------------------- overview --------------------------- */

function renderOverview() {
  const { results, mlp, audit } = state;

  const kpis = [
    { label: 'Annonces nettoyées', value: num(results.cleaning.output_rows), hint: 'sur 99 187 lignes brutes', color: 'var(--teal)' },
    { label: 'Accuracy MLP', value: pct(mlp.metrics.accuracy), hint: 'test groupé · 20 006 lignes', color: 'var(--terracotta)' },
    { label: 'F1 macro MLP', value: pct(mlp.metrics.macro_f1), hint: 'Random Forest ' + pct(results.random_forest.macro_f1), color: 'var(--sage)' },
    { label: 'Groupes de véhicules', value: num(results.split.groups_total), hint: '0 chevauchement train / test', color: 'var(--ochre)' },
    { label: 'Marque · modèle', value: num(audit.brand_model_count), hint: '9 constructeurs', color: 'var(--rose)' },
    { label: 'Variables prédictives', value: String(results.features.length), hint: 'prix exclu de la matrice', color: 'var(--teal-dark)' },
  ];

  $('#kpi-grid').innerHTML = kpis.map((kpi) => `
    <article class="kpi" style="--kpi-color:${kpi.color}">
      <p class="kpi-label">${esc(kpi.label)}</p>
      <p class="kpi-value">${kpi.value}</p>
      <p class="kpi-hint">${esc(kpi.hint)}</p>
    </article>`).join('');

  renderModelChart();
  renderClassDonut();
  renderFeatureImportance();
  renderBrandPrice($('#brand-price'));
}

function renderModelChart() {
  const { results, mlp } = state;
  const models = [
    { name: 'Dummy (baseline)', m: results.baseline, a: '#a23b4a', b: '#c46a76' },
    { name: 'Random Forest', m: results.random_forest, a: '#0f766e', b: '#6f8f6a' },
    { name: 'MLP', m: mlp.metrics, a: '#b5532f', b: '#b98325' },
  ];

  $('#metric-switch').innerHTML = METRICS.map(([key, label]) => `
    <button type="button" data-metric="${key}" class="${state.metric === key ? 'is-active' : ''}">${label}</button>
  `).join('');

  $('#model-chart').innerHTML = `<div class="bar-list">${models.map((model) => {
    const value = model.m[state.metric];
    return `<div class="bar-row">
      <span class="bar-label">${esc(model.name)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${(value * 100).toFixed(2)}" style="--bar-a:${model.a};--bar-b:${model.b}"></div></div>
      <span class="bar-value">${pct(value)}</span>
    </div>`;
  }).join('')}</div>`;
  animateBars($('#model-chart'));
}

function renderClassDonut() {
  const distribution = state.results.class_distribution.test;
  const classes = Object.keys(distribution);
  const total = classes.reduce((sum, key) => sum + distribution[key], 0);
  let cursor = 0;
  const stops = classes.map((key, index) => {
    const start = (cursor / total) * 360;
    cursor += distribution[key];
    const end = (cursor / total) * 360;
    return `${CLASS_COLORS[index % CLASS_COLORS.length]} ${start.toFixed(2)}deg ${end.toFixed(2)}deg`;
  }).join(', ');

  $('#class-donut').innerHTML = `
    <div class="donut-wrap">
      <div class="donut" style="background:conic-gradient(${stops})">
        <div class="donut-center"><strong>${num(total)}</strong><span>annonces test</span></div>
      </div>
      <div class="donut-legend">
        ${classes.map((key, index) => `
          <div class="legend-item">
            <span class="legend-swatch" style="background:${CLASS_COLORS[index % CLASS_COLORS.length]}"></span>
            <span class="legend-name">${esc(key)}</span>
            <span class="legend-val">${num(distribution[key])}</span>
            <span class="legend-pct">${pct(distribution[key] / total)}</span>
          </div>`).join('')}
      </div>
    </div>`;
}

function renderFeatureImportance() {
  const importance = state.results.feature_importance_aggregated;
  const entries = Object.entries(importance).sort((a, b) => b[1] - a[1]);
  const max = entries.length ? entries[0][1] : 1;
  $('#feature-importance').innerHTML = `<div class="bar-list">${entries.map(([key, value], index) => `
    <div class="bar-row">
      <span class="bar-label">${esc(FEATURE_LABELS[key] || key)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${(value / max * 100).toFixed(2)}" style="--bar-a:${index < 3 ? 'var(--teal)' : 'var(--ochre)'}"></div></div>
      <span class="bar-value">${pct(value)}</span>
    </div>`).join('')}</div>`;
  animateBars($('#feature-importance'));
}

function renderBrandPrice(target) {
  const prices = state.audit.brand_median_prices;
  const entries = Object.entries(prices).sort((a, b) => b[1] - a[1]);
  const max = entries.length ? entries[0][1] : 1;
  target.innerHTML = `<div class="bar-list">${entries.map(([brand, value]) => `
    <div class="bar-row">
      <span class="bar-label">${esc(brand)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${(value / max * 100).toFixed(2)}" style="--bar-a:var(--terracotta)"></div></div>
      <span class="bar-value">${num(value)}</span>
    </div>`).join('')}</div>`;
  animateBars(target);
}

/* ------------------------------ models ---------------------------- */

function renderModels() {
  renderMetricsTable();
  renderModelSwitch();
  renderConfusion();
  renderLossChart();
  renderClassReport();
  renderHyperparameters();
}

function renderMetricsTable() {
  const comparison = state.mlp.comparison;
  const columns = [
    ['accuracy', 'Accuracy'], ['macro_precision', 'Précision macro'],
    ['macro_recall', 'Rappel macro'], ['macro_f1', 'F1 macro'],
  ];
  const rows = MODEL_ORDER.map((key) => {
    const metrics = comparison[key];
    const best = key === 'MLPClassifier' ? ' row-best' : '';
    return `<tr class="${best.trim()}">
      <td><strong>${esc(MODEL_LABELS[key])}</strong>${key === 'MLPClassifier' ? ' <span class="mini-tag">best F1</span>' : ''}</td>
      ${columns.map(([field]) => `<td class="num">${pct(metrics[field])}</td>`).join('')}
    </tr>`;
  }).join('');

  $('#metrics-table').innerHTML = `
    <table class="data">
      <thead><tr><th>Modèle</th>${columns.map(([, label]) => `<th class="num">${label}</th>`).join('')}</tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderModelSwitch() {
  $('#model-switch').innerHTML = MODEL_ORDER.map((key) => `
    <button type="button" data-model="${key}" class="${state.confusionModel === key ? 'is-active' : ''}">${MODEL_LABELS[key]}</button>
  `).join('');
}

function renderConfusion() {
  const metrics = state.mlp.comparison[state.confusionModel];
  const order = metrics.class_order;
  const matrix = metrics.confusion_matrix;
  const max = Math.max(...matrix.flat());

  let html = '<div class="confusion">';
  html += '<div class="cm-corner">réel ↓<br>prédit →</div>';
  order.forEach((name) => { html += `<div class="cm-head">${esc(name)}</div>`; });
  matrix.forEach((row, i) => {
    html += `<div class="cm-rowhead">${esc(order[i])}</div>`;
    const rowTotal = row.reduce((a, b) => a + b, 0) || 1;
    row.forEach((value, j) => {
      const intensity = max ? value / max : 0;
      const alpha = (0.05 + intensity * 0.32).toFixed(3);
      html += `<div class="cm-cell ${i === j ? 'is-diagonal' : ''}" style="background:rgba(15,118,110,${alpha})">
        <strong>${num(value)}</strong><span>${pct(value / rowTotal)}</span>
      </div>`;
    });
  });
  html += '</div>';
  html += `<div class="cm-legend"><span>0</span><span class="cm-gradient"></span><span>${num(max)}</span><span>· ${esc(MODEL_LABELS[state.confusionModel])}</span></div>`;
  $('#confusion-matrix').innerHTML = html;
}

function renderLossChart() {
  const history = state.mlp.training.history;
  const losses = history.map((point) => point.loss);
  const epochs = history.map((point) => point.epoch);
  const min = Math.min(...losses);
  const max = Math.max(...losses);
  const span = max - min || 1;
  const W = 620, H = 240;
  const pad = { l: 46, r: 16, t: 18, b: 30 };
  const x = (i) => pad.l + (i / (history.length - 1)) * (W - pad.l - pad.r);
  const y = (value) => pad.t + (1 - (value - min) / span) * (H - pad.t - pad.b);

  const points = losses.map((value, i) => `${x(i).toFixed(1)},${y(value).toFixed(1)}`).join(' ');
  const area = `M ${x(0).toFixed(1)},${(H - pad.b).toFixed(1)} L ${points.split(' ').join(' L ')} L ${x(losses.length - 1).toFixed(1)},${(H - pad.b).toFixed(1)} Z`;
  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((ratio) => {
    const gy = pad.t + ratio * (H - pad.t - pad.b);
    const label = (max - ratio * span).toFixed(2);
    return `<line class="grid-line" x1="${pad.l}" y1="${gy.toFixed(1)}" x2="${W - pad.r}" y2="${gy.toFixed(1)}"/>
            <text class="axis-label" x="${pad.l - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end">${label}</text>`;
  }).join('');

  $('#loss-chart').innerHTML = `
    <div class="line-chart">
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Perte d'entraînement du MLP par époque">
        <defs>
          <linearGradient id="lossGradient" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#0f766e" stop-opacity="0.45"/>
            <stop offset="100%" stop-color="#0f766e" stop-opacity="0"/>
          </linearGradient>
        </defs>
        ${gridLines}
        <path class="loss-area" d="${area}"/>
        <polyline class="loss-line" points="${points}"/>
        <circle class="loss-dot" cx="${x(0).toFixed(1)}" cy="${y(losses[0]).toFixed(1)}" r="4"/>
        <circle class="loss-dot loss-dot-end" cx="${x(losses.length - 1).toFixed(1)}" cy="${y(losses[losses.length - 1]).toFixed(1)}" r="4.5"/>
        <text class="axis-label" x="${pad.l}" y="${H - 8}" text-anchor="start">époque ${epochs[0]}</text>
        <text class="axis-label" x="${W - pad.r}" y="${H - 8}" text-anchor="end">époque ${epochs[epochs.length - 1]}</text>
      </svg>
    </div>`;
  $('#loss-sub').textContent = `${history.length} époques · perte finale ${losses[losses.length - 1].toFixed(4)}`;
}

function renderClassReport() {
  const metrics = state.mlp.comparison[state.confusionModel];
  const report = metrics.classification_report;
  const classes = metrics.class_order;
  let rows = classes.map((name) => {
    const entry = report[name];
    return `<tr>
      <td><strong>${esc(name)}</strong></td>
      <td class="num">${pct(entry.precision)}</td>
      <td class="num">${pct(entry.recall)}</td>
      <td class="num">${pct(entry['f1-score'])}</td>
      <td class="num">${num(entry.support)}</td>
    </tr>`;
  }).join('');
  const macro = report['macro avg'];
  rows += `<tr class="row-best">
    <td><strong>Macro moyenne</strong></td>
    <td class="num">${pct(macro.precision)}</td>
    <td class="num">${pct(macro.recall)}</td>
    <td class="num">${pct(macro['f1-score'])}</td>
    <td class="num">${num(macro.support)}</td>
  </tr>`;

  $('#class-report').innerHTML = `
    <table class="data">
      <thead><tr><th>Classe</th><th class="num">Précision</th><th class="num">Rappel</th><th class="num">F1</th><th class="num">Support</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  $('#class-report-sub').textContent = MODEL_LABELS[state.confusionModel];
}

function renderHyperparameters() {
  const rf = state.results.selected_model_parameters;
  const mlp = state.mlp.mlp_parameters;
  const epochs = state.mlp.training.epochs_executed;
  const rows = [
    ['Random Forest', [
      ['Arbres', rf.n_estimators], ['Profondeur max', rf.max_depth],
      ['Feuille min.', rf.min_samples_leaf], ['Critère', rf.criterion], ['Seed', rf.random_state],
    ]],
    ['Réseau de neurones (MLP)', [
      ['Couches cachées', mlp.hidden_layer_sizes.join(' → ')], ['Activation', mlp.activation],
      ['Solveur', mlp.solver], ['Alpha', mlp.alpha], ['Batch', mlp.batch_size],
      ['Learning rate', mlp.learning_rate_init], ['Époques', epochs],
    ]],
  ];

  $('#hyperparams').innerHTML = rows.map(([title, items]) => `
    <div class="hp-group">
      <p class="hp-title">${esc(title)}</p>
      <dl class="kv">${items.map(([key, value]) => `<dt>${esc(key)}</dt><dd>${esc(value)}</dd>`).join('')}</dl>
    </div>`).join('');
}

/* ----------------------------- segments --------------------------- */

function renderSegments() {
  const { results } = state;
  const thresholds = results.split.thresholds_gbp;
  const train = results.class_distribution.train;
  const test = results.class_distribution.test;
  const classes = Object.keys(train);
  const colors = ['var(--teal)', 'var(--ochre)', 'var(--sage)'];
  const ranges = [
    `≤ ${num(thresholds[0])} GBP`,
    `${num(thresholds[0])} < prix ≤ ${num(thresholds[1])} GBP`,
    `> ${num(thresholds[1])} GBP`,
  ];

  $('#threshold-cards').innerHTML = classes.map((name, index) => {
    const total = (train[name] || 0) + (test[name] || 0);
    return `<article class="threshold-card" style="--t-color:${colors[index % colors.length]}">
      <span class="t-index">${index + 1}</span>
      <h3>${esc(name)}</h3>
      <p class="t-range">${ranges[index] || ''}</p>
      <p class="t-count">${num(total)}</p>
      <p class="t-count-label">annonces au total</p>
    </article>`;
  }).join('');

  const maxCount = Math.max(...classes.flatMap((name) => [train[name] || 0, test[name] || 0]));
  const bars = classes.flatMap((name) => ([
    { label: `${name} · entraînement`, value: train[name] || 0, a: 'var(--teal)' },
    { label: `${name} · test`, value: test[name] || 0, a: 'var(--terracotta)' },
  ]));
  $('#class-bars').innerHTML = `<div class="bar-list">${bars.map((bar) => `
    <div class="bar-row">
      <span class="bar-label">${esc(bar.label)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${(bar.value / maxCount * 100).toFixed(2)}" style="--bar-a:${bar.a};--bar-b:${bar.b}"></div></div>
      <span class="bar-value">${num(bar.value)}</span>
    </div>`).join('')}</div>`;
  animateBars($('#class-bars'));

  renderBrandPrice($('#brand-price-segments'));
  renderPriceHistogram();
}

function renderPriceHistogram() {
  const target = $('#price-histogram');
  if (!target) return;
  if (!state.catalogue) {
    target.innerHTML = '<div class="skeleton" style="height:190px"></div>';
    return;
  }

  const bins = 25;
  const edge = 62500;
  const width = edge / bins;
  const counts = new Array(bins).fill(0);
  for (const row of state.catalogue) {
    if (!Number.isFinite(row.price) || row.price <= 0) continue;
    const index = Math.min(bins - 1, Math.floor(row.price / width));
    counts[index] += 1;
  }
  const max = Math.max(...counts) || 1;
  const bars = counts.map((count, index) => {
    const from = Math.round(index * width);
    const to = Math.round((index + 1) * width);
    const label = index === bins - 1 ? `${num(from)} GBP et plus` : `${num(from)} – ${num(to)} GBP`;
    return `<div class="hist-bar" style="height:${Math.max(2, (count / max) * 100).toFixed(2)}%" title="${label} : ${num(count)} annonces"></div>`;
  }).join('');

  target.innerHTML = `
    <div class="hist">${bars}</div>
    <div class="hist-axis"><span>0</span><span>15 k</span><span>30 k</span><span>45 k</span><span>62 k+</span></div>`;
}

/* ------------------------------- data ----------------------------- */

function renderData() {
  const { provenance, results, audit } = state;

  $('#provenance').innerHTML = `
    <dl class="kv">
      <dt>Source</dt><dd><a href="${esc(provenance.source)}" target="_blank" rel="noopener">Kaggle · 100 000 UK Used Cars</a></dd>
      <dt>Licence</dt><dd><span class="badge badge-teal">${esc(provenance.license)}</span></dd>
      <dt>Version</dt><dd>v${esc(provenance.version)} · mise à jour 2020-07-04</dd>
      <dt>Téléchargé</dt><dd>${esc(provenance.download_date_local)}</dd>
      <dt>Archive</dt><dd>${num(provenance.archive_bytes)} octets</dd>
      <dt>SHA-256</dt><dd class="mono">${esc(provenance.archive_sha256)}</dd>
    </dl>
    <p class="card-sub" style="margin-top:16px">Transformations : ${esc((provenance.transformations || []).join(' · '))}</p>`;

  const cleaning = results.cleaning;
  const removed = cleaning.input_rows - cleaning.output_rows;
  const ops = cleaning.operations.map((op) => `
    <tr><td>${esc(op.rule)}</td><td class="num">${num(op.rows)}</td></tr>`).join('');

  $('#cleaning').innerHTML = `
    <div class="flow">
      <div class="flow-node"><strong>${num(cleaning.input_rows)}</strong><span>lignes brutes</span></div>
      <span class="flow-arrow">→</span>
      <div class="flow-node"><strong>${num(cleaning.output_rows)}</strong><span>lignes nettoyées</span></div>
      <span class="flow-arrow">−</span>
      <div class="flow-node"><strong>${num(removed)}</strong><span>lignes retirées</span></div>
    </div>
    <div class="table-wrap"><table class="data">
      <thead><tr><th>Règle</th><th class="num">Lignes</th></tr></thead>
      <tbody>${ops}</tbody>
    </table></div>`;

  const descriptive = audit.descriptive;
  const keys = ['price', 'year', 'mileage', 'engineSize', 'mpg', 'tax'];
  const format = (key, value) => {
    if (key === 'year') return nf.format(value);
    if (key === 'engineSize') return nf2.format(value);
    return nf1.format(value);
  };
  const descRows = keys.map((key) => {
    const stat = descriptive[key];
    return `<tr>
      <td><strong>${esc(key === 'engineSize' ? 'engineSize (L)' : key)}</strong></td>
      <td class="num">${format(key, stat.min)}</td>
      <td class="num">${format(key, stat['25%'])}</td>
      <td class="num">${format(key, stat['50%'])}</td>
      <td class="num">${format(key, stat['75%'])}</td>
      <td class="num">${format(key, stat.max)}</td>
      <td class="num">${format(key, stat.mean)}</td>
    </tr>`;
  }).join('');

  $('#descriptive').innerHTML = `
    <table class="data">
      <thead><tr><th>Variable</th><th class="num">Min</th><th class="num">Q1</th><th class="num">Médiane</th><th class="num">Q3</th><th class="num">Max</th><th class="num">Moyenne</th></tr></thead>
      <tbody>${descRows}</tbody>
    </table>`;

  const brands = Object.entries(audit.brands).sort((a, b) => b[1] - a[1]);
  const maxBrand = brands.length ? brands[0][1] : 1;
  $('#brand-counts').innerHTML = `<div class="bar-list">${brands.map(([brand, count]) => `
    <div class="bar-row">
      <span class="bar-label">${esc(brand)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${(count / maxBrand * 100).toFixed(2)}" style="--bar-a:var(--teal)"></div></div>
      <span class="bar-value">${num(count)}</span>
    </div>`).join('')}</div>`;
  animateBars($('#brand-counts'));

  const flagLabels = {
    price_nonpositive: 'Prix ≤ 0', year_outside_1886_2020: 'Année hors 1886–2020',
    mileage_negative: 'Kilométrage négatif', engineSize_nonpositive: 'Cylindrée ≤ 0',
    mpg_nonpositive: 'MPG ≤ 0', tax_negative: 'Taxe négative',
  };
  const flags = Object.entries(audit.invalid_flags).map(([key, value]) => `
    <div class="quality-item ${value > 0 ? 'is-flag' : ''}"><span>${esc(flagLabels[key] || key)}</span><strong>${num(value)}</strong></div>`).join('');
  const missingTotal = Object.values(audit.missing).reduce((sum, value) => sum + value, 0);
  const extras = `
    <div class="quality-item"><span>Doublons exacts en excès</span><strong>${num(audit.exact_duplicate_excess)}</strong></div>
    <div class="quality-item"><span>Valeurs manquantes (fusion brute)</span><strong>${num(missingTotal)}</strong></div>
    <div class="quality-item"><span>Colonnes</span><strong>${num(audit.columns.length)}</strong></div>
    <div class="quality-item"><span>Combinaisons marque · modèle</span><strong>${num(audit.brand_model_count)}</strong></div>`;
  $('#data-quality').innerHTML = `<div class="quality-grid">${flags}${extras}</div>`;
}

/* --------------------------- recommendation ----------------------- */

function parseCSV(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (inQuotes) {
      if (char === '"') {
        if (text[i + 1] === '"') { field += '"'; i += 1; }
        else inQuotes = false;
      } else field += char;
    } else if (char === '"') inQuotes = true;
    else if (char === ',') { row.push(field); field = ''; }
    else if (char === '\n') { row.push(field); field = ''; rows.push(row); row = []; }
    else if (char === '\r') { /* ignore CR */ }
    else field += char;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  return rows;
}

function toNumber(value) {
  if (value === '' || value == null) return NaN;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : NaN;
}

function buildCatalogue(rows) {
  if (!rows.length) return [];
  const header = rows[0];
  const index = Object.fromEntries(header.map((name, position) => [name, position]));
  const data = [];
  for (let i = 1; i < rows.length; i += 1) {
    const cells = rows[i];
    if (!cells || cells.length < header.length) continue;
    data.push({
      model: cells[index.model],
      year: toNumber(cells[index.year]),
      price: toNumber(cells[index.price]),
      transmission: cells[index.transmission],
      mileage: toNumber(cells[index.mileage]),
      fuelType: cells[index.fuelType],
      tax: toNumber(cells[index.tax]),
      mpg: toNumber(cells[index.mpg]),
      engineSize: toNumber(cells[index.engineSize]),
      brand: cells[index.brand],
      source_file: cells[index.source_file],
      source_row: toNumber(cells[index.source_row]),
    });
  }
  return data;
}

function computeBounds(data) {
  const bounds = {
    price: [Infinity, -Infinity], mileage: [Infinity, -Infinity],
    year: [Infinity, -Infinity], mpg: [Infinity, -Infinity],
  };
  const extend = (pair, value) => {
    if (value < pair[0]) pair[0] = value;
    if (value > pair[1]) pair[1] = value;
  };
  for (const row of data) {
    if (Number.isFinite(row.price) && row.price > 0) extend(bounds.price, row.price);
    if (Number.isFinite(row.mileage) && row.mileage >= 0) extend(bounds.mileage, row.mileage);
    if (Number.isFinite(row.year) && row.year >= 1886 && row.year <= 2020 && Number.isInteger(row.year)) extend(bounds.year, row.year);
    if ((row.fuelType === 'Petrol' || row.fuelType === 'Diesel') && row.mpg >= 5 && row.mpg <= 200) extend(bounds.mpg, row.mpg);
  }
  for (const key of Object.keys(bounds)) {
    if (!Number.isFinite(bounds[key][0])) bounds[key] = null;
  }
  return bounds;
}

function weightsFor(priority) {
  const focus = PRIORITY_FOCUS[priority];
  const weights = {};
  for (const field of SCORE_FIELDS) {
    weights[field] = focus == null ? 0.25 : (field === focus ? 0.7 : 0.1);
  }
  return weights;
}

function baseValid(row) {
  return Number.isFinite(row.price) && row.price > 0
    && !!row.brand && !!row.model && !!row.fuelType && !!row.transmission && !!row.source_file
    && Number.isFinite(row.source_row) && row.source_row >= 2 && Number.isInteger(row.source_row)
    && FUELS.has(row.fuelType) && TRANSMISSIONS.has(row.transmission);
}

function scoredValues(row) {
  return {
    price: (Number.isFinite(row.price) && row.price > 0) ? row.price : NaN,
    mileage: (Number.isFinite(row.mileage) && row.mileage >= 0) ? row.mileage : NaN,
    year: (Number.isFinite(row.year) && row.year >= 1886 && row.year <= 2020 && Number.isInteger(row.year)) ? row.year : NaN,
    mpg: ((row.fuelType === 'Petrol' || row.fuelType === 'Diesel') && row.mpg >= 5 && row.mpg <= 200) ? row.mpg : NaN,
  };
}

function compareNumber(a, b, direction) {
  const aValid = Number.isFinite(a);
  const bValid = Number.isFinite(b);
  if (!aValid && !bValid) return 0;
  if (!aValid) return 1;
  if (!bValid) return -1;
  return direction * (a - b);
}

function compareText(a, b) {
  if (a === b) return 0;
  return a < b ? -1 : 1;
}

function compareRanked(a, b) {
  let result = b.match - a.match;
  if (result) return result;
  result = b.known - a.known;
  if (result) return result;
  result = compareNumber(a.row.price, b.row.price, 1);
  if (result) return result;
  result = compareNumber(a.row.mileage, b.row.mileage, 1);
  if (result) return result;
  result = compareNumber(a.row.year, b.row.year, -1);
  if (result) return result;
  result = compareText(a.row.brand, b.row.brand);
  if (result) return result;
  result = compareText(a.row.model, b.row.model);
  if (result) return result;
  result = compareText(a.row.fuelType, b.row.fuelType);
  if (result) return result;
  result = compareText(a.row.transmission, b.row.transmission);
  if (result) return result;
  result = compareText(a.row.source_file, b.row.source_file);
  if (result) return result;
  return compareNumber(a.row.source_row, b.row.source_row, 1);
}

function groupKey(row) {
  return JSON.stringify([row.brand, row.model, row.year, row.fuelType, row.transmission]);
}

function modelKey(row) {
  return row.brand + '\u0000' + row.model;
}

function dedupeByModel(list) {
  const seen = new Set();
  const output = [];
  for (const entry of list) {
    const key = modelKey(entry.row);
    if (seen.has(key)) continue;
    seen.add(key);
    output.push(entry);
  }
  return output;
}

function buildWarnings(row, values) {
  const warnings = [];
  if (!Number.isFinite(values.mpg)) {
    const reason = !Number.isFinite(row.mpg)
      ? 'MPG absent'
      : 'MPG non comparable ou suspect pour ce carburant selon la règle de prudence';
    warnings.push(reason + ' : contribution neutre de 0,5, sans consommation inventée.');
  }
  if (!Number.isFinite(values.mileage)) warnings.push('Kilométrage absent ou suspect : contribution neutre de 0,5.');
  if (!Number.isFinite(values.year)) warnings.push('Année absente ou suspecte : contribution neutre de 0,5.');
  if (!Number.isFinite(row.engineSize)) warnings.push('Cylindrée inconnue ; aucune valeur imputée affichée comme une mesure réelle.');
  return warnings;
}

function buildExplanation(record, preferences, diversify) {
  const parts = [`${record.brand} ${record.model} : prix affiché ${record.price} GBP`];
  if (preferences.max_budget_gbp != null) parts.push(`respecte le budget maximal de ${preferences.max_budget_gbp} GBP`);
  parts.push('carburant ' + (FUEL_NAMES[record.fuelType] || record.fuelType) + (preferences.fuel_type ? ' demandé' : ''));
  parts.push('transmission ' + (TRANS_NAMES[record.transmission] || record.transmission) + (preferences.transmission ? ' demandée' : ''));
  if (preferences.min_year != null) parts.push(`année ${record.year} ≥ minimum ${preferences.min_year}`);
  if (preferences.max_mileage != null) parts.push(`kilométrage ${record.mileage} ≤ plafond ${preferences.max_mileage} miles présumés`);
  parts.push(`priorité « ${preferences.priority} », score pondéré ${record.match_score.toFixed(4)}/100`);
  parts.push('composantes normalisées : ' + SCORE_FIELDS.map((field) => {
    const component = record.score_components[field];
    return `${field}=${component.normalized_score.toFixed(4)} (poids ${component.weight})`;
  }).join(', '));
  if (diversify && record.similar_listing_count > 1) {
    parts.push(`meilleure annonce du groupe parmi ${record.similar_listing_count} annonces éligibles ; alternatives accessibles sans regroupement`);
  }
  if (diversify && record.model_listing_count > 1) {
    parts.push(`une seule annonce par marque–modèle retenue pour diversifier ; ${record.model_listing_count} variantes éligibles de ce modèle accessibles sans regroupement`);
  }
  parts.push(...record.warnings);
  parts.push(`source traçable ${record.listing_id} ; annonce historique, disponibilité actuelle inconnue`);
  return parts.join(' ; ') + '.';
}

function computeRecommendations(preferences, topN, diversify) {
  const weights = weightsFor(preferences.priority);
  const eligible = [];

  for (const row of state.catalogue) {
    if (!baseValid(row)) continue;
    if (preferences.max_budget_gbp != null && !(Number.isFinite(row.price) && row.price <= preferences.max_budget_gbp)) continue;
    if (preferences.fuel_type && row.fuelType !== preferences.fuel_type) continue;
    if (preferences.transmission && row.transmission !== preferences.transmission) continue;
    if (preferences.min_year != null && !(Number.isFinite(row.year) && row.year >= preferences.min_year)) continue;
    if (preferences.max_mileage != null && !(Number.isFinite(row.mileage) && row.mileage <= preferences.max_mileage)) continue;

    const values = scoredValues(row);
    const components = {};
    let match = 0;
    let known = 0;
    for (const field of SCORE_FIELDS) {
      const bound = state.bounds[field];
      let score;
      if (!bound || bound[0] === bound[1]) score = 0.5;
      else {
        score = (values[field] - bound[0]) / (bound[1] - bound[0]);
        if (field === 'price' || field === 'mileage') score = 1 - score;
        score = Math.max(0, Math.min(1, score));
        if (!Number.isFinite(score)) score = 0.5;
      }
      components[field] = score;
      match += 100 * weights[field] * score;
      known += weights[field] * (Number.isFinite(values[field]) ? 1 : 0);
    }
    eligible.push({ row, values, components, match, known });
  }

  eligible.sort(compareRanked);

  const groupCounts = new Map();
  const modelCounts = new Map();
  for (const entry of eligible) {
    const gk = groupKey(entry.row);
    const mk = modelKey(entry.row);
    groupCounts.set(gk, (groupCounts.get(gk) || 0) + 1);
    modelCounts.set(mk, (modelCounts.get(mk) || 0) + 1);
  }

  const seenGroups = new Set();
  const representativesByGroup = [];
  for (const entry of eligible) {
    const gk = groupKey(entry.row);
    if (seenGroups.has(gk)) continue;
    seenGroups.add(gk);
    representativesByGroup.push(entry);
  }
  const representatives = diversify ? dedupeByModel(representativesByGroup) : eligible;
  const chosen = representatives.slice(0, topN);

  const recommendations = chosen.map((entry) => {
    const { row, values, components, match, known } = entry;
    const warnings = buildWarnings(row, values);
    const record = {
      brand: row.brand, model: row.model,
      year: Number.isFinite(row.year) ? row.year : null,
      mileage: Number.isFinite(row.mileage) ? row.mileage : null,
      fuelType: row.fuelType, transmission: row.transmission,
      engineSize: Number.isFinite(row.engineSize) ? row.engineSize : null,
      mpg: Number.isFinite(row.mpg) ? row.mpg : null,
      tax: Number.isFinite(row.tax) ? row.tax : null,
      price: row.price, source_file: row.source_file, source_row: row.source_row,
      listing_id: `${row.source_file}:${row.source_row}`,
      match_score: match,
      known_weight: known,
      score_components: {},
      similar_listing_count: groupCounts.get(groupKey(row)) || 1,
      model_listing_count: modelCounts.get(modelKey(row)) || 1,
      warnings,
    };
    for (const field of SCORE_FIELDS) {
      record.score_components[field] = {
        normalized_score: components[field],
        weight: weights[field],
        available_for_scoring: Number.isFinite(values[field]),
      };
    }
    record.explanation_fr = buildExplanation(record, preferences, diversify);
    return record;
  });

  return {
    preferences,
    eligible_listings: eligible.length,
    eligible_groups: groupCounts.size,
    collapsed_listings: eligible.length - representatives.length,
    available_distinct_models: modelCounts.size,
    weights,
    message_fr: recommendations.length
      ? 'Annonces historiques britanniques, pas des offres disponibles aujourd’hui.'
      : 'Aucun véhicule ne satisfait toutes les contraintes ; aucun filtre n’a été relâché.',
    recommendations,
  };
}

/* ------------------------- recommendation UI ---------------------- */

function describePreferences(preferences) {
  const parts = [];
  if (preferences.max_budget_gbp != null) parts.push(`≤ ${num(preferences.max_budget_gbp)} GBP`);
  if (preferences.fuel_type) parts.push(FUEL_NAMES[preferences.fuel_type] || preferences.fuel_type);
  if (preferences.transmission) parts.push(TRANS_NAMES[preferences.transmission] || preferences.transmission);
  if (preferences.min_year != null) parts.push(`dès ${preferences.min_year}`);
  if (preferences.max_mileage != null) parts.push(`≤ ${num(preferences.max_mileage)} miles`);
  return parts.join(' · ');
}

function renderDemoProfiles() {
  const profiles = state.demo?.profiles || [];
  $('#demo-profiles').innerHTML = profiles.map((profile, index) => `
    <button type="button" class="demo-profile" data-profile="${index}">
      <strong>${esc(profile.name)}</strong>
      <span>${esc(describePreferences(profile.result.preferences))}</span>
    </button>`).join('');
}

function fillForm(preferences) {
  $('#f-budget').value = preferences.max_budget_gbp ?? '';
  $('#f-fuel').value = preferences.fuel_type ?? 'Petrol';
  $('#f-transmission').value = preferences.transmission ?? 'Manual';
  $('#f-year').value = preferences.min_year ?? '';
  $('#f-mileage').value = preferences.max_mileage ?? '';
  $('#f-priority').value = preferences.priority ?? 'Équilibré';
}

function readForm() {
  const toNullable = (value) => {
    if (value === '' || value == null) return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  };
  const top = Math.max(1, Math.min(20, Math.floor(Number($('#f-top').value) || 5)));
  return {
    preferences: {
      max_budget_gbp: toNullable($('#f-budget').value),
      fuel_type: $('#f-fuel').value || null,
      transmission: $('#f-transmission').value || null,
      min_year: toNullable($('#f-year').value),
      max_mileage: toNullable($('#f-mileage').value),
      priority: $('#f-priority').value,
    },
    top,
    diversify: $('#f-diversity').checked,
  };
}

function samePreferences(a, b) {
  return a.max_budget_gbp === b.max_budget_gbp
    && a.fuel_type === b.fuel_type
    && a.transmission === b.transmission
    && a.min_year === b.min_year
    && a.max_mileage === b.max_mileage
    && a.priority === b.priority;
}

function demoPredictionMap(preferences) {
  if (!state.demo) return null;
  const profile = state.demo.profiles.find((item) => samePreferences(item.result.preferences, preferences));
  if (!profile) return null;
  const map = new Map();
  for (const record of profile.result.recommendations) {
    if (record.predicted_price_categories) map.set(record.listing_id, record.predicted_price_categories);
  }
  return map;
}

function setCatalogueState(loading, error) {
  state.catalogueLoading = loading;
  const submit = $('#reco-submit');
  if (submit) submit.disabled = loading;
  if (loading) {
    $('#reco-summary').innerHTML = '<div class="summary-card"><p class="summary-message">Chargement du catalogue (97 711 annonces) et calcul des bornes de normalisation…</p></div>';
    $('#reco-list').innerHTML = '<div class="skeleton" style="height:220px"></div>';
  }
  if (error) {
    $('#reco-summary').innerHTML = `<div class="summary-card"><p class="summary-message">Catalogue indisponible : ${esc(error.message)}. Les profils de démonstration officiels restent consultables ci-contre.</p></div>`;
    $('#reco-list').innerHTML = '';
  }
}

function runRecommendation(preferences, options = {}) {
  if (!state.catalogue) {
    showToast('Le catalogue est encore en cours de chargement.');
    return;
  }
  const top = options.top ?? 5;
  const diversify = options.diversify ?? true;
  try {
    const result = computeRecommendations(preferences, top, diversify);
    const predictions = demoPredictionMap(preferences);
    if (predictions) {
      for (const record of result.recommendations) {
        const predicted = predictions.get(record.listing_id);
        if (predicted) record.predicted_price_categories = predicted;
      }
    }
    renderResult(result);
  } catch (error) {
    console.error(error);
    showToast('Erreur pendant la recommandation : ' + error.message, true);
  }
}

function renderResult(result) {
  const weights = result.weights || {};
  const stats = [
    `${num(result.eligible_listings ?? 0)} annonces éligibles`,
    `${num(result.eligible_groups ?? 0)} groupes`,
    `${num(result.collapsed_listings ?? 0)} regroupées`,
    `${num(result.available_distinct_models ?? 0)} modèles distincts`,
  ].map((text) => `<span class="stat-chip">${text}</span>`).join('');
  const weightChips = SCORE_FIELDS.map((field) => (
    `<span class="stat-chip">${SCORE_LABELS[field]} <strong>${weights[field] ?? '—'}</strong></span>`
  )).join('');

  $('#reco-summary').innerHTML = `
    <div class="summary-card">
      <p class="summary-message">${esc(result.message_fr || '')}</p>
      <div class="summary-stats">${stats}${weightChips}</div>
    </div>`;

  const recommendations = result.recommendations || [];
  if (!recommendations.length) {
    $('#reco-list').innerHTML = `
      <div class="empty-state">
        <strong>Aucune annonce éligible</strong>
        <p>Toutes les contraintes sont strictes. Aucun filtre n’est relâché : élargissez le budget, l’année ou le kilométrage.</p>
      </div>`;
    return;
  }

  $('#reco-list').innerHTML = recommendations.map((record, index) => recoCard(record, index)).join('');
}

function whyPoints(record) {
  const components = record.score_components || {};
  const known = SCORE_FIELDS
    .filter((field) => components[field] && components[field].available_for_scoring)
    .sort((a, b) => components[b].normalized_score - components[a].normalized_score);
  const points = ['Respecte toutes les contraintes strictes saisies.'];
  if (known.length) {
    const best = known[0];
    points.push(`Bon score ${SCORE_LABELS[best].toLowerCase()} (${Math.round(components[best].normalized_score * 100)} % du critère).`);
    const worst = known[known.length - 1];
    if (worst !== best && components[worst].normalized_score < 0.5) {
      points.push(`Plus faible sur ${SCORE_LABELS[worst].toLowerCase()} (${Math.round(components[worst].normalized_score * 100)} %).`);
    }
  }
  if (record.model_listing_count > 1) {
    points.push(`Meilleure variante de ce modèle parmi ${num(record.model_listing_count)} annonces proches.`);
  }
  if ((record.warnings || []).length) {
    points.push('Données partielles signalées : contribution neutre, sans valeur inventée.');
  }
  return points;
}

function recoCard(record, index) {
  const score = Math.max(0, Math.min(100, record.match_score || 0));
  const components = SCORE_FIELDS.map((field) => {
    const component = record.score_components?.[field] || { normalized_score: 0.5, weight: 0, available_for_scoring: false };
    const value = Math.max(0, Math.min(100, component.normalized_score * 100));
    const neutral = component.available_for_scoring ? '' : ' ~';
    const title = component.available_for_scoring ? '' : 'Contribution neutre : valeur indisponible';
    return `<div class="component" title="${esc(title)}">
      <div class="component-top"><span>${SCORE_LABELS[field]} · ${component.weight}</span><strong>${Math.round(value)}%${neutral}</strong></div>
      <div class="component-track"><div class="component-fill" style="width:${value.toFixed(1)}%"></div></div>
    </div>`;
  }).join('');

  const meta = [
    record.mileage != null ? `${num(record.mileage)} miles` : 'Kilométrage n/d',
    FUEL_NAMES[record.fuelType] || record.fuelType,
    TRANS_NAMES[record.transmission] || record.transmission,
    record.engineSize != null ? `${record.engineSize} L` : 'Cylindrée n/d',
    record.mpg != null ? `${record.mpg} MPG` : 'MPG n/d',
    record.year != null ? `année ${record.year}` : 'Année n/d',
  ].map((text) => `<span>${esc(text)}</span>`).join('');

  const warnings = (record.warnings || []).map((warning) => `<div class="warn-item">${esc(warning)}</div>`).join('');
  const predictions = record.predicted_price_categories
    ? Object.entries(record.predicted_price_categories).map(([model, value]) => (
      `<span class="badge badge-soft">${model === 'random_forest' ? 'RF' : 'MLP'} · ${esc(value)}</span>`
    )).join('')
    : '';
  const reasons = whyPoints(record).map((point) => `<li>${esc(point)}</li>`).join('');

  return `<article class="reco-card">
    <div class="rank">${index + 1}</div>
    <div>
      <div class="reco-head">
        <h4>${esc(record.brand)} ${esc(record.model)}</h4>
        <div class="reco-price">${num(record.price)} <small>GBP</small></div>
      </div>
      <div class="reco-meta">${meta}</div>
      <div class="score-block">
        <div class="score-ring" style="--p:${score.toFixed(1)}">
          <div class="score-ring-inner"><strong>${score.toFixed(1)}</strong><small>score</small></div>
        </div>
        <div class="components">${components}</div>
      </div>
      <div class="reco-why">
        <p class="reco-why-label">Pourquoi ce résultat</p>
        <ul>${reasons}</ul>
      </div>
      <details class="reco-details">
        <summary>Détail technique et traçabilité</summary>
        <p class="explanation">${esc(record.explanation_fr || '')}</p>
        ${warnings ? `<div class="warn-list">${warnings}</div>` : ''}
      </details>
      <div class="reco-foot"><span class="listing-id">${esc(record.listing_id || '')}</span>${predictions}</div>
    </div>
  </article>`;
}

async function loadCatalogue() {
  setCatalogueState(true);
  try {
    const response = await fetch(PATHS.catalogue, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const text = await response.text();
    const rows = parseCSV(text);
    state.catalogue = buildCatalogue(rows);
    state.bounds = computeBounds(state.catalogue);
    setCatalogueState(false);
    renderPriceHistogram();
    const { preferences, top, diversify } = readForm();
    runRecommendation(preferences, { top, diversify });
  } catch (error) {
    console.error(error);
    setCatalogueState(false, error);
    showToast('Catalogue indisponible : ' + error.message, true);
  }
}

function wireRecommender() {
  $('#reco-form').addEventListener('submit', (event) => {
    event.preventDefault();
    const { preferences, top, diversify } = readForm();
    runRecommendation(preferences, { top, diversify });
  });

  $('#reco-reset').addEventListener('click', () => {
    const first = state.demo?.profiles?.[0];
    if (first) fillForm(first.result.preferences);
    else fillForm({ max_budget_gbp: 8000, fuel_type: 'Petrol', transmission: 'Manual', min_year: 2014, max_mileage: 65000, priority: 'Budget économique' });
    $('#f-top').value = 5;
    $('#f-diversity').checked = true;
    const { preferences, top, diversify } = readForm();
    if (state.catalogue) runRecommendation(preferences, { top, diversify });
  });

  $('#demo-profiles').addEventListener('click', (event) => {
    const button = event.target.closest('[data-profile]');
    if (!button) return;
    const profile = state.demo?.profiles?.[Number(button.dataset.profile)];
    if (!profile) return;
    fillForm(profile.result.preferences);
    $('#f-top').value = 5;
    $('#f-diversity').checked = true;
    if (state.catalogue) {
      runRecommendation(profile.result.preferences, { top: 5, diversify: true });
    } else {
      renderResult(profile.result);
    }
  });
}

/* ------------------------------ wiring ---------------------------- */

function wireControls() {
  $('#metric-switch').addEventListener('click', (event) => {
    const button = event.target.closest('[data-metric]');
    if (!button) return;
    state.metric = button.dataset.metric;
    renderModelChart();
  });

  $('#model-switch').addEventListener('click', (event) => {
    const button = event.target.closest('[data-model]');
    if (!button) return;
    state.confusionModel = button.dataset.model;
    renderModelSwitch();
    renderConfusion();
    renderClassReport();
  });

  wireRecommender();
}

/* ------------------------------- init ----------------------------- */

async function init() {
  wireNavigation();
  wireControls();
  setStatus('Chargement…');

  try {
    const [results, mlp, demo, audit, provenance] = await Promise.all([
      getJSON(PATHS.results), getJSON(PATHS.mlp), getJSON(PATHS.demo),
      getJSON(PATHS.audit), getJSON(PATHS.provenance),
    ]);
    state.results = results;
    state.mlp = mlp;
    state.demo = demo;
    state.audit = audit;
    state.provenance = provenance;

    renderOverview();
    renderModels();
    renderSegments();
    renderData();
    renderDemoProfiles();
    setStatus('Données chargées', 'ready');
  } catch (error) {
    console.error(error);
    setStatus('Erreur de chargement', 'error');
    showToast('Impossible de charger les artefacts : ' + error.message, true);
  }

  loadCatalogue();
}

document.addEventListener('DOMContentLoaded', init);
