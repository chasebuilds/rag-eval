(() => {
'use strict';
const R = JSON.parse(document.getElementById('data').textContent);
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + '%';
const pts = (x) => (x >= 0 ? '+' : '−') + Math.abs(x * 100).toFixed(1);

const KS = R.settings.k.map(String);
const PK = String(R.settings.primary_k);
const CI = `${+(R.settings.ci_level * 100).toFixed(1)}%`;
const METRICS = ['answered', 'recall', 'precision', 'mrr', 'ndcg', 'hit', 'span'];
const NAMES = { recall: 'Recall', precision: 'Precision', mrr: 'MRR', ndcg: 'nDCG', hit: 'Hit rate', span: 'Span coverage', answered: 'Answered' };
const CAUSES = ['split', 'wrong_chunk', 'vocabulary', 'distractor'];
const FIX = {
  split: 'Change the chunker: bigger chunks, more overlap, or boundaries that follow the document structure.',
  wrong_chunk: 'Retrieve more (raise k) or rerank: the right page was found, its answer chunk was not.',
  vocabulary: 'Rewrite queries, add synonyms to the docs, or add an embedding retriever to the hybrid.',
  distractor: 'Clean the corpus: archive or down-weight old pages, or filter by metadata before ranking.',
};
const CHUNKERS = R.chunkers.map((c) => c.label);
const RETRIEVERS = R.retrievers.map((r) => r.label);
const CFG = Object.fromEntries(R.configs.map((c) => [c.id, c]));
const RANK = Object.fromEntries(R.ranking.map((r) => [r.config, r]));
const BEST = R.ranking[0].config;
const color = (cid) => `var(--ch-${CHUNKERS.indexOf(CFG[cid].chunker) % 6})`;
const dashFor = (cid) => ['', '6 4', '2 4', '10 3 2 3'][RETRIEVERS.indexOf(CFG[cid].retriever) % 4];
const swClass = (cid) => ['', 'dash', 'dot2', 'dash'][RETRIEVERS.indexOf(CFG[cid].retriever) % 4];
const QS = Object.fromEntries(R.questions.map((q) => [q.id, q]));
const MISS = Object.fromEntries(R.failures.every_config_misses.map((m) => [m.id, m]));
const DOCIX = Object.fromEntries(R.docs.map((d, i) => [d.id, i]));
const S = { view: 'overview', metric: R.settings.rank_by, k: PK, sort: 'rank', dir: 1, cause: null, tag: 'all', only: 'all', q: '', sheetCfg: null };

/* ---- the retrieval terms, the same rules as text.py: lowercase, a-z0-9 runs, stopwords, a plural s ---- */
const STOP = new Set(('a about above after again against all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves').split(' '));
const stem = (w) => (w.length > 3 && w.endsWith('s') && !/(ss|us|is)$/.test(w) ? w.slice(0, -1) : w);
const terms = (t) => (String(t).toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP.has(w)).map(stem);

function spanRange(text, span) {
  if (!span) return null;
  const words = span.toLowerCase().split(/\s+/).filter(Boolean).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (!words.length) return null;
  const m = new RegExp(words.join('\\s+(?:#+\\s*)?'), 'i').exec(text);
  return m ? [m.index, m.index + m[0].length] : null;
}

/* text with query terms and the answer span marked; marks is an optional list of
   [offset, label, cut] chunk boundaries to draw inline. Works per character: the texts
   are a few thousand characters, and per-character state cannot mis-nest tags. */
function highlight(text, qterms, span, marks) {
  const set = new Set(qterms);
  const n = text.length;
  const q = new Uint8Array(n);
  const re = /[A-Za-z0-9]+/g;
  let mt;
  while ((mt = re.exec(text))) {
    const w = mt[0].toLowerCase();
    if (!STOP.has(w) && set.has(stem(w))) q.fill(1, mt.index, mt.index + mt[0].length);
  }
  const sr = spanRange(text, span);
  const at = new Map();
  for (const [off, label, cut] of marks || []) {
    const html = `<span class="cb${cut ? ' cut' : ''}">${esc(label)}</span>`;
    at.set(off, (at.get(off) || '') + html);
  }
  let out = '';
  let curA = false;
  let curQ = false;
  let run = '';
  for (let i = 0; i <= n; i++) {
    const a = !!sr && i >= sr[0] && i < sr[1] && i < n;
    const qq = i < n && q[i] === 1;
    const mark = at.get(i);
    if (i < n && !mark && a === curA && qq === curQ) { run += text[i]; continue; }
    out += esc(run);
    run = '';
    if (mark || a !== curA || i === n) {
      if (curQ) out += '</mark>';
      if (curA) out += '</mark>';
      if (mark) out += mark;
      if (a) out += '<mark class="a">';
      if (qq) out += '<mark class="q">';
    } else {
      out += curQ ? '</mark>' : '<mark class="q">';
    }
    curA = a;
    curQ = qq;
    if (i < n) run += text[i];
  }
  return out;
}

/* ---- tooltip ---- */
const tip = $('#tip');
function showTip(html, x, y) {
  tip.innerHTML = html;
  tip.classList.add('on');
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.min(innerWidth - r.width - 8, Math.max(8, x + 14)) + 'px';
  tip.style.top = Math.min(innerHeight - r.height - 8, Math.max(8, y + 14)) + 'px';
}
const hideTip = () => tip.classList.remove('on');
document.addEventListener('pointerover', (e) => {
  const t = e.target.closest('[data-tip]');
  if (t) showTip(t.dataset.tip, e.clientX, e.clientY);
});
document.addEventListener('pointermove', (e) => { if (tip.classList.contains('on') && e.target.closest('[data-tip]')) showTip(tip.innerHTML, e.clientX, e.clientY); });
document.addEventListener('pointerout', (e) => { if (e.target.closest('[data-tip]')) hideTip(); });

/* ---- shared bits ---- */
const m = (cid, k = S.k, metric = S.metric) => CFG[cid].metrics[k][metric];
const cfgName = (cid) => `<span class="cfgname"><span class="sw" style="--c:${color(cid)}"></span>${esc(cid)}</span>`;
function ciBar(v, lo, hi, a = 0, b = 1, cls = '') {
  const x = (t) => Math.max(0, Math.min(100, ((t - a) / (b - a)) * 100));
  const z = cls.includes('delta') ? `--z:${x(0)}%` : '';
  return `<span class="ci ${cls}${z ? ' zero' : ''}" style="${z}"><span class="w" style="left:${x(lo)}%;width:${Math.max(1.5, x(hi) - x(lo))}%"></span><span class="d" style="left:${x(v)}%"></span></span>`;
}
const seg = (name, items, cur) => `<div class="seg" role="group" data-seg="${name}">${items.map(([v, l]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === cur}">${esc(l)}</button>`).join('')}</div>`;
const causePill = (c) => `<span class="pill" style="background:color-mix(in srgb, var(--cause-${c}) 16%, transparent);color:var(--cause-${c})"><span class="dot"></span>${esc(R.failures.labels[c])}</span>`;
const kIdx = (k) => KS.indexOf(String(k));
const answeredAt = (q, cid, k = S.k) => q.res[cid].a[kIdx(k)];
const head = (title, sub, tag) => `<div class="head"><div><h1>${title}</h1>${sub ? `<p class="sub">${sub}</p>` : ''}</div>${tag ? `<span class="tag">${tag}</span>` : ''}</div>`;

/* ---- charts ---- */
function forest(metric, k) {
  const rows = R.ranking.map((r) => r.config).sort((a, b) => m(b, k, metric).mean - m(a, k, metric).mean || a.localeCompare(b));
  const lo = Math.max(0, Math.floor(Math.min(...rows.map((c) => m(c, k, metric).lo)) * 10) / 10 - 0.05);
  const hi = Math.min(1, Math.ceil(Math.max(...rows.map((c) => m(c, k, metric).hi)) * 10) / 10);
  const W = 600, L = 178, Rp = 58, rowH = 30, top = 8, H = top + rows.length * rowH + 28;
  const x = (v) => L + ((v - lo) / (hi - lo || 1)) * (W - L - Rp);
  let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(NAMES[metric])} at k=${k} for each config, with ${CI} intervals">`;
  for (let t = Math.ceil(lo * 10) / 10; t <= hi + 1e-9; t += 0.1) {
    s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 22}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${Math.round(t * 100)}%</text>`;
  }
  rows.forEach((cid, i) => {
    const v = m(cid, k, metric);
    const y = top + i * rowH + rowH / 2;
    const best = i === 0;
    s += `<g class="row" data-cfg="${esc(cid)}" data-tip="<b>${esc(cid)}</b><br>${esc(NAMES[metric])}@${k}: ${pct(v.mean)}<br>${CI} CI ${pct(v.lo)} to ${pct(v.hi)}">`;
    s += `<rect class="hit" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" rx="8"/>`;
    s += `<text class="lbl${best ? ' best' : ''}" x="${L - 12}" y="${y + 4}" text-anchor="end">${esc(cid)}</text>`;
    s += `<line x1="${x(v.lo)}" x2="${x(v.hi)}" y1="${y}" y2="${y}" stroke="${color(cid)}" stroke-width="3" stroke-linecap="round" stroke-opacity=".55"/>`;
    s += `<circle cx="${x(v.mean)}" cy="${y}" r="${best ? 7 : 5.5}" fill="${color(cid)}" stroke="var(--card-hi)" stroke-width="2"/>`;
    s += `<text x="${W - 4}" y="${y + 4}" text-anchor="end"${best ? ' class="best"' : ''}>${pct(v.mean)}</text></g>`;
  });
  return s + '</svg>';
}

function kcurve(metric) {
  const W = 600, H = 300, L = 44, Rp = 14, T = 12, B = 30;
  const vals = R.configs.flatMap((c) => KS.map((k) => c.metrics[k][metric].mean));
  const lo = Math.max(0, Math.floor(Math.min(...vals) * 10) / 10);
  const hi = Math.min(1, Math.ceil(Math.max(...vals) * 10) / 10);
  const x = (i) => L + (KS.length === 1 ? (W - L - Rp) / 2 : (i / (KS.length - 1)) * (W - L - Rp));
  const y = (v) => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - B);
  let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(NAMES[metric])} by k for each config">`;
  for (let t = lo; t <= hi + 1e-9; t += 0.1) s += `<line class="grid" x1="${L}" x2="${W - Rp}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${Math.round(t * 100)}%</text>`;
  KS.forEach((k, i) => { s += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">k=${k}</text>`; });
  const order = R.configs.map((c) => c.id).sort((a, b) => (a === BEST) - (b === BEST));
  for (const cid of order) {
    const p = KS.map((k, i) => `${x(i)},${y(CFG[cid].metrics[k][metric].mean)}`).join(' ');
    const best = cid === BEST;
    s += `<polyline points="${p}" fill="none" stroke="${color(cid)}" stroke-width="${best ? 3.2 : 1.8}" stroke-dasharray="${dashFor(cid)}" stroke-opacity="${best ? 1 : 0.75}" stroke-linejoin="round"/>`;
    KS.forEach((k, i) => {
      const v = CFG[cid].metrics[k][metric];
      s += `<circle cx="${x(i)}" cy="${y(v.mean)}" r="${best ? 4.5 : 3}" fill="${color(cid)}" data-tip="<b>${esc(cid)}</b><br>${esc(NAMES[metric])}@${k}: ${pct(v.mean)} (${pct(v.lo)} to ${pct(v.hi)})"/>`;
    });
  }
  return s + '</svg>';
}

function legend() {
  const ch = CHUNKERS.map((c, i) => `<span><span class="box" style="--c:var(--ch-${i % 6})"></span>${esc(c)}</span>`).join('');
  const rt = RETRIEVERS.map((r, i) => `<span><span class="sw ${['', 'dash', 'dot2', 'dash'][i % 4]}" style="--c:var(--ink-2)"></span>${esc(r)}</span>`).join('');
  return `<div class="legend">${ch}</div><div class="legend" style="margin-top:4px">${rt}</div>`;
}

function causeStack() {
  const g = R.failures.groups;
  const total = CAUSES.reduce((n, c) => n + g[c].length, 0);
  if (!total) return '<p class="note">Every question is answered by at least one config.</p>';
  const bars = CAUSES.filter((c) => g[c].length).map((c) => `<i style="--c:var(--cause-${c});width:${(g[c].length / total) * 100}%" data-cause="${c}" data-tip="<b>${g[c].length}</b> ${esc(R.failures.labels[c])}"></i>`).join('');
  const rows = CAUSES.filter((c) => g[c].length).map((c) => `<li style="display:flex;justify-content:space-between;gap:10px;padding:6px 0;border-top:1px solid var(--glass-edge)"><button class="qbtn" type="button" data-cause="${c}">${causePill(c)}</button><span class="num">${g[c].length}</span></li>`).join('');
  return `<div class="stack">${bars}</div><ul style="list-style:none;margin:10px 0 0;padding:0">${rows}</ul>`;
}

function missMix() {
  const cids = R.ranking.map((r) => r.config);
  const counts = cids.map((cid) => {
    const c = Object.fromEntries(CAUSES.map((x) => [x, 0]));
    for (const q of R.questions) if (!answeredAt(q, cid, PK) && q.res[cid].c) c[q.res[cid].c] += 1;
    return c;
  });
  const max = Math.max(1, ...counts.map((c) => CAUSES.reduce((n, x) => n + c[x], 0)));
  const rows = cids.map((cid, i) => {
    const c = counts[i];
    const total = CAUSES.reduce((n, x) => n + c[x], 0);
    const bars = CAUSES.filter((x) => c[x]).map((x) => `<i style="--c:var(--cause-${x});width:${(c[x] / max) * 100}%" data-tip="<b>${esc(cid)}</b><br>${c[x]} ${esc(R.failures.labels[x])}"></i>`).join('');
    return `<div style="display:grid;grid-template-columns:150px minmax(0,1fr) 34px;gap:10px;align-items:center;margin-top:6px"><span class="cfgname" style="font-size:11.5px;overflow:hidden;text-overflow:ellipsis">${esc(cid)}</span><div class="stack" style="height:12px;border-radius:4px;background:transparent">${bars}</div><span class="num note" style="text-align:right">${total}</span></div>`;
  }).join('');
  return `<h2 style="margin-top:20px">Every miss, per config</h2><p class="note">All questions each config misses at k=${PK}, not only the shared ones. Chunking choices show up as split and wrong-chunk misses.</p>${rows}`;
}

function byTag() {
  const tags = R.input.tags;
  if (!tags.length) return '<p class="note">No question tags in this set.</p>';
  const rows = tags.map((t) => {
    const qs = R.questions.filter((q) => q.tags.includes(t));
    const cells = CHUNKERS.map((ch, i) => {
      const cids = R.configs.filter((c) => c.chunker === ch).map((c) => c.id);
      const v = qs.length ? qs.reduce((n, q) => n + cids.reduce((a, c) => a + answeredAt(q, c, PK), 0) / cids.length, 0) / qs.length : 0;
      return `<div style="display:grid;grid-template-columns:minmax(0,1fr) 52px;gap:8px;align-items:center"><div style="height:9px;border-radius:5px;background:var(--card)"><div style="height:100%;width:${v * 100}%;border-radius:5px;background:var(--ch-${i % 6})"></div></div><span class="num note" style="text-align:right">${pct(v, 0)}</span></div>`;
    }).join('');
    return `<div style="display:grid;grid-template-columns:110px minmax(0,1fr);gap:12px;align-items:center;padding:7px 0;border-top:1px solid var(--glass-edge)"><div><b style="font-weight:600">${esc(t)}</b><div class="note">${qs.length} questions</div></div><div style="display:grid;gap:4px">${cells}</div></div>`;
  }).join('');
  return rows;
}

/* ---- views ---- */
const views = {};

views.overview = () => {
  const h = R.headline;
  const best = R.ranking[0];
  const worst = R.ranking[R.ranking.length - 1];
  const bm = CFG[BEST].metrics[PK];
  const misses = R.failures.every_config_misses.length;
  const chunks = R.chunkers.reduce((n, c) => n + c.chunks, 0);
  const ties = R.ranking.filter((r) => r.tied).length - 1;
  let s = head(`${esc(BEST)} answers ${pct(best.value)} of the questions`,
    `${R.input.questions} questions over ${R.input.docs} documents (${R.input.words.toLocaleString('en-US')} words), ${CHUNKERS.length} chunkers × ${RETRIEVERS.length} retrievers. A question is answered when a top-${PK} chunk comes from a relevant document and holds the whole answer span.`,
    `k=${PK} · ranked by ${NAMES[R.settings.rank_by].toLowerCase()}`);
  s += `<div class="tiles">
    <div class="card tile solid"><span class="lbl">Best config</span><span class="cfg">${esc(BEST)}</span><span class="big num">${pct(best.value)}</span><span class="note">${CI} CI ${pct(best.lo)} to ${pct(best.hi)}</span></div>
    <div class="card tile lift"><span class="lbl">Gap to the worst</span><span class="big num">${pts(best.value - worst.value)}<small> pts</small></span><span class="note">${esc(worst.config)}: ${pct(worst.value)}</span></div>
    <div class="card tile lift"><span class="lbl">Tied with the best</span><span class="big num">${ties}<small> of ${R.ranking.length - 1}</small></span><span class="note">paired bootstrap interval of the difference includes 0</span></div>
    <div class="card tile lift" data-go="failures" style="cursor:pointer"><span class="lbl">Missed by every config</span><span class="big num">${misses}<small> of ${R.input.questions}</small></span><span class="note">${Object.entries(h.groups).map(([c, n]) => `${n} ${c.replace('_', ' ')}`).join(', ') || 'none'}</span></div>
  </div>`;
  s += `<div class="grid2">
    <section class="card panel-card read"><div class="row-head"><h2>${NAMES[R.settings.rank_by]} at k=${PK}, every config</h2><span class="note">dot = mean, bar = ${CI} CI</span></div>${forest(R.settings.rank_by, PK)}</section>
    <section class="card panel-card read"><div class="row-head"><h2>How much more k buys</h2><span class="note">${NAMES[R.settings.rank_by].toLowerCase()} at each cutoff</span></div>${kcurve(R.settings.rank_by)}${legend()}</section>
  </div>`;
  s += `<div class="grid2">
    <section class="card panel-card"><h2>Why the misses happen</h2><p class="note">${misses} questions no config answers at k=${PK}, grouped by the cause most configs agree on. Click a group to browse it.</p>${causeStack()}${missMix()}</section>
    <section class="card panel-card"><h2>Answered by question type</h2><p class="note">Share answered at k=${PK}, per chunker (averaged over retrievers).</p>${byTag()}<div class="legend" style="margin-top:10px">${CHUNKERS.map((c, i) => `<span><span class="box" style="--c:var(--ch-${i % 6})"></span>${esc(c)}</span>`).join('')}</div></section>
  </div>`;
  s += `<section class="card panel-card"><h2>Best config at a glance</h2><div class="kv kv7" style="margin-top:8px">${METRICS.map((x) => `<div class="card"><div class="lbl">${NAMES[x]}@${PK}</div><div class="num" style="font-size:20px">${pct(bm[x].mean)}</div><div class="note num">${pct(bm[x].lo)} to ${pct(bm[x].hi)}</div></div>`).join('')}</div></section>`;
  return s;
};

views.leaderboard = () => {
  const ranked = R.configs.map((c) => c.id).sort((a, b) => {
    if (S.sort === 'rank') return (m(b).mean - m(a).mean || a.localeCompare(b)) * S.dir;
    if (S.sort === 'name') return a.localeCompare(b) * S.dir;
    return (m(b, S.k, S.sort).mean - m(a, S.k, S.sort).mean) * S.dir;
  });
  const top = ranked.length ? Math.max(...R.configs.map((c) => m(c.id).mean)) : 0;
  const bestId = R.configs.map((c) => c.id).sort((a, b) => m(b).mean - m(a).mean || a.localeCompare(b))[0];
  const diffs = R.configs.map((c) => m(c.id).mean - m(bestId).mean);
  const dlo = Math.min(-0.05, ...diffs) - 0.02;
  const lows = R.configs.map((c) => m(c.id).lo);
  const ca = Math.max(0, Math.floor(Math.min(...lows) * 10) / 10);
  const cb = Math.min(1, Math.ceil(Math.max(...R.configs.map((c) => m(c.id).hi)) * 10) / 10 || 1);
  const sorter = (key, label) => `<th class="n"><button type="button" data-sort="${key}" aria-sort="${S.sort === key ? (S.dir === 1 ? 'descending' : 'ascending') : 'none'}">${label}</button></th>`;
  const officialK = S.k === PK && S.metric === R.settings.rank_by;
  let s = head('Leaderboard', `Every chunker × retriever pair, ranked by the metric and cutoff you pick. Intervals are ${CI} percentile bootstraps over questions (${R.settings.bootstrap} resamples, seed ${R.settings.seed}).`, `${R.configs.length} configs`);
  s += `<div class="controls">${seg('metric', METRICS.map((x) => [x, NAMES[x]]), S.metric)}${seg('k', KS.map((k) => [k, 'k=' + k]), S.k)}</div>`;
  s += `<section class="card panel-card read"><div class="scroll"><table><thead><tr><th>#</th><th><button type="button" data-sort="name" aria-sort="${S.sort === 'name' ? (S.dir === 1 ? 'ascending' : 'descending') : 'none'}">Config</button></th>${sorter('rank', NAMES[S.metric] + '@' + S.k)}<th class="n">vs best${officialK ? ` (paired ${CI} CI)` : ''}</th>${METRICS.filter((x) => x !== S.metric).map((x) => sorter(x, NAMES[x])).join('')}</tr></thead><tbody>`;
  ranked.forEach((cid, i) => {
    const v = m(cid);
    const r = RANK[cid];
    let vs;
    if (cid === bestId) vs = '<span class="pill good">best</span>';
    else if (officialK) vs = `<span class="valcell"><span class="num">${pts(r.delta)}</span>${ciBar(r.delta, r.delta_lo, r.delta_hi, dlo, 0.05, 'delta' + (r.tied ? ' tie' : ''))}${r.tied ? '<span class="pill flat">tie</span>' : ''}</span>`;
    else vs = `<span class="num">${pts(v.mean - m(bestId).mean)}</span>`;
    s += `<tr class="${v.mean === top ? 'top' : ''}"><td class="num">${S.sort === 'rank' && S.dir === 1 ? i + 1 : ''}</td><td>${cfgName(cid)}</td><td class="n"><span class="valcell"><span class="num">${pct(v.mean)}</span>${ciBar(v.mean, v.lo, v.hi, ca, cb > ca ? cb : ca + 0.1)}</span></td><td class="n">${vs}</td>${METRICS.filter((x) => x !== S.metric).map((x) => `<td class="n num" data-tip="${esc(NAMES[x])}@${S.k}: ${pct(m(cid, S.k, x).lo)} to ${pct(m(cid, S.k, x).hi)}">${pct(m(cid, S.k, x).mean)}</td>`).join('')}</tr>`;
  });
  s += '</tbody></table></div></section>';
  s += `<p class="note">The paired interval compares each config with the best on the same resampled question sets, so it is narrower than the gap between two separate intervals suggests. "tie" means it includes zero. ${officialK ? '' : 'Paired intervals are computed for the ranking metric at the primary k only.'}</p>`;
  return s;
};

views.grid = () => {
  const vals = R.configs.map((c) => m(c.id).mean);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  let s = head('Chunker × retriever', `Which axis matters more on these documents? Each cell is ${NAMES[S.metric].toLowerCase()} at k=${S.k}; darker is better.`, `${CHUNKERS.length} × ${RETRIEVERS.length}`);
  s += `<div class="controls">${seg('metric', METRICS.map((x) => [x, NAMES[x]]), S.metric)}${seg('k', KS.map((k) => [k, 'k=' + k]), S.k)}</div>`;
  s += `<section class="card panel-card read"><div class="scroll"><div class="heat" style="grid-template-columns:150px repeat(${RETRIEVERS.length}, minmax(120px,1fr));min-width:${150 + RETRIEVERS.length * 128}px"><div></div>${RETRIEVERS.map((r) => `<div class="hd">${esc(r)}</div>`).join('')}`;
  CHUNKERS.forEach((ch) => {
    s += `<div class="rh">${esc(ch)}</div>`;
    RETRIEVERS.forEach((rt) => {
      const cid = `${ch} + ${rt}`;
      if (!CFG[cid]) { s += '<div></div>'; return; }
      const v = m(cid);
      const t = hi > lo ? (v.mean - lo) / (hi - lo) : 1;
      const bg = `color-mix(in srgb, var(--info) ${Math.round(12 + t * 70)}%, transparent)`;
      const fg = t > 0.55 ? 'var(--solid-fg)' : 'var(--ink)';
      s += `<div class="cell" style="background:${bg};color:${fg}" data-cfg="${esc(cid)}" data-tip="<b>${esc(cid)}</b><br>${CI} CI ${pct(v.lo)} to ${pct(v.hi)}"><b>${pct(v.mean)}</b><span>${pct(v.lo, 0)} to ${pct(v.hi, 0)}</span></div>`;
    });
  });
  s += '</div></div></section>';
  s += '<div class="grid2">';
  R.chunkers.forEach((c, i) => {
    const params = Object.entries(c.params).map(([k, v]) => `${k}=${v}`).join(', ');
    s += `<section class="card panel-card"><h2><span class="box" style="width:11px;height:11px;border-radius:3px;background:var(--ch-${i % 6});display:inline-block"></span>${esc(c.label)}</h2><p class="note mono">${esc(c.kind)}${params ? ' · ' + esc(params) : ''}</p><div class="kv"><div class="card"><div class="lbl">chunks</div><div class="num" style="font-size:20px">${c.chunks}</div></div><div class="card"><div class="lbl">words per chunk</div><div class="num" style="font-size:20px">${c.mean_words.toFixed(0)}</div><div class="note">max ${c.max_words}</div></div><div class="card"><div class="lbl">answer spans cut</div><div class="num" style="font-size:20px">${c.split_spans}</div><div class="note">no chunk holds the whole span</div></div></div></section>`;
  });
  return s + '</div>';
};

views.failures = () => {
  const g = R.failures.groups;
  const active = S.cause && g[S.cause].length ? S.cause : CAUSES.find((c) => g[c].length);
  let s = head('What fails everywhere', `Questions that no config answers at k=${PK}. Each group points at a different fix. Open a question to see the ranked chunks each config returned, with query terms and the answer span marked.`, `${R.failures.every_config_misses.length} questions`);
  if (!active) return s + '<div class="empty">Every question is answered by at least one config.</div>';
  s += '<div class="causes">' + CAUSES.map((c) => `<button type="button" class="card cause" style="--c:var(--cause-${c})" data-cause="${c}" aria-pressed="${c === active}"><span class="note">${esc(R.failures.labels[c])}</span><span class="big num">${g[c].length}</span><span class="fix">${esc(FIX[c])}</span></button>`).join('') + '</div>';
  s += `<section class="card panel-card read"><div class="row-head"><h2>${causePill(active)}</h2><span class="note">${g[active].length} questions</span></div><ul class="qlist">`;
  for (const id of g[active]) {
    const q = QS[id];
    const mm = MISS[id];
    const why = mm.distractor ? `outranked by ${mm.distractor}` : Object.entries(mm.causes).map(([c, n]) => `${n}/${R.configs.length} ${c.replace('_', ' ')}`).join(', ');
    s += `<li><button type="button" data-q="${esc(id)}"><span class="qid">${esc(id)}</span><span>${esc(q.question)}</span><span class="why">${esc(why)}</span></button></li>`;
  }
  return s + '</ul></section>';
};

views.questions = () => {
  const tags = ['all', ...R.input.tags];
  const cids = R.ranking.map((r) => r.config);
  const needle = S.q.trim().toLowerCase();
  const rows = R.questions.filter((q) => (S.tag === 'all' || q.tags.includes(S.tag))
    && (S.only === 'all' || (S.only === 'missed' ? q.answered_by === 0 : S.only === 'split' ? q.answered_by > 0 && q.answered_by < cids.length : q.answered_by === cids.length))
    && (!needle || q.question.toLowerCase().includes(needle) || q.id.includes(needle)));
  let s = head('Questions', `Every question with one square per config, best config first: filled when that config answers it at k=${PK}, outlined in the colour of the miss cause when it does not.`, `${rows.length} of ${R.questions.length}`);
  s += `<div class="controls">${seg('tag', tags.map((t) => [t, t]), S.tag)}${seg('only', [['all', 'all'], ['missed', 'missed by all'], ['split', 'configs disagree'], ['answered', 'answered by all']], S.only)}</div>`;
  s += `<div class="legend">${CAUSES.map((c) => `<span><span class="box" style="--c:var(--cause-${c});background:transparent;box-shadow:inset 0 0 0 2px var(--cause-${c})"></span>${esc(R.failures.labels[c])}</span>`).join('')}<span><span class="box" style="--c:var(--good)"></span>answered</span></div>`;
  s += `<section class="card panel-card read"><div class="scroll"><table><thead><tr><th>id</th><th>Question</th><th>Tags</th><th class="n">Answered by</th><th>Configs (best first)</th></tr></thead><tbody>`;
  for (const q of rows.slice(0, 400)) {
    const dots = cids.map((cid) => {
      const r = q.res[cid];
      const ok = answeredAt(q, cid, PK);
      return ok ? `<i data-tip="<b>${esc(cid)}</b><br>answered"></i>` : `<i class="miss" style="--c:var(--cause-${r.c || 'vocabulary'})" data-tip="<b>${esc(cid)}</b><br>${esc(R.failures.labels[r.c] || 'miss')}"></i>`;
    }).join('');
    s += `<tr><td class="num note">${esc(q.id)}</td><td><button class="qbtn" type="button" data-q="${esc(q.id)}">${esc(q.question)}</button></td><td><span class="tagrow">${q.tags.map((t) => `<span class="pill flat">${esc(t)}</span>`).join('')}</span></td><td class="n num">${q.answered_by}/${cids.length}</td><td><span class="dots">${dots}</span></td></tr>`;
  }
  s += '</tbody></table></div>';
  if (!rows.length) s += '<div class="empty">No question matches.</div>';
  return s + '</section>';
};

views.method = () => {
  const st = R.settings;
  let s = head('Method', 'How the numbers on the other tabs are made. Nothing here is estimated by a model: every metric is counted from the rankings.', `rag-eval ${esc(R.tool.version)}`);
  s += `<div class="grid2"><section class="card panel-card read"><h2>Metrics at a cutoff k</h2><dl class="defs">
    <dt>answered@k</dt><dd>A top-k chunk comes from a relevant document and, when the question gives an answer span, a top-k chunk holds the whole span. The question is solved.</dd>
    <dt>recall@k</dt><dd>Share of the relevant documents with at least one chunk in the top k.</dd>
    <dt>precision@k</dt><dd>Share of the k slots filled by a chunk of a relevant document. Empty slots count as misses.</dd>
    <dt>mrr@k</dt><dd>1 / rank of the first relevant chunk, 0 when none is in the top k.</dd>
    <dt>ndcg@k</dt><dd>Discounted gain of each relevant document at the rank of its first chunk, over the best possible for min(k, relevant documents).</dd>
    <dt>hit@k</dt><dd>1 when any relevant chunk is in the top k.</dd>
    <dt>span@k</dt><dd>1 when a top-k chunk contains the whole answer span, compared case- and whitespace-insensitively. Questions with a span only.</dd>
  </dl></section>
  <section class="card panel-card read"><h2>Why a question is missed</h2><dl class="defs">
    <dt>split</dt><dd>A relevant document was retrieved, but under this chunker no chunk of it holds the whole span: a boundary cuts the answer. No ranking can fix it.</dd>
    <dt>wrong chunk</dt><dd>A relevant document was retrieved and some chunk holds the span, but that chunk ranked below k.</dd>
    <dt>vocabulary</dt><dd>No relevant document in the top k, and at most ${pct(st.vocab_overlap_max, 0)} of the question's terms occur anywhere in a relevant document.</dd>
    <dt>distractor</dt><dd>No relevant document in the top k although the words match: other documents outrank it. The top one is named.</dd>
  </dl><p class="note" style="margin-top:10px">A question every config misses takes the cause most configs agree on; ties go to the order above.</p></section></div>`;
  s += `<div class="grid2"><section class="card panel-card"><h2>Settings</h2><dl class="defs">
    <dt>cutoffs</dt><dd class="mono">${KS.join(', ')} (primary ${PK})</dd>
    <dt>ranked by</dt><dd class="mono">${esc(st.rank_by)}</dd>
    <dt>intervals</dt><dd>${pct(st.ci_level, 0)} percentile bootstrap over questions, ${st.bootstrap} resamples, seed ${st.seed}. Every config uses the same resamples, so differences are paired.</dd>
    <dt>retrievers</dt><dd class="mono">${R.retrievers.map((r) => esc(r.label + (Object.keys(r.params).length ? ' (' + Object.entries(r.params).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join('+') : v}`).join(', ') + ')' : ''))).join('<br>')}</dd>
    <dt>inputs</dt><dd class="mono">${esc(R.input.docs_name)}, ${esc(R.input.questions_name)}</dd>
  </dl></section><section class="card panel-card"><h2>Notes</h2>${R.warnings.length ? '<ul>' + R.warnings.map((w) => `<li>${esc(w)}</li>`).join('') + '</ul>' : '<p class="note">No warnings: every expected document exists and every answer span was found in its documents.</p>'}<p class="note">Terms are lowercase letter and digit runs, with English stopwords dropped and a trailing plural s removed. Query terms are highlighted with the same rules.</p></section></div>`;
  return s;
};

/* ---- the question sheet ---- */
const sheet = $('#sheet');
const back = $('#back');
let lastFocus = null;
const LOCAL = Object.fromEntries(R.chunkers.map((c) => {
  const seen = {};
  return [c.label, c.ranges.map(([d]) => { seen[d] = (seen[d] ?? -1) + 1; return seen[d]; })];
}));
function chunkOf(chunker, ci) {
  const c = R.chunkers.find((x) => x.label === chunker);
  const [d, a, b] = c.ranges[ci];
  return { doc: R.docs[d], start: a, end: b, text: R.docs[d].text.slice(a, b), n: LOCAL[chunker][ci] };
}
function openQ(id, cid) {
  const q = QS[id];
  if (!q) return;
  if (!sheet.classList.contains('on')) lastFocus = document.activeElement;
  const ids = R.ranking.map((r) => r.config);
  const pick = cid && q.res[cid] ? cid : (S.sheetCfg && q.res[S.sheetCfg] ? S.sheetCfg : BEST);
  S.sheetCfg = pick;
  const res = q.res[pick];
  const qt = terms(q.question);
  const rel = new Set(q.relevant);
  const ok = answeredAt(q, pick, PK);
  const miss = MISS[id];
  let s = `<button class="iconbtn close" type="button" aria-label="Close" data-close><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button>`;
  s += `<span class="note mono">${esc(q.id)} · ${q.tags.map(esc).join(', ')}</span><h2 class="q" id="sheetTitle">${esc(q.question)}</h2>`;
  s += `<div class="kv"><div class="card"><div class="lbl">relevant</div><div class="v mono">${q.relevant.map(esc).join('<br>') || 'none'}</div></div><div class="card"><div class="lbl">answered by</div><div class="v num" style="font-size:18px">${q.answered_by}/${ids.length} configs</div></div><div class="card"><div class="lbl">query terms found in the relevant docs</div><div class="v num" style="font-size:18px">${pct(q.overlap, 0)}</div><div class="note mono">${qt.map(esc).join(' ')}</div></div></div>`;
  if (q.answer) s += `<section><h3>Expected answer span</h3><div class="answer">${esc(q.answer)}</div></section>`;
  if (miss) s += `<section><div class="verdict miss"><div>${causePill(miss.cause)}<p style="margin-top:6px">${esc(FIX[miss.cause])}${miss.distractor ? ` Top distractor: <span class="mono">${esc(miss.distractor)}</span>.` : ''}</p></div></div></section>`;
  s += `<section><h3>Config</h3><div class="cfgpick">${ids.map((c) => `<button type="button" data-cfgpick="${esc(c)}" aria-pressed="${c === pick}" data-tip="${answeredAt(q, c, PK) ? 'answered' : esc(R.failures.labels[q.res[c].c] || 'miss')}"><i style="--c:${answeredAt(q, c, PK) ? 'var(--good)' : `var(--cause-${q.res[c].c || 'vocabulary'})`}"></i>${esc(c)}</button>`).join('')}</div></section>`;
  s += `<section><div class="verdict ${ok ? 'ok' : 'miss'}"><p><b>${esc(pick)}</b> ${ok ? `answers it at k=${PK}.` : `misses it at k=${PK}: ${esc(R.failures.labels[res.c] || 'miss')}${res.d ? `, top result from <span class="mono">${esc(res.d)}</span>` : ''}.`}</p></div></section>`;
  const chunker = CFG[pick].chunker;
  s += `<section><h3>Ranked chunks <span class="note">top ${R.settings.k[R.settings.k.length - 1]}, green edge = relevant document, query terms and answer span marked</span></h3>`;
  if (!res.r.length) s += '<div class="empty">No chunk shares a term with this question, so nothing was retrieved.</div>';
  s += '<ol class="ranked">';
  res.r.forEach(([ci, score], i) => {
    if (i === Number(PK)) s += `<li class="kline" aria-hidden="true">k = ${PK}</li>`;
    const c = chunkOf(chunker, ci);
    s += `<li class="${rel.has(c.doc.id) ? 'rel' : ''}${i >= Number(PK) ? ' cut' : ''}"><div class="meta"><span><b>#${i + 1}</b> · ${esc(c.doc.id)}#${c.n} · words ${c.text.split(/\s+/).filter(Boolean).length}</span><span>score ${score}</span></div><p class="txt">${highlight(c.text, qt, q.answer)}</p></li>`;
  });
  s += '</ol></section>';
  for (const did of q.relevant.slice(0, 2)) {
    const d = R.docs[DOCIX[did]];
    if (!d) continue;
    const ch = R.chunkers.find((x) => x.label === chunker);
    const sr = spanRange(d.text, q.answer);
    const starts = [];
    ch.ranges.forEach(([di, a, b], gi) => {
      if (di !== DOCIX[did]) return;
      const n = LOCAL[chunker][gi];
      starts.push([a, `▸${n}`, sr && a > sr[0] && a < sr[1]]);
      if (sr && b > sr[0] && b < sr[1]) starts.push([b, `${n}◂`, true]);
    });
    s += `<section><h3>Where the answer sits <span class="note mono">${esc(did)} under ${esc(chunker)}</span></h3><p class="note">Markers show where each chunk starts (▸n) and, inside the answer, where one ends (n◂). A purple marker inside the green span means a boundary cuts the answer.</p><div class="doctext">${highlight(d.text, qt, q.answer, starts)}</div></section>`;
  }
  sheet.innerHTML = s;
  sheet.classList.add('on');
  back.classList.add('on');
  sheet.scrollTop = 0;
  const want = `q/${encodeURIComponent(id)}`;
  if (location.hash.slice(1) !== want) history.replaceState(null, '', '#' + want);
  $('[data-close]', sheet).focus({ preventScroll: true });
}
function closeSheet() {
  if (!sheet.classList.contains('on')) return;
  sheet.classList.remove('on');
  back.classList.remove('on');
  hideTip();
  if (location.hash.startsWith('#q/')) history.replaceState(null, '', '#' + S.view);
  if (lastFocus && lastFocus.focus) lastFocus.focus({ preventScroll: true });
}

/* ---- routing and events ---- */
const stage = $('#stage');
function render(view) {
  if (!views[view]) view = 'overview';
  S.view = view;
  stage.innerHTML = `<div class="view">${views[view]()}</div>`;
  $$('.dock button').forEach((b) => b.setAttribute('aria-current', b.dataset.view === view ? 'page' : 'false'));
  hideTip();
}
function route() {
  const h = decodeURIComponent(location.hash.slice(1));
  if (h.startsWith('q/')) {
    if (!stage.innerHTML) render(S.view);
    openQ(h.slice(2));
    return;
  }
  closeSheet();
  render(h || 'overview');
}
addEventListener('hashchange', route);
document.addEventListener('click', (e) => {
  const t = e.target;
  const dock = t.closest('.dock button');
  if (dock) { location.hash = dock.dataset.view; return; }
  const segb = t.closest('.seg button');
  if (segb) {
    const key = segb.parentElement.dataset.seg;
    S[key] = segb.dataset.v;
    render(S.view);
    return;
  }
  const sortb = t.closest('[data-sort]');
  if (sortb) {
    const k = sortb.dataset.sort;
    S.dir = S.sort === k ? -S.dir : 1;
    S.sort = k;
    render(S.view);
    return;
  }
  const cause = t.closest('[data-cause]');
  if (cause) { S.cause = cause.dataset.cause; if (S.view === 'failures') render('failures'); else location.hash = 'failures'; return; }
  const q = t.closest('[data-q]');
  if (q) { openQ(q.dataset.q); return; }
  const pick = t.closest('[data-cfgpick]');
  if (pick) { const id = decodeURIComponent(location.hash.slice(3)); openQ(id, pick.dataset.cfgpick); return; }
  if (t.closest('[data-close]') || t === back) { closeSheet(); return; }
  const go = t.closest('[data-go]');
  if (go) { location.hash = go.dataset.go; return; }
  const cfg = t.closest('[data-cfg]');
  if (cfg) {
    S.sort = 'rank'; S.dir = 1;
    location.hash = 'leaderboard';
  }
});
document.addEventListener('keydown', (e) => {
  const open = sheet.classList.contains('on');
  if (e.key === 'Escape' && !open && document.activeElement === $('#q')) {
    /* Escape in the search box clears the filter and gives the keys back to the page */
    const q = $('#q');
    if (q.value) { q.value = ''; q.dispatchEvent(new Event('input')); }
    q.blur();
  }
  if (e.key === 'Escape') closeSheet();
  if (e.key === 'Tab' && open) {
    /* aria-modal: keep focus inside the sheet while it is open */
    const f = $$('button, [href], input, [tabindex]:not([tabindex="-1"])', sheet);
    const inside = sheet.contains(document.activeElement);
    if (e.shiftKey && (!inside || document.activeElement === f[0])) { e.preventDefault(); f[f.length - 1].focus(); }
    else if (!e.shiftKey && (!inside || document.activeElement === f[f.length - 1])) { e.preventDefault(); f[0].focus(); }
  }
  if (e.key === '/' && !open && document.activeElement !== $('#q')) { e.preventDefault(); $('#q').focus(); }
  /* 1-6 jump between the dock views, like the dock order; ignored while typing or with the sheet open */
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
  if (!open && !typing && !e.ctrlKey && !e.metaKey && !e.altKey && /^[1-9]$/.test(e.key)) {
    const b = $$('.dock button')[Number(e.key) - 1];
    if (b) { e.preventDefault(); location.hash = b.dataset.view; }
  }
});
$('#q').addEventListener('input', (e) => {
  S.q = e.target.value;
  if (S.view !== 'questions') location.hash = 'questions';
  else render('questions');
});
$('#theme').addEventListener('click', () => {
  const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('rag-eval-theme', document.documentElement.dataset.theme); } catch { /* storage blocked */ }
});
try { const t = localStorage.getItem('rag-eval-theme'); if (t) document.documentElement.dataset.theme = t; } catch { /* storage blocked */ }

$('#span').textContent = `${R.input.docs} docs · ${R.input.questions} questions`;
$('#foot').innerHTML = `rag-eval ${esc(R.tool.version)} · ${R.configs.length} configs · k = ${KS.join(', ')} · every number counted from the rankings, nothing sent anywhere`;
window.__re = { R, openQ, closeSheet, terms, highlight, render };
route();
document.documentElement.dataset.ready = '1';
})();
