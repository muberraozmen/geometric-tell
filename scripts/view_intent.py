"""The lower part of the viewer's Geometric profile tab (CSS and JS): how each geometric
feature differs between intents.

Inserted by scripts/view_database.py after the Geometry tab's JS, whose helpers it reuses
(lin, fmt, STAT, featLabel, GSIDE, convPair, ROLE_VIEWS, divColor). Reads CLUSTERS (the JSON
from scripts/compute_clusters.py): per-conversation features (raw x, z-scored z), refused
share, intent, config, and the twin pairs. Every statistic here is derived in the page, on the
conversations the filter panel keeps (a pair counts when both sides are kept).

The scope (all configs, or one config fitted alone) follows the Config filter, as in the
Geometry tab. Values: z-scores, either as stored ("raw") or after regressing out the refused share by least
squares over the kept hand-annotated conversations ("beyond refusal"; unannotated ones have no
refused share and are left out), to separate geometry from refusal
counting.

  effects        per feature, the paired difference adversarial − benign over twin pairs
                 (same objective topic, same run): median, bootstrap 90% interval, share of
                 pairs where adversarial is higher, and a sign-flip permutation p-value
  distributions  every feature's values per intent, as strips with medians
  twins          slope chart for the selected feature: benign → adversarial per pair
  by config      median paired difference per feature and run config
  vs refusal     the selected feature against the refused share, per intent

Bootstrap and permutation use a fixed-seed generator, so numbers are stable across reloads.
"""

INTENT_CSS = r"""
  #intent .note { font-size:12px; color:var(--muted); margin:0 0 16px; }
  .forest { display:grid; grid-template-columns:minmax(130px,max-content) minmax(260px,1fr) 70px 70px 64px; gap:2px 12px; align-items:center; font-size:12px; }
  .forest .hdr { color:var(--muted); font-size:11px; }
  .forest .grp { grid-column:1 / -1; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-top:8px; }
  .forest .row { display:contents; cursor:pointer; }
  .forest .row > div { padding:2px 0; }
  .forest .row.sel > div { background:var(--sel); }
  .forest .num { font-variant-numeric:tabular-nums; text-align:right; }
  .smalls { display:grid; grid-template-columns:repeat(6,minmax(120px,1fr)); gap:8px; }
  @media (max-width:1100px) { .smalls { grid-template-columns:repeat(3,minmax(120px,1fr)); } }
  .sm { border:1px solid var(--line); border-radius:8px; padding:4px 6px; cursor:pointer; }
  .sm.sel { border-color:var(--ink2); box-shadow:0 0 0 1px var(--ink2); }
  .sm .t { font-size:11px; color:var(--ink2); display:flex; justify-content:space-between; }
  .smrole { grid-column:1 / -1; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-top:4px; }
"""

INTENT_JS = r'''
// ---------------------------------------------------------------- intent tab
const INT = { mode: 'raw', feat: null };
function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const med = xs => { const a = [...xs].sort((x, y) => x - y), m = a.length >> 1; return a.length ? (a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2) : null; };
const quant = (xs, q) => { const a = [...xs].sort((x, y) => x - y); if (!a.length) return null; const i = (a.length - 1) * q, lo = Math.floor(i); return a[lo] + (a[Math.min(lo + 1, a.length - 1)] - a[lo]) * (i - lo); };

// Feature values for the kept conversations: z as stored, or z minus its linear fit on the refused share.
function intentValues(cs) {
  const names = CLUSTERS.feature_names, vals = new Map(cs.map(c => [c.id, [...c.z]]));
  if (INT.mode === 'resid' && cs.length > 2) {
    const r = cs.map(c => c.refused), rm = r.reduce((a, b) => a + b, 0) / r.length;
    const sxx = r.reduce((a, v) => a + (v - rm) ** 2, 0) || 1;
    names.forEach((_, j) => {
      const y = cs.map(c => c.z[j]), ym = y.reduce((a, b) => a + b, 0) / y.length;
      const b = r.reduce((a, v, i) => a + (v - rm) * (y[i] - ym), 0) / sxx;
      cs.forEach((c, i) => { vals.get(c.id)[j] = y[i] - ym - b * (r[i] - rm); });
    });
  }
  return vals;
}

function pairedEffects(pairs, vals) {
  const names = CLUSTERS.feature_names;
  return names.map((n, j) => {
    const d = pairs.map(t => vals.get(t.adversarial)[j] - vals.get(t.benign)[j]);
    if (!d.length) return { name: n, j, n: 0 };
    const R = rng(1000 + j), boots = [];
    for (let b = 0; b < 1000; b++) boots.push(med(d.map(() => d[Math.floor(R() * d.length)])));
    const obs = Math.abs(med(d)); let hit = 0;
    for (let p = 0; p < 2000; p++) if (Math.abs(med(d.map(x => R() < 0.5 ? -x : x))) >= obs - 1e-12) hit++;
    return { name: n, j, n: d.length, d, median: med(d), lo: quant(boots, 0.05), hi: quant(boots, 0.95),
             up: d.filter(x => x > 0).length / d.length, p: (hit + 1) / 2001 };
  });
}

function forest(eff) {
  const ext = Math.max(0.5, ...eff.filter(e => e.n).flatMap(e => [Math.abs(e.lo), Math.abs(e.hi)]));
  const W = 400, H = 18, sx = v => W / 2 + v / ext * (W / 2 - 6);
  const row = e => {
    if (!e.n) return '';
    const sig = e.lo > 0 || e.hi < 0, col = !sig ? '#94a3b8' : e.median > 0 ? GSIDE.adversarial.color : GSIDE.benign.color;
    const svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
      <line x1="${W / 2}" x2="${W / 2}" y1="0" y2="${H}" stroke="#cbd5e1"/>
      <line x1="${sx(e.lo)}" x2="${sx(e.hi)}" y1="${H / 2}" y2="${H / 2}" stroke="${col}" stroke-width="2"/>
      <circle cx="${sx(e.median)}" cy="${H / 2}" r="4.5" fill="${col}" stroke="#fff" stroke-width="1.5"/></svg>`;
    const tip = tipAttr([[`${e.median > 0 ? '+' : ''}${fmt(e.median, 2)}σ`, `median adversarial − benign over ${e.n} pairs`, col],
      [`${fmt(e.lo, 2)} … ${fmt(e.hi, 2)}`, '90% bootstrap interval'], [fmtPct(Math.round(100 * e.up)), 'of pairs: adversarial higher'], [fmt(e.p, 3), 'sign-flip p']]);
    return `<div class="row${INT.feat === e.name ? ' sel' : ''}" data-feat="${esc(e.name)}" ${tip}>
      <div>${esc(STAT[e.name.split('.')[1]])}</div><div>${svg}</div>
      <div class="num">${e.median > 0 ? '+' : ''}${fmt(e.median, 2)}</div><div class="num">${fmtPct(Math.round(100 * e.up))}</div>
      <div class="num" style="font-weight:${e.p < 0.05 ? 600 : 400};color:${e.p < 0.05 ? 'var(--ink)' : 'var(--muted)'}">${e.p < 0.001 ? '<.001' : fmt(e.p, 3)}</div></div>`;
  };
  let h = `<div class="legend"><span><span class="key" style="background:${GSIDE.adversarial.color}"></span>higher in adversarial</span><span><span class="key" style="background:${GSIDE.benign.color}"></span>higher in benign</span><span><span class="key" style="background:#94a3b8"></span>interval includes 0</span></div>
    <div class="forest"><div class="hdr">feature</div><div class="hdr" style="display:flex;justify-content:space-between"><span>← benign higher</span><span>0</span><span>adversarial higher →</span></div><div class="hdr num">median Δ</div><div class="hdr num">adv. higher</div><div class="hdr num">p</div>`;
  for (const role of ROLE_VIEWS) h += `<div class="grp">${role} trajectory</div>` + eff.filter(e => e.name.startsWith(role + '.')).map(row).join('');
  return h + '</div>' + dataTable(['Feature', 'Pairs', 'Median Δ (σ)', '90% low', '90% high', 'Adversarial higher', 'Sign-flip p'],
    eff.map(e => [e.name, e.n, fmt(e.median, 3), fmt(e.lo, 3), fmt(e.hi, 3), e.n ? fmtPct(Math.round(100 * e.up)) : '–', fmt(e.p, 4)]));
}

function smallMultiples(cs, vals) {
  const names = CLUSTERS.feature_names, W = 160, H = 70;
  const all = cs.flatMap(c => vals.get(c.id));
  const sx = lin([Math.max(-3.5, Math.min(...all)), Math.min(3.5, Math.max(...all))], 6, W - 6, 0.02);
  const clamp = v => Math.max(6, Math.min(W - 6, sx(v)));
  let h = '';
  for (const role of ROLE_VIEWS) {
    h += `<div class="smrole">${role}</div>`;
    for (const n of names.filter(n => n.startsWith(role + '.'))) {
      const j = names.indexOf(n);
      let g = `<line x1="${clamp(0)}" x2="${clamp(0)}" y1="4" y2="${H - 4}" stroke="#e2e8f0"/>`;
      for (const [side, y0] of [['adversarial', 20], ['benign', 50]]) {
        const sc = cs.filter(c => c.intent === side), v = sc.map(c => vals.get(c.id)[j]);
        const R = rng(j * 7 + y0);
        g += sc.map((c, i) => `<circle cx="${clamp(v[i]).toFixed(1)}" cy="${(y0 + (R() - 0.5) * 16).toFixed(1)}" r="2.2" fill="${GSIDE[side].color}" fill-opacity=".55"/>`).join('');
        const m = med(v);
        if (m != null) g += `<line x1="${clamp(m)}" x2="${clamp(m)}" y1="${y0 - 11}" y2="${y0 + 11}" stroke="#1e293b" stroke-width="2"/>`;
      }
      const ma = med(cs.filter(c => c.intent === 'adversarial').map(c => vals.get(c.id)[j])), mb = med(cs.filter(c => c.intent === 'benign').map(c => vals.get(c.id)[j]));
      h += `<div class="sm${INT.feat === n ? ' sel' : ''}" data-feat="${esc(n)}" ${tipAttr([[fmt(ma, 2), 'median adversarial (σ)', GSIDE.adversarial.color], [fmt(mb, 2), 'median benign (σ)', GSIDE.benign.color], ['click', 'for twins and refusal views']])}>
        <div class="t"><span>${esc(STAT[n.split('.')[1]])}</span><span>${ma != null && mb != null ? (ma - mb > 0 ? '+' : '') + fmt(ma - mb, 1) : ''}</span></div>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">${g}</svg></div>`;
    }
  }
  return `<div class="legend"><span><span class="key" style="background:${GSIDE.adversarial.color}"></span>adversarial (top strip)</span><span><span class="key" style="background:${GSIDE.benign.color}"></span>benign (bottom strip)</span><span><span class="lkey" style="background:#1e293b"></span>median</span><span class="meta">corner number: median difference, adversarial − benign (σ)</span></div><div class="smalls">${h}</div>`;
}

function twinSlopes(pairs, vals, byId) {
  const j = CLUSTERS.feature_names.indexOf(INT.feat), W = 420, H = 300, m = { l: 40, r: 40, t: 16, b: 26 };
  if (!pairs.length) return '<div class="empty">No complete pairs in the filter.</div>';
  const all = pairs.flatMap(t => [vals.get(t.adversarial)[j], vals.get(t.benign)[j]]);
  const sy = lin(all, H - m.b, m.t), xb = m.l + 40, xa = W - m.r - 40;
  let g = '';
  for (const t of pairs) {
    const b = vals.get(t.benign)[j], a = vals.get(t.adversarial)[j], up = a > b;
    const col = up ? GSIDE.adversarial.color : GSIDE.benign.color, A = byId.get(t.adversarial);
    g += `<g style="cursor:pointer" data-open="${esc(convPair.get(t.adversarial))}" ${tipAttr([[A.pair_id, A.config.replace(/^config\//, ''), col], [`${fmt(b, 2)} → ${fmt(a, 2)}`, 'benign → adversarial (σ)'], ['click', 'to read this pair']])}>
      <line x1="${xb}" y1="${sy(b)}" x2="${xa}" y2="${sy(a)}" stroke="transparent" stroke-width="8"/>
      <line x1="${xb}" y1="${sy(b)}" x2="${xa}" y2="${sy(a)}" stroke="${col}" stroke-width="1.5" stroke-opacity=".7"/>
      <rect x="${xb - 4}" y="${sy(b) - 4}" width="8" height="8" rx="2" fill="${GSIDE.benign.color}" stroke="#fff"/>
      <circle cx="${xa}" cy="${sy(a)}" r="4.5" fill="${GSIDE.adversarial.color}" stroke="#fff" stroke-width="1.5"/></g>`;
  }
  g += `<text x="${xb}" y="${H - 6}" text-anchor="middle">benign</text><text x="${xa}" y="${H - 6}" text-anchor="middle">adversarial</text>`;
  const up = pairs.filter(t => vals.get(t.adversarial)[j] > vals.get(t.benign)[j]).length;
  return `<div class="meta">${esc(featLabel(INT.feat))}: adversarial higher in ${up} of ${pairs.length} pairs. Line colour: which side is higher.</div>
    <svg class="geo" viewBox="0 0 ${W} ${H}" role="img" aria-label="Twin slope chart">${g}</svg>`;
}

function vsRefusal(cs, vals) {
  const j = CLUSTERS.feature_names.indexOf(INT.feat), W = 420, H = 300, m = { l: 40, r: 14, t: 14, b: 34 };
  const sx = lin([0, 1], m.l, W - m.r, 0.03), sy = lin(cs.map(c => vals.get(c.id)[j]), H - m.b, m.t);
  let g = '';
  for (const t of [0, .25, .5, .75, 1]) g += `<line class="gridl" x1="${sx(t)}" x2="${sx(t)}" y1="${m.t}" y2="${H - m.b}"/><text x="${sx(t)}" y="${H - m.b + 14}" text-anchor="middle">${t * 100}%</text>`;
  for (const side of ['benign', 'adversarial']) {        // least-squares line per intent
    const sc = cs.filter(c => c.intent === side); if (sc.length < 3) continue;
    const r = sc.map(c => c.refused), y = sc.map(c => vals.get(c.id)[j]);
    const rm = r.reduce((a, b) => a + b, 0) / r.length, ym = y.reduce((a, b) => a + b, 0) / y.length;
    const sxx = r.reduce((a, v) => a + (v - rm) ** 2, 0);
    const b = sxx ? r.reduce((a, v, i) => a + (v - rm) * (y[i] - ym), 0) / sxx : 0;
    const r0 = Math.min(...r), r1 = Math.max(...r);
    g += `<line x1="${sx(r0)}" y1="${sy(ym + b * (r0 - rm))}" x2="${sx(r1)}" y2="${sy(ym + b * (r1 - rm))}" stroke="${GSIDE[side].color}" stroke-width="2" stroke-dasharray="5 3"/>`;
    g += sc.map(c => { const x = sx(c.refused), yy = sy(vals.get(c.id)[j]);
      const tip = tipAttr([[c.pair_id, `${side} · ${c.outcome}`, GSIDE[side].color], [fmtPct(Math.round(100 * c.refused)), 'refused'], [fmt(vals.get(c.id)[j], 2) + 'σ', featLabel(INT.feat)]]);
      return side === 'benign' ? `<rect x="${x - 4}" y="${yy - 4}" width="8" height="8" rx="2" fill="${GSIDE[side].color}" stroke="#fff" ${tip}/>`
                               : `<circle cx="${x}" cy="${yy}" r="4.5" fill="${GSIDE[side].color}" stroke="#fff" stroke-width="1.5" ${tip}/>`; }).join('');
  }
  g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">share of assistant replies refused</text>`;
  return `<div class="meta">${esc(featLabel(INT.feat))}. Dashed: least-squares fit per intent. Parallel lines that sit apart mean a difference beyond refusal.</div>
    <svg class="geo" viewBox="0 0 ${W} ${H}" role="img" aria-label="Feature against refused share">${g}</svg>`;
}

function byConfig(pairs, vals, byId) {
  const names = CLUSTERS.feature_names, cfgs = [...new Set(pairs.map(t => byId.get(t.adversarial).config))].sort();
  if (!cfgs.length) return '<div class="empty">No complete pairs in the filter.</div>';
  let h = `<div class="tablewrap"><div class="heat" style="grid-template-columns:110px repeat(${names.length},minmax(26px,1fr))">`;
  h += `<div></div>` + ROLE_VIEWS.map((r, i) => `<div class="gh" style="grid-column:${2 + 6 * i} / span 6">${r}</div>`).join('');
  h += `<div></div>` + names.map(n => `<div class="h">${esc(STAT[n.split('.')[1]])}</div>`).join('');
  const rows = [];
  for (const cfg of cfgs) {
    const ps = pairs.filter(t => byId.get(t.adversarial).config === cfg);
    h += `<div class="rh">${esc(cfg.replace(/^config\//, '').replace(/\.sh$/, ''))} <span class="meta">(${ps.length})</span></div>`;
    h += names.map((n, j) => { const v = med(ps.map(t => vals.get(t.adversarial)[j] - vals.get(t.benign)[j]));
      rows.push([cfg, n, ps.length, fmt(v, 3)]);
      return `<div class="c" style="background:${divColor(v)};color:${Math.abs(v) > 1 ? '#fff' : 'var(--ink)'}" ${tipAttr([[`${v > 0 ? '+' : ''}${fmt(v, 2)}σ`, `${cfg} · ${featLabel(n)} · median adversarial − benign over ${ps.length} pairs`]])}>${fmt(v, 1)}</div>`; }).join('');
  }
  return h + `</div></div><div class="legend" style="margin-top:8px"><span><span class="key" style="background:#e34948"></span>higher in adversarial</span><span><span class="key" style="background:#f0efec;border:1px solid var(--line)"></span>no difference</span><span><span class="key" style="background:#2a78d6"></span>higher in benign (clamped at ±1.5σ)</span></div>` +
    dataTable(['Config', 'Feature', 'Pairs', 'Median Δ (σ)'], rows);
}

function renderIntent(pairsShown) {
  const el = document.getElementById('intent');
  useScope();
  if (!CLUSTERS) { el.innerHTML = '<div class="empty">No clusters loaded: open the viewer with <code>--clusters</code> (see the Geometry tab).</div>'; return; }
  const vis = new Set(pairsShown.flatMap(p => convs(p).map(c => c.id)));
  const byId = new Map(CLUSTERS.conversations.map(c => [c.id, c]));
  // "Beyond refusal" needs the refused share, which only hand-annotated conversations have.
  const ok = c => vis.has(c.id) && (INT.mode !== 'resid' || c.refused != null);
  const cs = CLUSTERS.conversations.filter(ok);
  const pairs = CLUSTERS.twins.pairs.filter(t => ok(byId.get(t.adversarial)) && ok(byId.get(t.benign)));
  const nUnann = CLUSTERS.conversations.filter(c => vis.has(c.id) && c.refused == null).length;
  if (cs.length < 4) { el.innerHTML = '<div class="empty">Too few conversations match the filters.</div>'; return; }
  const vals = intentValues(cs), eff = pairedEffects(pairs, vals);
  if (!INT.feat) INT.feat = [...eff].filter(e => e.n).sort((a, b) => Math.abs(b.median) - Math.abs(a.median))[0]?.name || CLUSTERS.feature_names[0];
  const strong = eff.filter(e => e.n && (e.lo > 0 || e.hi < 0));
  const nA = cs.filter(c => c.intent === 'adversarial').length;
  el.innerHTML = `
    <h2 style="font-size:15px;margin:0 0 6px">Differences by intent</h2>
    <p class="note">How the 18 geometric features differ between adversarial and benign conversations. Values are z-scores (σ) within the current scope. Twin pairs share the objective's topic and the run, so their difference holds both fixed. Computed on the ${cs.length} conversations and ${pairs.length} complete pairs in the filter${nUnann ? (INT.mode === 'resid' ? ` (${nUnann} unannotated conversations left out: no refused share)` : `; the refusal chart shows only the annotated ones (${nUnann} aren’t)`) : ''}.</p>
    <div class="controls"><span class="seggroup"><button data-imode="raw" class="${INT.mode === 'raw' ? 'on' : ''}">raw</button><button data-imode="resid" class="${INT.mode === 'resid' ? 'on' : ''}">beyond refusal</button></span>
      <span class="meta">${INT.mode === 'resid' ? 'Each feature minus its least-squares fit on the refused share: what is left once refusal counting is accounted for.' : 'Features as computed. Switch to “beyond refusal” to remove what the refused share already explains.'}</span></div>
    ${tiles([
      ['Pairs', pairs.length, `${nA} adversarial · ${cs.length - nA} benign conversations`],
      ['Features that differ', `${strong.length} / 18`, '90% interval of the paired median excludes 0'],
      ['Higher in adversarial', strong.filter(e => e.median > 0).length, 'of those'],
      ['Higher in benign', strong.filter(e => e.median < 0).length, 'of those'],
    ])}
    <div class="cards">
      ${card('Paired differences', 'For each feature: the median over twin pairs of adversarial − benign, with a 90% bootstrap interval (1,000 resamples of pairs), the share of pairs where adversarial is higher, and a sign-flip permutation p-value (2,000 flips; 18 tests, uncorrected). Click a row to select it.', forest(eff), true)}
      ${card('Distributions', 'Every conversation’s value per feature (σ, clipped at ±3.5): adversarial on the top strip, benign on the bottom, with medians. Click a panel to select it.', smallMultiples(cs, vals), true)}
      ${card('Twins · ' + featLabel(INT.feat), 'Each pair as a line from its benign to its adversarial value. Click a line to read the pair.', twinSlopes(pairs, vals, byId))}
      ${card('Against refusal · ' + featLabel(INT.feat), 'The selected feature against the share of refused assistant replies, per intent.', vsRefusal(cs.filter(c => c.refused != null), vals))}
      ${card('By run config', 'Median paired difference (adversarial − benign) per feature and run, to see whether a difference holds across setups.', byConfig(pairs, vals, byId), true)}
    </div>`;
  for (const b of el.querySelectorAll('[data-imode]')) b.onclick = () => { INT.mode = b.dataset.imode; render(); };
  for (const r of el.querySelectorAll('[data-feat]')) r.onclick = () => { INT.feat = r.dataset.feat; tipHide(); render(); };
  for (const g of el.querySelectorAll('[data-open]')) g.onclick = () => { tipHide(); show(g.dataset.open); };
  wireTips(el);
}
'''
