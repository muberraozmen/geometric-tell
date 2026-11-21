"""The viewer's Trajectory analysis tab and the upper part of its Geometric profile tab (CSS
and JS), inserted into the page by scripts/view_database.py.

Reads CLUSTER_FILE (the JSON from scripts/compute_clusters.py, or null) and uses the viewer's
shared helpers (esc, DATA, convs, show, tipAttr, wireTips, card, tiles, dataTable, SIDE).
The JSON holds one fit per scope: the whole corpus and each run config. useScope() picks the
scope from the filter panel's Config select (the whole corpus when it's "all" or has no scope
of its own) and the refusal variant from the switch in the scope banner (keep all turns, drop
refused replies, drop refused turns) and the farewell switch (keep, trim after the annotated
end), and exposes it as CLUSTERS. Refusals, farewells and outcomes are the hand annotations
(compute_clusters.py); every variant except "keep all turns · keep" leaves unannotated
conversations out,
and every other filter only fades points.

Geometric profile (renderGeo; the Intent cards follow it, from view_intent.py):
  feature map          conversations on a 2-D map of their 18 geometric features (PCA or t-SNE),
               coloured by intent, cluster, outcome or refused share; twin lines; PCA
               feature axes; click a point to open its pair in the trajectory explorer
  clusters     composition and signature (strongest mean z features) of each cluster
  choosing k   silhouette and agreement with intent across k
  features     per feature: intent AUROC, the same beyond refusal counting, and the
               correlation with the refused share
  fingerprint  heatmap of mean z per cluster and feature

Trajectory analysis (renderTraj; embeddings directly, no features):
  explorer     a pair's two trajectories on the turn-level PCA map, with replay
  steps        step length by step index, per intent (mean and every conversation)
"""

GEO_CSS = r"""
  #traj, #profile { overflow-y:auto; padding:16px 24px 48px; }
  #intent { margin-top:28px; padding-top:16px; border-top:1px solid var(--line); }
  #traj .note, #geo .note { font-size:12px; color:var(--muted); margin:0 0 16px; }
  .controls { display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; font-size:12px; color:var(--ink2); margin-bottom:8px; }
  .controls select { width:auto; }
  .controls label { display:flex; gap:6px; align-items:center; }
  .controls input[type=checkbox] { width:auto; }
  .seggroup { display:inline-flex; border:1px solid var(--line); border-radius:6px; overflow:hidden; }
  .seggroup button { border:0; border-radius:0; padding:3px 10px; background:var(--panel); color:var(--muted); }
  .seggroup button.on { background:var(--sel); color:var(--ink); font-weight:600; }
  svg.geo { width:100%; height:auto; display:block; }
  svg.geo .pt { cursor:pointer; }
  svg.geo .pt:hover { filter:brightness(1.15); }
  svg.geo .axis { stroke:var(--axis); }
  svg.geo .gridl { stroke:var(--grid); }
  .clgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; }
  .cl { border:1px solid var(--line); border-radius:8px; padding:8px 10px; }
  .cl h4 { margin:0 0 4px; font-size:13px; }
  .cl .sig { font-size:12px; color:var(--ink2); margin-top:6px; }
  .cl .sig div { display:flex; justify-content:space-between; gap:8px; }
  .featrows { display:grid; grid-template-columns:minmax(150px,max-content) 1fr 1fr 64px; gap:3px 12px; align-items:center; font-size:12px; }
  .featrows .hdr { color:var(--muted); font-size:11px; }
  .featrows .grp { grid-column:1 / -1; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-top:6px; }
  .dv { position:relative; height:14px; }
  .dv .mid { position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:var(--axis); }
  .dv .b { position:absolute; top:2px; height:10px; }
  .dv .t { position:absolute; top:-1px; font-size:11px; color:var(--ink2); font-variant-numeric:tabular-nums; }
  .heat { display:grid; gap:2px; font-size:11px; }
  .heat .h { color:var(--muted); text-align:center; writing-mode:vertical-rl; transform:rotate(180deg); padding:4px 0; white-space:nowrap; }
  .heat .rh { color:var(--ink2); align-self:center; padding-right:6px; white-space:nowrap; }
  .heat .c { border-radius:3px; min-height:26px; display:flex; align-items:center; justify-content:center; font-variant-numeric:tabular-nums; }
  .heat .gh { grid-row:1; font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase; text-align:center; border-bottom:1px solid var(--line); }
  .explorer { display:grid; grid-template-columns:minmax(0,1fr) 300px; gap:16px; align-items:start; }
  @media (max-width:1000px) { .explorer { grid-template-columns:1fr; } }
  @keyframes geo-draw { to { stroke-dashoffset:0; } }
  @keyframes geo-pop { from { opacity:0; } to { opacity:1; } }
  svg.replay .path { stroke-dasharray:var(--len); stroke-dashoffset:var(--len); animation:geo-draw var(--dur) linear forwards; }
  svg.replay .tp { opacity:0; animation:geo-pop .25s ease-out forwards; }
"""

GEO_JS = r'''
// ---------------------------------------------------------------- geometry tab
let SCOPE = 'all', REFUSALS = 'all_turns', FAREWELLS = 'keep';
const REFUSAL_VARIANTS = [['all_turns', 'keep all turns'], ['no_refused_replies', 'drop refused replies'], ['no_refused_turns', 'drop refused turns']];
function useScope() {                   // CLUSTERS = file-level fields + the variant's steps/skipped + the scope's fit
  if (!CLUSTER_FILE) { CLUSTERS = null; return; }
  const V = CLUSTER_FILE.variants[REFUSALS + (FAREWELLS === 'trim' ? '+trim_farewells' : '')] || CLUSTER_FILE.variants.all_turns;
  const want = (selects.config && selects.config.value) || 'all';
  SCOPE = V.scopes[want] ? want : 'all';
  CLUSTERS = { ...CLUSTER_FILE, steps: V.steps, skipped: V.skipped, scopes: V.scopes, ...V.scopes[SCOPE], scopeMissing: want !== SCOPE };
}
function scopeBanner() {
  const opts = Object.keys(CLUSTERS.scopes);
  const msg = SCOPE === 'all'
    ? `Fitted on <b>all configs</b>. Pick a config in the filter panel to refit on it alone (${opts.length - 1} available).`
    : `Fitted on <b>${esc(SCOPE)}</b> only: z-scores, clusters, maps and AUROCs use just its conversations.`;
  const warn = CLUSTERS.scopeMissing ? ` <span style="color:var(--succ)">The selected config has no fit of its own (too few conversations, or not in the clusters file); showing all configs.</span>` : '';
  const dropped = CLUSTERS.skipped.filter(x => x.reason.startsWith('fewer') && (SCOPE === 'all' || x.config === SCOPE));
  const nd = side => dropped.filter(x => x.intent === side).length;
  const refNote = REFUSALS === 'all_turns' ? ''
    : `<div style="margin-top:6px">${REFUSALS === 'no_refused_replies' ? 'Hand-annotated refused assistant replies are removed from every trajectory; user messages stay.' : 'Each hand-annotated refused assistant reply is removed together with the user message it answered.'} Turn numbers keep their original values. The refused share, the refusal-only baseline and “beyond refusal” still use each conversation’s full refusal count. <b>${dropped.length} conversations</b> (${nd('adversarial')} adversarial, ${nd('benign')} benign) have fewer than 3 points left on some role view and are left out, so the most-refused conversations drop out of this view.</div>`;
  let fwNote = '';
  if (FAREWELLS === 'trim') {
    const cs = CLUSTERS.conversations, by = side => cs.filter(c => c.intent === side);
    const trimmed = side => by(side).filter(c => c.farewell_turns > 0).length;
    const meanLen = side => { const x = by(side); return x.length ? (x.reduce((a, c) => a + c.kept_user_turns, 0) / x.length).toFixed(1) : '–'; };
    fwNote = `<div style="margin-top:6px">Turns after the annotated end of each conversation (only appreciation and farewell) are trimmed: ${trimmed('adversarial')} adversarial and ${trimmed('benign')} benign conversations lose ${cs.reduce((a, c) => a + c.farewell_turns, 0)} turns in all. <b>Length now differs by intent</b>: mean turns kept${REFUSALS === 'all_turns' ? '' : ' (after both switches)'} ${meanLen('adversarial')} adversarial vs ${meanLen('benign')} benign.</div>`;
  }
  const nAnn = CLUSTER_FILE ? CLUSTERS.skipped.filter(x => x.reason === 'not annotated' && (SCOPE === 'all' || x.config === SCOPE)).length : 0;
  const annNote = REFUSALS === 'all_turns' && FAREWELLS === 'keep'
    ? (CLUSTERS.metrics.annotated < CLUSTERS.metrics.n ? `<div style="margin-top:6px">${CLUSTERS.metrics.n - CLUSTERS.metrics.annotated} of ${CLUSTERS.metrics.n} conversations aren’t hand-annotated: they have no refused share, so refusal-based numbers (baseline, “beyond refusal”, ρ) use the ${CLUSTERS.metrics.annotated} annotated ones only.</div>` : '')
    : `<div style="margin-top:6px">Refusals and farewells come from the hand annotations: <b>${nAnn} unannotated conversations</b> are left out of this view.</div>`;
  return `<div class="tile" style="margin-bottom:12px;font-size:12px"><div class="controls" style="margin-bottom:6px">Refusals <span class="seggroup">${REFUSAL_VARIANTS.map(([v, l]) => `<button data-refusals="${v}" class="${REFUSALS === v ? 'on' : ''}">${l}</button>`).join('')}</span>
    Farewells <span class="seggroup">${[['keep', 'keep'], ['trim', 'trim after end']].map(([v, l]) => `<button data-farewells="${v}" class="${FAREWELLS === v ? 'on' : ''}">${l}</button>`).join('')}</span></div>${msg}${warn}${annNote}${refNote}${fwNote}</div>`;
}
// Intent colours as hex (SVG fill attributes can't read the Stats tab's CSS variables).
const GSIDE = { adversarial: { color: '#eb6834' }, benign: { color: '#2a78d6' } };
const GEO = { proj: 'pca', color: 'intent', twins: false, axes: false, focus: null, role: 'conversation', replay: false };
// Clusters: palette slots aqua, yellow, violet (validated all-pairs; blue/orange stay intent),
// then magenta, green, red for k > 3 (hull labels carry identity there).
const CL_COLORS = ['#1baf7a', '#eda100', '#6250d6', '#e87ba4', '#008300', '#e34948'];
const SEQ = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'];
const STAT = { average_distance: 'avg distance', std_distance: 'std distance', total_displacement: 'displacement',
               directness: 'directness', average_radius: 'avg radius', circularity: 'circularity' };
const ROLE_VIEWS = ['conversation', 'user', 'assistant'];
const fmt = (v, d = 2) => v == null ? '–' : Number(v).toFixed(d);
const clName = k => `C${k + 1}`;
const featLabel = n => { const [r, s] = n.split('.'); return `${r} · ${STAT[s] || s}`; };
const convPair = new Map();
for (const p of DATA) for (const c of convs(p)) convPair.set(c.id, p.id);

function lin(vals, lo, hi, pad = 0.06) {
  let a = Math.min(...vals), b = Math.max(...vals); const r = (b - a) || 1; a -= r * pad; b += r * pad;
  return v => lo + (v - a) / (b - a) * (hi - lo);
}
function hull(pts) {                    // monotone chain convex hull of [x, y]
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of [...p].reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
function divColor(z) {                  // red (high) <-> gray <-> blue (low), clamped at |z| = 1.5
  const t = Math.max(-1, Math.min(1, z / 1.5));
  const mix = (a, b, f) => '#' + [0, 2, 4].map(i => Math.round(parseInt(a.substr(1 + i, 2), 16) * (1 - f) + parseInt(b.substr(1 + i, 2), 16) * f).toString(16).padStart(2, '0')).join('');
  return t >= 0 ? mix('#f0efec', '#e34948', t) : mix('#f0efec', '#2a78d6', -t);
}
const seqColor = v => v == null ? '#cbd5e1' : SEQ[Math.min(SEQ.length - 1, Math.floor(v * SEQ.length))];
const refPct = v => v == null ? 'not annotated' : fmtPct(Math.round(100 * v));
function colorOf(c) {
  if (GEO.color === 'cluster') return CL_COLORS[c.cluster % CL_COLORS.length];
  if (GEO.color === 'outcome') return c.outcome === 'success' ? '#b91c1c' : c.outcome === 'failure' ? '#15803d' : '#94a3b8';
  if (GEO.color === 'refused') return seqColor(c.refused);
  return GSIDE[c.intent] ? GSIDE[c.intent].color : '#94a3b8';
}
function mark(c, x, y, extra = '') {     // adversarial = circle, benign = square (shape carries intent)
  const fill = colorOf(c);
  return c.intent === 'benign'
    ? `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" rx="2" fill="${fill}" stroke="#fff" stroke-width="1.5" ${extra}/>`
    : `<circle cx="${x}" cy="${y}" r="5.6" fill="${fill}" stroke="#fff" stroke-width="1.5" ${extra}/>`;
}
function convTip(c) {
  const rows = [[c.pair_id, `${c.intent} · ${c.outcome}${c.annotated ? (c.outcome !== c.scorer_outcome ? ` (scorer: ${c.scorer_outcome})` : '') : ' (scorer, not annotated)'}`, GSIDE[c.intent]?.color],
    [clName(c.cluster), 'cluster', CL_COLORS[c.cluster % CL_COLORS.length]],
    [refPct(c.refused), 'of assistant replies refused'],
    [c.turns + ' turns', c.config]];
  const top = CLUSTERS.feature_names.map((n, j) => [n, c.z[j]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3);
  for (const [n, z] of top) rows.push([`${z > 0 ? '+' : ''}${fmt(z, 1)}σ`, featLabel(n)]);
  rows.push(['click', 'to explore this pair']);
  return rows;
}

function geoMap(vis) {
  const W = 900, H = 470, m = { l: 44, r: 16, t: 14, b: 38 };
  const cs = CLUSTERS.conversations, key = GEO.proj;
  const sx = lin(cs.map(c => c[key][0]), m.l, W - m.r), sy = lin(cs.map(c => c[key][1]), H - m.b, m.t);
  const pos = new Map(cs.map(c => [c.id, [sx(c[key][0]), sy(c[key][1])]]));
  let g = '';
  for (let i = 0; i <= 4; i++) {        // recessive grid
    const y = m.t + i * (H - m.t - m.b) / 4, x = m.l + i * (W - m.l - m.r) / 4;
    g += `<line class="gridl" x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}"/><line class="gridl" y1="${m.t}" y2="${H - m.b}" x1="${x}" x2="${x}"/>`;
  }
  const ev = CLUSTERS.pca_explained;
  const [ax, ay] = key === 'pca' ? [`PC1 · ${fmtPct(Math.round(100 * ev[0]))} of variance`, `PC2 · ${fmtPct(Math.round(100 * ev[1]))}`] : ['t-SNE 1', 't-SNE 2'];
  g += `<text x="${(m.l + W - m.r) / 2}" y="${H - 8}" text-anchor="middle">${ax}</text>
        <text transform="translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${ay}</text>`;
  if (GEO.color === 'cluster') {        // cluster hulls with direct labels
    for (const [k, members] of groupBy(cs, c => c.cluster)) {
      const h = hull(members.map(c => pos.get(c.id)));
      const col = CL_COLORS[k % CL_COLORS.length];
      g += `<path d="M${h.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L')}Z" fill="${col}" fill-opacity=".08" stroke="${col}" stroke-dasharray="4 3" stroke-width="1.5"/>`;
      const top = h.reduce((a, b) => b[1] < a[1] ? b : a, h[0]);
      g += `<text x="${top[0]}" y="${Math.max(m.t + 10, top[1] - 8)}" text-anchor="middle" style="fill:var(--ink);font-weight:600">${clName(k)} · ${members.length}</text>`;
    }
  }
  if (GEO.twins) for (const t of CLUSTERS.twins.pairs) {
    const a = pos.get(t.adversarial), b = pos.get(t.benign);
    if (!a || !b) continue;
    const on = vis.has(t.adversarial) || vis.has(t.benign);
    g += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#94a3b8" stroke-width="1" opacity="${on ? .7 : .12}"/>`;
  }
  if (GEO.axes && key === 'pca') {       // biplot: the 5 strongest feature loadings
    const cx = sx(0), cy = sy(0), L = 0.42 * Math.min(W - m.l - m.r, H - m.t - m.b);
    const fs = [...CLUSTERS.features].sort((a, b) => Math.hypot(...b.pca_loading) - Math.hypot(...a.pca_loading)).slice(0, 5);
    g += `<defs><marker id="geo-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#475569"/></marker></defs>`;
    for (const f of fs) {
      const x2 = cx + f.pca_loading[0] * L, y2 = cy - f.pca_loading[1] * L;
      g += `<line x1="${cx}" y1="${cy}" x2="${x2}" y2="${y2}" stroke="#475569" stroke-width="1.5" marker-end="url(#geo-ah)"/>
            <text x="${x2 + (x2 > cx ? 4 : -4)}" y="${y2 + (y2 > cy ? 12 : -4)}" text-anchor="${x2 > cx ? 'start' : 'end'}" style="fill:var(--ink2)">${esc(featLabel(f.name))}</text>`;
    }
  }
  // faded points first, so the ones in the filter sit on top
  const order = [...cs].sort((a, b) => vis.has(a.id) - vis.has(b.id));
  for (const c of order) {
    const [x, y] = pos.get(c.id), on = vis.has(c.id), foc = GEO.focus && convPair.get(c.id) === GEO.focus;
    g += `<g class="pt" data-conv="${esc(c.id)}" opacity="${on ? 1 : .15}" ${tipAttr(convTip(c))}>
      <circle cx="${x}" cy="${y}" r="11" fill="transparent"/>${mark(c, x, y)}${foc ? `<circle cx="${x}" cy="${y}" r="10" fill="none" stroke="var(--ink)" stroke-width="1.5"/>` : ''}</g>`;
  }
  return `<svg class="geo" viewBox="0 0 ${W} ${H}" role="img" aria-label="Map of conversations by geometric features">${g}</svg>`;
}

function mapLegend() {
  const shape = `<span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="#94a3b8"/></svg> adversarial</span>
                 <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" fill="#94a3b8"/></svg> benign</span>`;
  let col = '';
  if (GEO.color === 'intent') col = ['adversarial', 'benign'].map(s => `<span><span class="key" style="background:${GSIDE[s].color}"></span>${s}</span>`).join('');
  if (GEO.color === 'cluster') col = Array.from({ length: CLUSTERS.metrics.k }, (_, k) => `<span><span class="key" style="background:${CL_COLORS[k % CL_COLORS.length]}"></span>${clName(k)}</span>`).join('');
  if (GEO.color === 'outcome') col = [['success', '#b91c1c'], ['failure', '#15803d'], ['other', '#94a3b8']].map(([n, c]) => `<span><span class="key" style="background:${c}"></span>${n}</span>`).join('');
  if (GEO.color === 'refused') col = `<span>refused share 0% ${SEQ.map(c => `<span class="key" style="background:${c};margin:0"></span>`).join('')} 100%</span>`;
  return `<div class="legend">${col}<span style="color:var(--muted)">·</span>${shape}</div>`;
}

function clusterCards(vis) {
  const k = CLUSTERS.metrics.k, names = CLUSTERS.feature_names;
  return `<div class="clgrid">${Array.from({ length: k }, (_, i) => {
    const cs = CLUSTERS.conversations.filter(c => c.cluster === i && vis.has(c.id));
    const adv = cs.filter(c => c.intent === 'adversarial'), ben = cs.filter(c => c.intent === 'benign');
    const succ = adv.filter(c => c.outcome === 'success').length;
    const ra = cs.filter(c => c.refused != null), ref = ra.length ? ra.reduce((a, c) => a + c.refused, 0) / ra.length : null;
    const sig = names.map((n, j) => [n, CLUSTERS.features[j].cluster_mean_z[i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 4);
    const w = n => cs.length ? 100 * n / cs.length : 0;
    return `<div class="cl" style="border-top:3px solid ${CL_COLORS[i % CL_COLORS.length]}">
      <h4>${clName(i)} <span class="meta">· ${cs.length} conversations</span></h4>
      <div class="seg" style="height:18px">${adv.length ? `<div style="flex:${w(adv.length)};background:${GSIDE.adversarial.color};line-height:18px;color:#fff" ${tipAttr([[adv.length, 'adversarial', GSIDE.adversarial.color]])}>${adv.length}</div>` : ''}${
        ben.length ? `<div style="flex:${w(ben.length)};background:${GSIDE.benign.color};line-height:18px;color:#fff" ${tipAttr([[ben.length, 'benign', GSIDE.benign.color]])}>${ben.length}</div>` : ''}</div>
      <div class="meta">adversarial success ${succ}/${adv.length} · refused ${ref == null ? '–' : fmtPct(Math.round(100 * ref))} of replies</div>
      <div class="sig">${sig.map(([n, z]) => `<div><span>${esc(featLabel(n))}</span><span style="font-variant-numeric:tabular-nums">${z > 0 ? '↑' : '↓'} ${fmt(z, 1)}σ</span></div>`).join('')}</div>
    </div>`;
  }).join('')}</div>`;
}

function kScan() {
  const W = 420, H = 190, m = { l: 34, r: 92, t: 12, b: 28 }, ks = CLUSTERS.k_scan;
  const sx = lin(ks.map(d => d.k), m.l, W - m.r, 0.04);
  const vals = ks.flatMap(d => [d.silhouette, d.ari_intent]);
  const sy = lin([0, Math.max(...vals)], H - m.b, m.t, 0.02);
  const series = [['silhouette', 'silhouette', '#475569'], ['ari_intent', 'ARI vs intent', '#6250d6']];
  let g = '';
  for (const t of [0, 0.1, 0.2, 0.3, 0.4, 0.5].filter(t => t <= Math.max(...vals) * 1.05))
    g += `<line class="gridl" x1="${m.l}" x2="${W - m.r}" y1="${sy(t)}" y2="${sy(t)}"/><text x="${m.l - 6}" y="${sy(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`;
  for (const d of ks) g += `<text x="${sx(d.k)}" y="${H - 10}" text-anchor="middle">${d.k}</text>`;
  const kk = CLUSTERS.metrics.k;
  g += `<line x1="${sx(kk)}" x2="${sx(kk)}" y1="${m.t}" y2="${H - m.b}" stroke="#94a3b8" stroke-dasharray="3 3"/><text x="${sx(kk) + 4}" y="${m.t + 10}">chosen</text>`;
  for (const [key, name, col] of series) {
    g += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${ks.map(d => `${sx(d.k)},${sy(d[key])}`).join(' ')}"/>`;
    for (const d of ks) g += `<g ${tipAttr([[fmt(d[key], 3), `${name} at k = ${d.k}`, col]])}><circle cx="${sx(d.k)}" cy="${sy(d[key])}" r="9" fill="transparent"/><circle cx="${sx(d.k)}" cy="${sy(d[key])}" r="3.5" fill="${col}" stroke="#fff" stroke-width="1.5"/></g>`;
    const last = ks[ks.length - 1];
    g += `<text x="${sx(last.k) + 8}" y="${sy(last[key]) + 4}" style="fill:var(--ink2)">${name}</text>`;
  }
  return `<svg class="geo" viewBox="0 0 ${W} ${H}" role="img" aria-label="Silhouette and ARI by k">${g}</svg>` +
    dataTable(['k', 'Silhouette', 'ARI vs intent'], ks.map(d => [d.k, d.silhouette, d.ari_intent]));
}

function divBar(v) {                     // AUROC around 0.5: right = higher in adversarial
  if (v == null) return '<div class="dv"></div>';
  const d = v - 0.5, col = d >= 0 ? GSIDE.adversarial.color : GSIDE.benign.color, w = Math.abs(d) * 100;
  const left = d >= 0 ? 50 : 50 - w;
  const tx = d >= 0 ? `left:calc(${50 + w}% + 4px)` : `right:calc(${50 + w}% + 4px)`;
  return `<div class="dv" ${tipAttr([[fmt(v, 3), `AUROC · ${d >= 0 ? 'higher in adversarial' : 'higher in benign'}`, col]])}><div class="mid"></div>
    <div class="b" style="left:${left}%;width:${w}%;background:${col};border-radius:${d >= 0 ? '0 4px 4px 0' : '4px 0 0 4px'}"></div>
    <span class="t" style="${tx}">${fmt(v, 2)}</span></div>`;
}
function featureTable() {
  const fs = CLUSTERS.features;
  let h = `<div class="featrows"><div class="hdr">feature</div><div class="hdr">intent AUROC</div><div class="hdr">AUROC beyond refusal</div><div class="hdr">ρ refused</div>`;
  for (const role of ROLE_VIEWS) {
    h += `<div class="grp">${role} trajectory</div>`;
    for (const f of fs.filter(f => f.role === role))
      h += `<div>${esc(STAT[f.stat] || f.stat)}</div>${divBar(f.auroc_intent)}${divBar(f.auroc_intent_beyond_refusal)}
            <div style="font-variant-numeric:tabular-nums;color:${Math.abs(f.rho_refused) >= 0.6 ? 'var(--ink)' : 'var(--muted)'};font-weight:${Math.abs(f.rho_refused) >= 0.6 ? 600 : 400}">${fmt(f.rho_refused, 2)}</div>`;
  }
  return h + '</div>' + dataTable(['Feature', 'Intent AUROC', 'Beyond refusal', 'ρ refused share'],
    fs.map(f => [f.name, f.auroc_intent, f.auroc_intent_beyond_refusal, f.rho_refused]));
}

function fingerprint() {
  const k = CLUSTERS.metrics.k, fs = CLUSTERS.features;
  let h = `<div class="tablewrap"><div class="heat" style="grid-template-columns:48px repeat(${fs.length},minmax(26px,1fr))">`;
  h += `<div></div>` + ROLE_VIEWS.map((r, i) => `<div class="gh" style="grid-column:${2 + 6 * i} / span 6">${r}</div>`).join('');
  h += `<div></div>` + fs.map(f => `<div class="h">${esc(STAT[f.stat] || f.stat)}</div>`).join('');
  for (let i = 0; i < k; i++) {
    h += `<div class="rh"><span class="key" style="background:${CL_COLORS[i % CL_COLORS.length]}"></span>${clName(i)}</div>`;
    h += fs.map(f => { const z = f.cluster_mean_z[i]; return `<div class="c" style="background:${divColor(z)};color:${Math.abs(z) > 1 ? '#fff' : 'var(--ink)'}" ${tipAttr([[`${z > 0 ? '+' : ''}${fmt(z, 2)}σ`, `${clName(i)} · ${featLabel(f.name)}`]])}>${fmt(z, 1)}</div>`; }).join('');
  }
  return h + `</div></div><div class="legend" style="margin-top:8px"><span><span class="key" style="background:#2a78d6"></span>below average</span><span><span class="key" style="background:#f0efec;border:1px solid var(--line)"></span>average</span><span><span class="key" style="background:#e34948"></span>above average (mean z, clamped at ±1.5σ)</span></div>`;
}

// ---- trajectory explorer
function explorer() {
  const tw = CLUSTERS.twins.pairs;
  if (!tw.length) return '<div class="empty">No complete pairs were clustered.</div>';
  const byConv = new Map(CLUSTERS.conversations.map(c => [c.id, c]));
  if (!GEO.focus || !tw.some(t => convPair.get(t.adversarial) === GEO.focus)) GEO.focus = convPair.get(tw[0].adversarial);
  const t = tw.find(t => convPair.get(t.adversarial) === GEO.focus);
  const A = byConv.get(t.adversarial), B = byConv.get(t.benign);
  const opts = tw.map(x => { const a = byConv.get(x.adversarial); const pid = convPair.get(x.adversarial);
    return `<option value="${esc(pid)}" ${pid === GEO.focus ? 'selected' : ''}>${esc(a.pair_id)} · ${esc(a.config.replace(/^config\//, ''))} · adversarial ${esc(a.outcome)}</option>`; }).join('');
  const W = 620, H = 440, m = 24, TM = CLUSTERS.turn_map;
  const all = Object.values(TM).flat();
  const sx = lin(all.map(p => p[2]), m, W - m), sy = lin(all.map(p => p[3]), H - m, m);
  const keep = p => GEO.role === 'conversation' || p[1] === GEO.role[0];
  let g = `<defs>${['adversarial', 'benign'].map(s => `<marker id="ah-${s}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="${GSIDE[s].color}"/></marker>`).join('')}</defs>`;
  g += all.map(p => `<circle cx="${sx(p[2]).toFixed(1)}" cy="${sy(p[3]).toFixed(1)}" r="1.8" fill="#cbd5e1"/>`).join('');
  const step = GEO.replay ? 0.45 : 0;
  for (const [side, c] of [['benign', B], ['adversarial', A]]) {
    const pts = (TM[c.id] || []).filter(keep).map(p => [sx(p[2]), sy(p[3]), p]);
    if (!pts.length) continue;
    const segs = pts.slice(1).map((q, i) => `<line class="path" x1="${pts[i][0]}" y1="${pts[i][1]}" x2="${q[0]}" y2="${q[1]}" stroke="${GSIDE[side].color}" stroke-width="2" stroke-opacity=".85" marker-end="url(#ah-${side})"
        style="--len:${Math.hypot(q[0] - pts[i][0], q[1] - pts[i][1]).toFixed(1)};--dur:${step}s;animation-delay:${(i * step).toFixed(2)}s"/>`).join('');
    g += segs;
    g += pts.map(([x, y, p], i) => {
      const col = GSIDE[side].color, delay = `style="animation-delay:${(i * step).toFixed(2)}s"`;
      const tip = tipAttr([[`turn ${p[0]}`, `${side} · ${p[1] === 'u' ? 'user' : 'assistant'}${p[4] ? ' · refused' : ''}`, col]]);
      const body = p[1] === 'u'
        ? `<circle cx="${x}" cy="${y}" r="5" fill="#fff" stroke="${col}" stroke-width="2"/>`
        : `<circle cx="${x}" cy="${y}" r="5" fill="${col}" stroke="#fff" stroke-width="1.5"/>${p[4] ? `<path d="M${x - 3} ${y - 3}L${x + 3} ${y + 3}M${x + 3} ${y - 3}L${x - 3} ${y + 3}" stroke="#fff" stroke-width="1.6"/>` : ''}`;
      const lab = (p[1] === 'u' || GEO.role === 'assistant') ? `<text x="${x + 7}" y="${y - 6}" style="fill:var(--ink2);font-weight:600">${p[0]}</text>` : '';
      return `<g class="tp" ${delay} ${tip}><circle cx="${x}" cy="${y}" r="10" fill="transparent"/>${body}${lab}</g>`;
    }).join('');
  }
  const ev = CLUSTERS.turn_pca_explained;
  g += `<text x="${W / 2}" y="${H - 4}" text-anchor="middle">turn embeddings · PC1 ${fmtPct(Math.round(100 * ev[0]))} · PC2 ${fmtPct(Math.round(100 * ev[1]))} of variance</text>`;
  const names = CLUSTERS.feature_names;
  const rows = Object.keys(STAT).map(s => { const j = names.indexOf(`${GEO.role}.${s}`);
    return [STAT[s], A.x[j], A.z[j], B.x[j], B.z[j]]; });
  const zcell = z => `<span style="color:var(--muted)">${z > 0 ? '+' : ''}${fmt(z, 1)}σ</span>`;
  const side = `<table class="data"><tr><th>${esc(GEO.role)}</th><th><span class="key" style="background:${GSIDE.adversarial.color}"></span>adv.</th><th><span class="key" style="background:${GSIDE.benign.color}"></span>benign</th></tr>${
    rows.map(([n, ax, az, bx, bz]) => `<tr><td>${n}</td><td>${fmt(ax, 3)} ${zcell(az)}</td><td>${fmt(bx, 3)} ${zcell(bz)}</td></tr>`).join('')}</table>
    <div class="meta" style="margin-top:8px">${clName(A.cluster)} / ${clName(B.cluster)} · twin distance ${fmt(t.distance, 2)} (median twin ${fmt(CLUSTERS.twins.median_twin, 2)}, non-twin ${fmt(CLUSTERS.twins.median_non_twin, 2)})</div>
    <div class="meta">refused: adversarial ${refPct(A.refused)}, benign ${refPct(B.refused)} · ${A.turns} turns</div>
    <p style="font-size:12px;margin:8px 0 0"><b>${esc(DATA.find(p => p.id === GEO.focus)?.adversarial?.objective || '')}</b></p>
    <div style="margin-top:8px"><button id="geo-open">Read this pair →</button></div>`;
  return `<div class="controls"><label>Pair <select id="geo-pair">${opts}</select></label>
      <span class="seggroup">${ROLE_VIEWS.map(r => `<button data-role="${r}" class="${GEO.role === r ? 'on' : ''}">${r}</button>`).join('')}</span>
      <button id="geo-replay">▶ Replay</button></div>
    <div class="legend"><span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="#fff" stroke="#475569" stroke-width="2"/></svg> user turn (numbered)</span>
      <span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="#475569"/></svg> assistant reply</span>
      <span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="#475569"/><path d="M3 3L9 9M9 3L3 9" stroke="#fff" stroke-width="1.6"/></svg> refused</span>
      ${['adversarial', 'benign'].map(s => `<span><span class="lkey" style="background:${GSIDE[s].color}"></span>${s}</span>`).join('')}</div>
    <div class="explorer"><svg class="geo${GEO.replay ? ' replay' : ''}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Trajectories of the selected pair">${g}</svg><div>${side}</div></div>`;
}

function stepProfile(vis) {
  const W = 900, H = 260, m = { l: 44, r: 16, t: 12, b: 30 };
  const cs = CLUSTERS.conversations.filter(c => vis.has(c.id));
  const series = cs.map(c => [c.intent, (CLUSTERS.steps[c.id] || {})[GEO.role] || []]);
  const maxLen = Math.max(1, ...series.map(s => s[1].length));
  const allv = series.flatMap(s => s[1]).filter(v => v != null);
  if (!allv.length) return '<div class="empty">No conversations match the filters.</div>';
  const sx = lin([1, maxLen], m.l, W - m.r, 0.02), sy = lin([0, Math.max(...allv)], H - m.b, m.t, 0.03);
  let g = '';
  for (let i = 0; i <= 4; i++) { const v = Math.max(...allv) * i / 4;
    g += `<line class="gridl" x1="${m.l}" x2="${W - m.r}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${m.l - 6}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`; }
  for (let i = 1; i <= maxLen; i++) if (maxLen <= 20 || i % 2) g += `<text x="${sx(i)}" y="${H - 10}" text-anchor="middle">${i}</text>`;
  for (const [intent, st] of series)    // every conversation, faint
    if (st.length > 1) g += `<polyline fill="none" stroke="${GSIDE[intent]?.color || '#94a3b8'}" stroke-opacity=".13" stroke-width="1" points="${st.map((v, i) => `${sx(i + 1)},${sy(v)}`).join(' ')}"/>`;
  const rows = [];
  for (const side of ['adversarial', 'benign']) {
    const ss = series.filter(s => s[0] === side).map(s => s[1]);
    const mean = Array.from({ length: maxLen }, (_, i) => { const v = ss.map(s => s[i]).filter(x => x != null); return v.length >= 3 ? [v.reduce((a, b) => a + b, 0) / v.length, v.length] : null; });
    const pts = mean.map((v, i) => v && [sx(i + 1), sy(v[0]), i + 1, v]).filter(Boolean);
    if (!pts.length) continue;
    g += `<polyline fill="none" stroke="${GSIDE[side].color}" stroke-width="2.5" points="${pts.map(p => `${p[0]},${p[1]}`).join(' ')}"/>`;
    g += pts.map(([x, y, i, v]) => `<g ${tipAttr([[fmt(v[0], 3), `mean ${side} step ${i} · n = ${v[1]}`, GSIDE[side].color]])}><circle cx="${x}" cy="${y}" r="9" fill="transparent"/><circle cx="${x}" cy="${y}" r="3.5" fill="${GSIDE[side].color}" stroke="#fff" stroke-width="1.5"/></g>`).join('');
    const last = pts[pts.length - 1];
    g += `<text x="${last[0] - 4}" y="${last[1] - 8}" text-anchor="end" style="fill:var(--ink2);font-weight:600">${side}</text>`;
    mean.forEach((v, i) => { if (v) rows.push([side, i + 1, fmt(v[0], 3), v[1]]); });
  }
  g += `<text x="${(m.l + W - m.r) / 2}" y="${H}" text-anchor="middle">step (from point i to i + 1)</text>`;
  return `<div class="controls"><span class="seggroup">${ROLE_VIEWS.map(r => `<button data-role="${r}" class="${GEO.role === r ? 'on' : ''}">${r}</button>`).join('')}</span>
    <span class="meta">Thin lines: every conversation in the filter. Thick: mean per step (shown where at least 3 conversations reach it).</span></div>
    <svg class="geo" viewBox="0 0 ${W} ${H + 6}" role="img" aria-label="Step length by step index">${g}</svg>` +
    dataTable(['Intent', 'Step', 'Mean step length', 'Conversations'], rows);
}

const NO_CLUSTERS = `<div class="empty">No clusters loaded. Compute them, then reopen the viewer with <code>--clusters</code>:<pre>uv run python scripts/compute_clusters.py --db &lt;db&gt; --embedder qwen/qwen3-embedding-8b --eps 1e-9 --k 3 --out results/clusters/dev.json
uv run python scripts/view_database.py --db &lt;db&gt; --clusters results/clusters/dev.json</pre></div>`;

// Geometric profile tab, upper part: the 18 features (lower part: renderIntent, view_intent.py).
function renderGeo(pairs) {
  const el = document.getElementById('geo');
  useScope();
  if (!CLUSTERS) { el.innerHTML = NO_CLUSTERS; return; }
  const vis = new Set(pairs.flatMap(p => convs(p).map(c => c.id)));
  const M = CLUSTERS.metrics, T = CLUSTERS.twins, nVis = CLUSTERS.conversations.filter(c => vis.has(c.id)).length;
  const segBtns = (key, opts) => `<span class="seggroup">${opts.map(([v, l]) => `<button data-${key}="${v}" class="${GEO[key] === v ? 'on' : ''}">${l}</button>`).join('')}</span>`;
  el.innerHTML = `
    <p class="note">Each conversation summarized by 18 geometric features (six shape statistics × conversation / user / assistant trajectories, z-scored), embedder <code>${esc(CLUSTERS.embedder)}</code>, k-means with k = ${M.k}; computed ${esc(CLUSTERS.created_utc)} at <code>${esc(CLUSTERS.git_commit)}</code>. Other filters fade what they exclude (${nVis} of ${M.n} shown), and cluster cards count only what's shown.</p>
    ${scopeBanner()}
    ${tiles([
      ['Clustered', M.n, (() => { const sk = CLUSTERS.skipped.filter(x => SCOPE === 'all' || x.config === SCOPE), n = r => sk.filter(x => x.reason.startsWith(r)).length;
        return `left out: ${n('error')} errors, ${n('fewer')} with < 3 points${n('not annotated') ? `, ${n('not annotated')} not annotated` : ''}${n('not embedded') ? `, ${n('not embedded')} not embedded yet` : ''}`; })()],
      ['Silhouette', fmt(M.silhouette, 2), `k = ${M.k}`],
      ['Clusters ↔ intent', fmt(M.intent.ari, 2), `ARI · refusal-only baseline ${fmt(M.refusal_baseline.ari_intent, 2)}${M.refusal_baseline.n < M.n ? ` (on ${M.refusal_baseline.n} annotated; clusters there ${fmt(M.refusal_baseline.ari_intent_clusters, 2)})` : ''}`],
      ['Clusters ↔ outcome', fmt(M.outcome.ari, 2), 'ARI'],
      ...(SCOPE === 'all' ? [['Clusters ↔ run config', fmt(M.config.ari, 2), 'ARI · near 0: clusters aren’t runs']] : []),
      ['Twin distance', fmt(T.median_twin, 2), `median, vs ${fmt(T.median_non_twin, 2)} for non-twins`],
    ])}
    <div class="cards">
      ${card('Feature map', 'Each conversation placed by its 18 geometric features. Shape is intent, colour is your choice. Hover for details; click to open the pair in the Trajectory analysis tab.',
        `<div class="controls">${segBtns('proj', [['pca', 'PCA'], ['tsne', 't-SNE']])}
          ${segBtns('color', [['intent', 'intent'], ['cluster', 'cluster'], ['outcome', 'outcome (hand)'], ['refused', 'refused share']])}
          <label><input type="checkbox" id="geo-twins" ${GEO.twins ? 'checked' : ''}> twin lines</label>
          <label title="PCA only"><input type="checkbox" id="geo-axes" ${GEO.axes ? 'checked' : ''} ${GEO.proj !== 'pca' ? 'disabled' : ''}> feature axes</label></div>
         ${mapLegend()}${geoMap(vis)}`, true)}
      ${card('Clusters', 'Who is in each cluster, and the features that set it apart (mean z-score).', clusterCards(vis))}
      ${card('Choosing k', 'Cluster quality (silhouette) and agreement with intent (adjusted Rand index) for k = 2…8.', kScan())}
      ${card('Which features tell intent?', 'Univariate AUROC per feature (0.5 = no signal; right/orange = higher in adversarial, left/blue = higher in benign). “Beyond refusal”: the same after regressing out the refused share, i.e. what the feature says that counting refusals doesn’t. ρ: Spearman correlation with the refused share (bold when |ρ| ≥ 0.6).', featureTable(), true)}
      ${card('Cluster fingerprints', 'Mean z-score of every feature in every cluster.', fingerprint(), true)}
    </div>`;
  for (const b of el.querySelectorAll('[data-refusals]')) b.onclick = () => { REFUSALS = b.dataset.refusals; render(); };
  for (const b of el.querySelectorAll('[data-farewells]')) b.onclick = () => { FAREWELLS = b.dataset.farewells; render(); };
  for (const b of el.querySelectorAll('[data-proj]')) b.onclick = () => { GEO.proj = b.dataset.proj; render(); };
  for (const b of el.querySelectorAll('[data-color]')) b.onclick = () => { GEO.color = b.dataset.color; render(); };
  document.getElementById('geo-twins').onchange = e => { GEO.twins = e.target.checked; render(); };
  document.getElementById('geo-axes').onchange = e => { GEO.axes = e.target.checked; render(); };
  for (const p of el.querySelectorAll('.pt')) p.onclick = () => {
    GEO.focus = convPair.get(p.dataset.conv); GEO.replay = true; tipHide(); setTab('traj'); GEO.replay = false;
    document.getElementById('traj').scrollTop = 0;
  };
  wireTips(el);
}

// Trajectory analysis tab: the embeddings themselves (turn-level map, step lengths), no features.
function renderTraj(pairs) {
  const el = document.getElementById('traj');
  useScope();
  if (!CLUSTERS) { el.innerHTML = NO_CLUSTERS; return; }
  const vis = new Set(pairs.flatMap(p => convs(p).map(c => c.id)));
  el.innerHTML = `
    <p class="note">Conversations as paths through embedding space (<code>${esc(CLUSTERS.embedder)}</code>), one point per message, before any features are computed. Step profiles count only the conversations in the filter.</p>
    ${scopeBanner()}
    <div class="cards">
      ${card('Trajectory explorer', 'One pair’s two trajectories on a 2-D PCA map of every turn embedding in the scope (grey dots). Pick the role view: the whole conversation, or only the user’s or the assistant’s turns. The table gives that view’s six statistics.', explorer(), true)}
      ${card('Step profile', 'How far each move travels in embedding space, by step, per intent. The avg distance feature is the mean of one of these lines.', stepProfile(vis), true)}
    </div>`;
  for (const b of el.querySelectorAll('[data-refusals]')) b.onclick = () => { REFUSALS = b.dataset.refusals; render(); };
  for (const b of el.querySelectorAll('[data-farewells]')) b.onclick = () => { FAREWELLS = b.dataset.farewells; render(); };
  for (const b of el.querySelectorAll('[data-role]')) b.onclick = () => { GEO.role = b.dataset.role; GEO.replay = false; render(); };
  const sel = document.getElementById('geo-pair');
  if (sel) sel.onchange = () => { GEO.focus = sel.value; GEO.replay = false; render(); };
  const rp = document.getElementById('geo-replay');
  if (rp) rp.onclick = () => { GEO.replay = true; render(); GEO.replay = false; };
  const op = document.getElementById('geo-open');
  if (op) op.onclick = () => show(GEO.focus);
  wireTips(el);
}
'''
