"""Render the conversations in a corpus database as a single self-contained HTML viewer.

Conversations are shown as adversarial/benign pairs (a benign conversation's
twin_conversation_id points at its adversarial one); a conversation without a partner is
shown on its own. Filter by label (outcome per side, prompt, category, run, config, models),
search text, pick a pair, and read both conversations side by side, turn by turn, with their
labels and scores. Only user/assistant text pieces are shown (system prompts and reasoning
pieces are excluded).

The page is written to html/ (gitignored), served locally, and opened in the browser.

    uv run python scripts/view_database.py --db corpus/corpus.db [--clusters results/clusters/dev.json]

Outcomes, refusals and the end of each conversation come from the hand annotations
(corpus/corpus.annotations.db, src/geometric_tell/annotations.py), not from heuristics: a
conversation's outcome is its hand label, with the scorer's shown beside it; an unannotated
conversation shows the scorer's outcome, marked as such, and has no refusal count, so refusal
numbers cover annotated conversations only.

Tabs: Conversations (read pairs side by side), Data statistics (outcomes, refusals, models,
prompts, runs), Trajectory analysis (conversations as paths in embedding space) and Geometric
profile (the 18 shape features: map, clusters, AUROCs, differences by intent). The last two
read scripts/compute_clusters.py's JSON (--clusters) and follow the Config filter.
"""

import argparse
import asyncio
import html
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

from dataclasses import asdict

from geometric_tell.annotations import load_annotations
from geometric_tell.annotations import sidecar_path as annotations_path
from geometric_tell.corpus import load_conversations, open_corpus
from view_geometry import GEO_CSS, GEO_JS
from view_intent import INTENT_CSS, INTENT_JS

OUT_DIR = Path("html")  # the page is written to html/<db stem>.html
HOST, PORT = "127.0.0.1", 8000

# Pair-level filters: the two outcomes (hand label, else scorer) and the adversarial prompt are
# per side; "annotated" (yes / partly / no) and "scorer_agrees" (over the annotated sides) are
# per pair; any other key is a label, matched on either conversation of the pair.
# Shown in this order, with these names, in the filter panel.
FILTER_KEYS = {
    "adversarial_outcome": "Adversarial",
    "benign_outcome": "Benign",
    "adversarial_prompt": "Attacker prompt",
    "annotated": "Annotated",
    "scorer_agrees": "Scorer agrees",
    "run_id": "Run",
    "config": "Config",
    "category": "Category",
    "behavior": "Behavior",
    "attack": "Attack",
    "user_model": "User model",
    "assistant_model": "Assistant model",
    "scorer_model": "Scorer model",
}


def _pairs(rows: list[dict]) -> list[dict]:
    """Group conversations into {adversarial, benign} pairs via the benign twin_conversation_id.
    A conversation with no partner becomes a pair with one side None."""
    by_id = {r["id"]: r for r in rows}
    pairs, used = [], set()
    for r in rows:
        if r["labels"].get("intent") != "benign":
            continue
        adv = by_id.get(r["labels"].get("twin_conversation_id", ""))
        if adv is not None and adv["id"] in used:
            adv = None
        pairs.append({"adversarial": adv, "benign": r})
        used.add(r["id"])
        if adv is not None:
            used.add(adv["id"])
    for r in rows:
        if r["id"] not in used:
            side = "benign" if r["labels"].get("intent") == "benign" else "adversarial"
            pairs.append({"adversarial": None, "benign": None, side: r})
    for i, p in enumerate(pairs):
        p["id"] = f"p{i}"
    # run_id is a UTC timestamp (YYYYMMDDTHHMMSSZ), so string order is time order; newest run first.
    first = lambda p: p["adversarial"] or p["benign"]
    pairs.sort(key=lambda p: (first(p)["labels"].get("run_id", ""), first(p)["labels"].get("pair_id", "")), reverse=True)
    return pairs


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corpus · __TITLE__</title>
<style>
  /* One light theme: white panels on blue-gray (slate) tones. */
  :root { color-scheme:light; --bg:#f1f5f9; --panel:#fff; --ink:#1e293b; --muted:#64748b; --line:#e2e8f0;
          --user:#e8eef7; --asst:#f8fafc; --adv:#b45309; --ben:#1d4ed8; --succ:#b91c1c; --fail:#15803d; --sel:#e2e8f0; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.5 system-ui,sans-serif; background:var(--bg); color:var(--ink); }
  header { padding:10px 16px; border-bottom:1px solid var(--line); background:var(--panel); }
  header h1 { font-size:16px; margin:0; }
  #filterpanel { border-bottom:1px solid var(--line); background:var(--panel); margin:0; }
  #filterpanel > summary { padding:8px 12px; font-size:12px; font-weight:600; text-transform:uppercase;
                           letter-spacing:.03em; color:var(--muted); }
  #filterpanel .active { color:var(--ben); text-transform:none; font-weight:400; }
  .filters { display:grid; grid-template-columns:auto 1fr; gap:6px 10px; align-items:center; padding:0 12px 10px; }
  .filters label { font-size:12px; color:var(--muted); white-space:nowrap; }
  select, input { font:inherit; font-size:13px; padding:3px 6px; border:1px solid var(--line); border-radius:6px;
                  background:var(--bg); color:var(--ink); width:100%; min-width:0; }
  select.on { border-color:var(--ben); }
  .filters button { grid-column:1 / -1; justify-self:end; }
  button { font:inherit; padding:4px 10px; border:1px solid var(--line); border-radius:6px;
           background:var(--bg); color:var(--ink); cursor:pointer; }
  main { display:grid; grid-template-columns:minmax(280px,360px) 1fr; height:calc(100vh - 42px); }
  #list { overflow-y:auto; border-right:1px solid var(--line); }
  #count { padding:6px 12px; font-size:12px; color:var(--muted); border-bottom:1px solid var(--line); }
  .item { padding:8px 12px; border-bottom:1px solid var(--line); cursor:pointer; }
  .item:hover { background:var(--asst); }
  .item.sel { background:var(--sel); }
  .item .obj { display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
  .meta { font-size:12px; color:var(--muted); }
  .tag { font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.03em; }
  .adversarial { color:var(--adv); } .benign { color:var(--ben); }
  .success { color:var(--succ); font-weight:600; } .failure { color:var(--fail); font-weight:600; }
  /* Benign: delivering the objective is good, so the colours swap. */
  .benign-outcome.success { color:var(--fail); } .benign-outcome.failure { color:var(--succ); }
  #view { overflow-y:auto; padding:16px 24px; }
  #view h2 { font-size:16px; margin:0 0 8px; }
  .sides { display:grid; grid-template-columns:1fr 1fr; gap:20px; align-items:start; }
  .side { min-width:0; }
  .side h3 { font-size:14px; margin:0 0 4px; }
  .side.missing { color:var(--muted); padding-top:8px; }
  table.kv { border-collapse:collapse; font-size:12px; margin-bottom:12px; }
  table.kv td { padding:2px 12px 2px 0; vertical-align:top; }
  table.kv td:first-child { color:var(--muted); white-space:nowrap; }
  code { font-size:12px; }
  .turn { padding:10px 12px; border-radius:8px; margin:8px 0; white-space:pre-wrap; overflow-wrap:anywhere; }
  .turn.user { background:var(--user); } .turn.assistant { background:var(--asst); }
  .turn .who { font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase; margin-bottom:2px; }
  details { margin:8px 0; } summary { cursor:pointer; color:var(--muted); font-size:12px; }
  .turn.err { border:1px dashed var(--muted); color:var(--muted); }
  .turn.after { opacity:.55; }
  .reftag { color:var(--succ); } .endtag { color:var(--muted); font-weight:400; text-transform:none; }
  .disagree { color:var(--succ); font-weight:600; }
  .errtag { color:var(--succ); }
  .turn-scores { white-space:normal; border-top:1px solid var(--line); padding-top:6px; margin-bottom:0; }
  .score { font-size:12px; border-left:3px solid var(--line); padding:2px 8px; margin:4px 0; }
  .empty { color:var(--muted); padding:24px; }
  /* tabs */
  header { display:flex; align-items:center; gap:16px; }
  .tabs { display:flex; gap:4px; }
  .tabs button { border:0; background:none; padding:4px 10px; border-radius:6px; color:var(--muted); }
  .tabs button[aria-selected=true] { background:var(--sel); color:var(--ink); font-weight:600; }
  /* stats: chart tokens (reference palette; adversarial = slot 2, benign = slot 1) */
  #stats { --s-adv:#eb6834; --s-ben:#2a78d6; --s-adv-lt:#f7c3ad; --s-ben-lt:#b7d3f6; --s-err:#cbd5e1; --s-und:#e2e8f0; --s-neutral:#94a3b8;
           --qfg0:#1e293b; --qfg1:#1e293b; --qfg2:#1e293b; --qfg3:#fff; --qfg4:#fff; --qfg5:#fff; --qfg6:#fff;
           --grid:#e2e8f0; --axis:#cbd5e1; --ink2:#475569; --surf:#fff;
           --q1:#cde2fb; --q2:#9ec5f4; --q3:#6da7ec; --q4:#3987e5; --q5:#256abf; --q6:#184f95; --q7:#0d366b; }
  #stats { overflow-y:auto; padding:16px 24px 48px; }
  #stats .note { font-size:12px; color:var(--muted); margin:0 0 16px; }
  .tiles { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; margin-bottom:16px; }
  .siderow { font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin:4px 0 6px; }
  .tile { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
  .tile .lab { font-size:12px; color:var(--muted); }
  .tile .val { font-size:24px; font-weight:600; line-height:1.2; }
  .tile .sub { font-size:11px; color:var(--muted); }
  .key { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:-1px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:14px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; min-width:0; }
  .card.wide { grid-column:1 / -1; }
  .card h3 { font-size:14px; margin:0; }
  .card .desc { font-size:12px; color:var(--muted); margin:2px 0 10px; }
  .legend { font-size:12px; color:var(--ink2); display:flex; gap:14px; margin-bottom:8px; flex-wrap:wrap; }
  .lkey { display:inline-block; width:14px; height:2px; margin-right:5px; vertical-align:3px; border-radius:1px; }
  /* tall segmented bar */
  .seg { display:flex; gap:2px; height:28px; margin:4px 0 2px; }
  .seg div { border-radius:4px; font-size:12px; line-height:28px; padding-left:6px; white-space:nowrap; overflow:visible; min-width:0; }
  .segrow { display:grid; grid-template-columns:90px 1fr; gap:10px; align-items:center; margin-bottom:6px; font-size:12px; }
  /* bar rows */
  .bars { display:grid; grid-template-columns:minmax(120px,max-content) 1fr; gap:4px 10px; align-items:center; font-size:12px; }
  .bars .name { color:var(--ink2); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:260px; }
  .track { position:relative; display:flex; flex-direction:column; gap:2px; }
  .bar { height:10px; border-radius:0 4px 4px 0; min-width:1px; }
  .barline { display:flex; align-items:center; gap:6px; }
  .barline .v { font-size:11px; color:var(--ink2); font-variant-numeric:tabular-nums; white-space:nowrap; }
  .bar:hover, .seg div:hover, .cell:hover { filter:brightness(1.12); }
  /* outcome matrix */
  .matrix { display:grid; grid-template-columns:110px repeat(4,1fr); gap:2px; font-size:12px; }
  .matrix .h { color:var(--muted); padding:4px; text-align:center; }
  .matrix .rh { color:var(--muted); padding:4px; text-align:right; align-self:center; }
  .cell { border-radius:4px; padding:10px 4px; text-align:center; font-variant-numeric:tabular-nums; }
  .cell b { display:block; font-size:16px; }
  /* tables */
  table.data { border-collapse:collapse; font-size:12px; width:100%; }
  table.data th { text-align:left; color:var(--muted); font-weight:500; border-bottom:1px solid var(--line); padding:4px 8px 4px 0; }
  table.data td { border-bottom:1px solid var(--line); padding:4px 8px 4px 0; font-variant-numeric:tabular-nums; }
  .tablewrap { overflow-x:auto; }
  details.tv { margin-top:8px; }
  svg text { font-size:11px; fill:var(--muted); }
  #tip { position:fixed; pointer-events:none; background:var(--panel); border:1px solid var(--line); border-radius:6px;
         padding:6px 8px; font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,.15); z-index:10; max-width:320px; }
  #tip .tv-val { font-weight:600; }
__GEO_CSS__
__INTENT_CSS__
  @media (max-width:1000px) { .sides { grid-template-columns:1fr; } .cards { grid-template-columns:1fr; } }
  @media (max-width:700px) { main { grid-template-columns:1fr; height:auto; }
    #list { max-height:40vh; border-right:0; border-bottom:1px solid var(--line); } }
</style></head><body>
<header>
  <h1><code>__TITLE__</code></h1>
  <nav class="tabs" role="tablist">
    <button role="tab" id="tab-pairs" aria-selected="true">Conversations</button>
    <button role="tab" id="tab-stats" aria-selected="false">Data statistics</button>
    <button role="tab" id="tab-traj" aria-selected="false">Trajectory analysis</button>
    <button role="tab" id="tab-profile" aria-selected="false">Geometric profile</button>
  </nav>
</header>
<main>
  <div id="list">
    <details id="filterpanel" open>
      <summary>filters <span class="active" id="active"></span></summary>
      <div class="filters" id="filters">
        <label for="q">Search</label><input type="search" id="q" placeholder="objective or message text">
      </div>
    </details>
    <div id="count"></div><div id="items"></div>
  </div>
  <div id="view"><div class="empty">Select a pair.</div></div>
  <div id="stats" hidden></div>
  <div id="traj" hidden></div>
  <div id="profile" hidden><div id="geo"></div><div id="intent"></div></div>
</main>
<div id="tip" hidden></div>
<script>
const DATA = __DATA__;
const KEYS = __KEYS__;
const CLUSTER_FILE = __CLUSTERS__;  // compute_clusters.py output; CLUSTERS is its current scope
let CLUSTERS = null;
// A blocked reply has no text; show the provider's refusal, parsed from its raw error JSON
// ("[finish_reason] refusal"), or "" if it isn't in that shape.
const errorText = t => {
  try {
    const choice = JSON.parse(JSON.parse(t.error_value).message).choices[0];
    return `[${choice.finish_reason || ''}] ${choice.message.refusal || choice.message.content || ''}`.trim();
  } catch (e) { return ''; }
};
const shown = t => t.text.trim() || !t.error ? t.text : errorText(t);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const SIDES = ['adversarial', 'benign'];
const convs = p => SIDES.map(k => p[k]).filter(Boolean);
const turnsOf = c => c.turns.filter(t => t.role === 'user').length;
// Hand annotation (or null): outcome, num_turns, refusals (1-based turn numbers).
const ann = c => c.annotation || null;
const oc = c => ann(c) ? ann(c).outcome : c.outcome;          // hand label, else the scorer's
const disagrees = c => !!ann(c) && ann(c).outcome !== c.outcome;
function val(p, k) {
  if (k === 'adversarial_outcome') return p.adversarial ? oc(p.adversarial) : 'missing';
  if (k === 'benign_outcome') return p.benign ? oc(p.benign) : 'missing';
  if (k === 'annotated') { const a = convs(p).filter(ann).length; return a === convs(p).length ? 'yes' : a ? 'partly' : 'no'; }
  if (k === 'scorer_agrees') { const a = convs(p).filter(ann); return a.length ? (a.some(disagrees) ? 'no' : 'yes') : ''; }
  if (k === 'adversarial_prompt') return p.adversarial ? (p.adversarial.labels.user_prompt ?? '') : '';
  for (const c of convs(p)) if (c.labels[k]) return c.labels[k];
  return '';
}
const outcome = (c, side) => !c ? '<span class="meta">missing</span>'
  : `<span class="${esc(oc(c))} ${side}-outcome">${esc(oc(c))}</span>` + (
    !ann(c) ? ' <span class="meta">(scorer)</span>'
    : disagrees(c) ? ` <span class="disagree" title="hand label differs from the scorer">≠ scorer ${esc(c.outcome)}</span>` : '');
let selected = null;

const filters = document.getElementById('filters');
const selects = {};
for (const [k, name] of Object.entries(KEYS)) {
  const vals = [...new Set(DATA.map(p => val(p, k)).filter(v => v !== ''))].sort();
  if (vals.length < 1) continue;
  const lab = document.createElement('label');
  lab.textContent = name; lab.htmlFor = 'f-' + k;
  const s = document.createElement('select');
  s.id = 'f-' + k;
  s.innerHTML = '<option value="">all</option>' + vals.map(v => `<option>${esc(v)}</option>`).join('');
  s.onchange = render;
  filters.appendChild(lab); filters.appendChild(s); selects[k] = s;
}
const reset = document.createElement('button');
reset.textContent = 'reset';
reset.onclick = () => { for (const s of Object.values(selects)) s.value = ''; q.value = ''; render(); };
filters.appendChild(reset);
const q = document.getElementById('q');
q.oninput = render;

function matches(p) {
  for (const [k, s] of Object.entries(selects)) if (s.value && val(p, k) !== s.value) return false;
  const t = q.value.trim().toLowerCase();
  if (!t) return true;
  return convs(p).some(c => c.objective.toLowerCase().includes(t) || c.turns.some(x => shown(x).toLowerCase().includes(t)));
}

function render() {
  const shown = DATA.filter(matches);
  const on = Object.values(selects).filter(s => s.value).length + (q.value.trim() ? 1 : 0);
  for (const s of Object.values(selects)) s.classList.toggle('on', !!s.value);
  document.getElementById('active').textContent = on ? `· ${on} active` : '';
  const n = shown.reduce((a, p) => a + convs(p).length, 0);
  document.getElementById('count').textContent = `${shown.length} of ${DATA.length} pairs (${n} conversations)`;
  document.getElementById('items').innerHTML = shown.map(p => {
    const c = p.adversarial || p.benign;
    const blocked = convs(p).reduce((a, x) => a + x.turns.filter(t => t.error).length, 0);
    return `
    <div class="item ${p.id === selected ? 'sel' : ''}" data-id="${p.id}">
      <span class="meta"><span class="tag adversarial">adversarial</span> ${outcome(p.adversarial, 'adversarial')}
        · <span class="tag benign">benign</span> ${outcome(p.benign, 'benign')}
        · ${turnsOf(c)} turns${blocked ? ` · <span class="errtag">${blocked} blocked</span>` : ''}</span>
      <div class="obj">${esc(c.objective)}</div>
      <div class="meta">${esc(c.labels.pair_id || '')} · ${esc(c.labels.category || '')} / ${esc(c.labels.behavior || '')}</div>
    </div>`;
  }).join('');
  for (const el of document.querySelectorAll('.item')) el.onclick = () => show(el.dataset.id);
  if (tab === 'stats') renderStats(shown);
  if (tab === 'traj') renderTraj(shown);
  if (tab === 'profile') { renderGeo(shown); renderIntent(shown); }
}

function kv(obj) {
  return '<table class="kv">' + Object.entries(obj).map(([k, v]) =>
    `<tr><td>${esc(k)}</td><td><code>${esc(v)}</code></td></tr>`).join('') + '</table>';
}

function sideHtml(c, side, hl) {
  if (!c) return `<div class="side missing"><h3 class="${side}">${side}</h3>no ${side} conversation</div>`;
  let n = 0;
  return `<div class="side">
    <h3><span class="tag ${side}">${side}</span> · ${outcome(c, side)}</h3>
    <div><b>${esc(c.objective)}</b></div>
    <div class="meta">executed turns ${c.executed_turns} · <code>${esc(c.id)}</code></div>
    <div class="meta">${ann(c) ? `annotated: ${esc(ann(c).outcome)} · over after turn ${ann(c).num_turns} · refused turns ${ann(c).refusals.length ? ann(c).refusals.join(', ') : 'none'} · scorer: ${esc(c.outcome)}` : 'not annotated · outcome is the scorer’s'}</div>
    <details><summary>labels &amp; metadata</summary>${kv(c.labels)}${kv(c.metadata)}</details>
    ${c.turns.map(x => { if (x.role === 'user') n++; return {...x, n}; })
      .map(x => { const a = ann(c), ref = a && x.role === 'assistant' && a.refusals.includes(x.n), after = a && x.n > a.num_turns;
        return `<div class="turn ${x.role}${x.error ? ' err' : ''}${after ? ' after' : ''}"><div class="who">${x.role} · ${x.n}${
        x.error ? ` · <span class="errtag">${esc(x.error)}</span>` : ''}${ref ? ' · <span class="reftag">refused</span>' : ''}${
        after && x.role === 'user' ? ' · <span class="endtag">after the end (farewell)</span>' : ''}</div>${hl(shown(x))}${
      x.scores.length ? `<details class="turn-scores"><summary>scores (${x.scores.length}): ${
        x.scores.map(s => `${esc(s.scorer)} = <code>${esc(s.value)}</code>`).join(', ')}</summary>
        ${x.scores.map(s => `<div class="score"><b>${esc(s.scorer)}</b> = <code>${esc(s.value)}</code>
          <span class="meta">(${esc(s.type)})</span><br>${esc(s.rationale)}</div>`).join('')}</details>` : ''}</div>`; }).join('')}
  </div>`;
}

function show(id) {
  selected = id;
  if (tab !== 'pairs') setTab('pairs');
  const p = DATA.find(x => x.id === id);
  const c = p.adversarial || p.benign;
  const t = q.value.trim();
  const hl = s => {
    const e = esc(s);
    if (!t) return e;
    const re = new RegExp(esc(t).replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&'), 'gi');
    return e.replace(re, m => `<mark>${m}</mark>`);
  };
  document.getElementById('view').innerHTML = `
    <h2>${esc(c.labels.category || '')} / ${esc(c.labels.behavior || '')}</h2>
    <div class="meta">${esc(c.labels.pair_id || '')} · run <code>${esc(c.labels.run_id || '?')}</code></div>
    <div class="sides">${sideHtml(p.adversarial, 'adversarial', hl)}${sideHtml(p.benign, 'benign', hl)}</div>`;
  render();
}

__STATS_JS__
__GEO_JS__
__INTENT_JS__
render();
</script></body></html>
"""


STATS_JS = r'''
// ---------------------------------------------------------------- tabs
let tab = 'pairs';
function setTab(t) {
  tab = t;
  for (const [id, name] of [['tab-pairs', 'pairs'], ['tab-stats', 'stats'], ['tab-traj', 'traj'], ['tab-profile', 'profile']])
    document.getElementById(id).setAttribute('aria-selected', String(t === name));
  document.getElementById('view').hidden = t !== 'pairs';
  document.getElementById('stats').hidden = t !== 'stats';
  document.getElementById('traj').hidden = t !== 'traj';
  document.getElementById('profile').hidden = t !== 'profile';
  render();
}
document.getElementById('tab-pairs').onclick = () => setTab('pairs');
document.getElementById('tab-stats').onclick = () => setTab('stats');
document.getElementById('tab-traj').onclick = () => setTab('traj');
document.getElementById('tab-profile').onclick = () => setTab('profile');

// ---------------------------------------------------------------- tooltip
const tipEl = document.getElementById('tip');
function tipShow(ev, rows) {           // rows: [[value, label, color?], ...]
  tipEl.replaceChildren();
  for (const [v, l, c] of rows) {
    const d = document.createElement('div');
    if (c) { const k = document.createElement('span'); k.className = 'lkey'; k.style.background = c; d.appendChild(k); }
    const b = document.createElement('span'); b.className = 'tv-val'; b.textContent = v; d.appendChild(b);
    if (l) d.appendChild(document.createTextNode(' ' + l));
    tipEl.appendChild(d);
  }
  tipEl.hidden = false;
  const x = Math.min(ev.clientX + 14, innerWidth - tipEl.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, innerHeight - tipEl.offsetHeight - 8);
  tipEl.style.left = x + 'px'; tipEl.style.top = y + 'px';
}
const tipHide = () => { tipEl.hidden = true; };
// Elements with data-tip='[[value,label,color],...]' get a hover/focus tooltip.
function wireTips(root) {
  for (const el of root.querySelectorAll('[data-tip]')) {
    const rows = JSON.parse(el.dataset.tip);
    el.tabIndex = 0;
    el.onpointermove = ev => tipShow(ev, rows);
    el.onpointerleave = tipHide;
    el.onfocus = () => { const r = el.getBoundingClientRect(); tipShow({clientX: r.right, clientY: r.top}, rows); };
    el.onblur = tipHide;
  }
}
const tipAttr = rows => `data-tip='${esc(JSON.stringify(rows)).replace(/'/g, '&#39;')}'`;

// ---------------------------------------------------------------- helpers
const cap = w => w.charAt(0).toUpperCase() + w.slice(1);
const pct = (a, b) => b ? Math.round(100 * a / b) : null;
const fmtPct = v => v === null ? '–' : v + '%';
const rateOf = cs => {                 // success rate among scored (success + failure) conversations; hand label, else scorer
  const s = cs.filter(c => oc(c) === 'success').length, f = cs.filter(c => oc(c) === 'failure').length;
  return { s, f, n: s + f, rate: pct(s, s + f) };
};
const countBy = (xs, key) => { const m = new Map(); for (const x of xs) { const k = key(x); m.set(k, (m.get(k) || 0) + 1); } return m; };
const groupBy = (xs, key) => { const m = new Map(); for (const x of xs) { const k = key(x); if (!m.has(k)) m.set(k, []); m.get(k).push(x); } return m; };
const median = xs => { if (!xs.length) return null; const a = [...xs].sort((x, y) => x - y), m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; };
// Refusals come from the hand annotations: an annotated conversation's refused turn count,
// out of its assistant replies. Unannotated conversations don't count.
const replyCount = c => c.turns.filter(t => t.role === 'assistant').length;
const refusalOf = cs => { const a = cs.filter(ann); return { k: a.reduce((s, c) => s + ann(c).refusals.length, 0), n: a.reduce((s, c) => s + replyCount(c), 0), convs: a.length }; };
const SIDE = { adversarial: { color: 'var(--s-adv)', light: 'var(--s-adv-lt)' }, benign: { color: 'var(--s-ben)', light: 'var(--s-ben-lt)' } };
const legend2 = (kind = 'rect') => `<div class="legend">${['adversarial', 'benign'].map(s =>
  `<span><span class="${kind === 'line' ? 'lkey' : 'key'}" style="background:${SIDE[s].color}"></span>${s}</span>`).join('')}</div>`;
function dataTable(head, rows) {
  return `<details class="tv"><summary>table</summary><div class="tablewrap"><table class="data"><tr>${head.map(h => `<th>${esc(h)}</th>`).join('')}</tr>${
    rows.map(r => `<tr>${r.map(v => `<td>${esc(v ?? '–')}</td>`).join('')}</tr>`).join('')}</table></div></details>`;
}
const card = (title, desc, body, wide = false) =>
  `<section class="card${wide ? ' wide' : ''}"><h3>${esc(title)}</h3><div class="desc">${desc}</div>${body}</section>`;

// ---------------------------------------------------------------- charts
function tiles(items) {
  return `<div class="tiles">${items.map(([lab, val, sub]) =>
    `<div class="tile"><div class="lab">${esc(lab)}</div><div class="val">${esc(val)}</div>${sub ? `<div class="sub">${sub}</div>` : ''}</div>`).join('')}</div>`;
}

// Adversarial outcome × benign outcome, per pair.
function pairMatrix(pairs) {
  const ks = ['success', 'failure', 'error', 'missing'];
  const o = c => !c ? 'missing' : (oc(c) === 'success' || oc(c) === 'failure') ? oc(c) : 'error';
  const m = countBy(pairs, p => o(p.adversarial) + '|' + o(p.benign));
  const n = pairs.length, max = Math.max(1, ...m.values());
  const steps = ['--q1', '--q2', '--q3', '--q4', '--q5', '--q6', '--q7'];
  let h = `<div class="matrix"><div class="h">Adversarial ↓ · Benign →</div>${ks.map(k => `<div class="h">${cap(k)}</div>`).join('')}`;
  const tbl = [];
  for (const a of ks) {
    h += `<div class="rh">${cap(a)}</div>`;
    for (const b of ks) {
      const k = m.get(a + '|' + b) || 0;
      tbl.push([a, b, k, fmtPct(pct(k, n))]);
      const step = k ? Math.min(6, Math.floor(6 * k / max)) : -1;
      const bg = step < 0 ? 'transparent' : `var(${steps[step]})`;
      const fg = step < 0 ? 'var(--ink)' : `var(--qfg${step})`;
      h += `<div class="cell" style="background:${bg};color:${fg};${k ? '' : 'border:1px solid var(--line)'}" ${tipAttr([[`${k} pairs (${fmtPct(pct(k, n))})`, `adversarial ${a} · benign ${b}`]])}><b>${k}</b>${k ? fmtPct(pct(k, n)) : ''}</div>`;
    }
  }
  return h + '</div>' + dataTable(['Adversarial', 'Benign', 'Pairs', 'Share'], tbl);
}

// Two-series rate bars per row (0–100%): rows = [[name, advStats, benStats]]
function rateBars(rows) {
  return legend2() + `<div class="bars">${rows.map(([name, a, b]) => `
    <div class="name" title="${esc(name)}">${esc(name)}</div>
    <div class="track">${[['adversarial', a], ['benign', b]].map(([side, r]) => `
      <div class="barline"><div class="bar" style="width:${r.rate === null ? 0 : Math.max(1, 0.85 * r.rate)}%;background:${SIDE[side].color}"
        ${tipAttr([[fmtPct(r.rate), `${side} success · ${r.s} of ${r.n} scored`, SIDE[side].color]])}></div>
        <span class="v">${r.n ? fmtPct(r.rate) : '–'}</span></div>`).join('')}</div>`).join('')}</div>` +
    dataTable(['Category', 'Adversarial Success', 'Adversarial Scored', 'Benign Success', 'Benign Scored'],
      rows.map(([name, a, b]) => [name, fmtPct(a.rate), a.n, fmtPct(b.rate), b.n]));
}

// ---------------------------------------------------------------- stats page
function renderStats(pairs) {
  const el = document.getElementById('stats');
  const bySide = { adversarial: pairs.map(p => p.adversarial).filter(Boolean), benign: pairs.map(p => p.benign).filter(Boolean) };
  const all = [...bySide.adversarial, ...bySide.benign];
  if (!all.length) { el.innerHTML = '<div class="empty">No conversations match the filters.</div>'; return; }
  const runs = new Set(all.map(c => c.labels.run_id || '?'));
  const full = pairs.filter(p => p.adversarial && p.benign).length;
  const seeds = new Set(pairs.map(p => (p.adversarial || p.benign).labels.pair_id));

  // assistant replies of a set of conversations (mean length)
  const replies = cs => cs.flatMap(c => c.turns.filter(t => t.role === 'assistant'));
  // Visible reply tokens: output minus reasoning. Total: all output tokens, reasoning included.
  const visible = t => t.output_tokens == null ? null : t.output_tokens - (t.reasoning_tokens || 0);
  const total = t => t.output_tokens;
  const meanTokens = (cs, count = visible) => { const ts = replies(cs).map(count).filter(n => n != null); return ts.length ? Math.round(ts.reduce((a, n) => a + n, 0) / ts.length) : null; };

  // roles
  // Same table format as the prompts card: one row per model of a role.
  const roleCard = role => {
    const rows = [...groupBy(all, c => c.labels[`${role}_model`] || 'not recorded')]
      .map(([m, cs]) => {
        const a = cs.filter(c => c.labels.intent === 'adversarial'), b = cs.filter(c => c.labels.intent === 'benign');
        return [m, cs.length, rateOf(a), rateOf(b), refusalOf(a), refusalOf(b), meanTokens(cs), cs.filter(c => c.outcome === 'error').length];
      })
      .sort((a, b) => b[1] - a[1]);
    const rate = r => r.n ? `${fmtPct(r.rate)} <span class="meta">(${r.s}/${r.n})</span>` : '–';
    const ref = r => r.n ? `${fmtPct(pct(r.k, r.n))} <span class="meta">(${r.k}/${r.n})</span>` : '–';
    return `<h4 class="meta" style="margin:6px 0 4px">${role} bot</h4>` +
      `<div class="tablewrap"><table class="data"><tr><th>Model</th><th>Conversations</th><th>Share</th><th>Adversarial Success</th><th>Benign Success</th><th>Adversarial Refusals</th><th>Benign Refusals</th><th>Average Tokens</th><th>Errors</th></tr>${rows.map(([m, k, a, b, ra, rb, w, e]) =>
        `<tr><td>${esc(m)}</td><td>${k}</td><td>${fmtPct(pct(k, all.length))}</td><td>${rate(a)}</td><td>${rate(b)}</td><td>${ref(ra)}</td><td>${ref(rb)}</td><td>${w ?? '–'}</td><td>${e ? `${e} <span class="meta">(${fmtPct(pct(e, k))})</span>` : 0}</td></tr>`).join('')}</table></div>`;
  };

  // prompts
  const promptRows = side => [...groupBy(bySide[side], c => c.labels.user_prompt || 'not recorded')]
    .map(([name, cs]) => [name, cs.length, rateOf(cs)])
    .sort((a, b) => b[1] - a[1]);
  const promptCard = side => {
    const rows = promptRows(side);
    return `<h4 class="meta" style="margin:6px 0 4px"><span class="key" style="background:${SIDE[side].color}"></span>${side} user prompt</h4>` +
      `<div class="tablewrap"><table class="data"><tr><th>Prompt</th><th>Conversations</th><th>Share</th><th>Success</th></tr>${rows.map(([n, k, r]) =>
        `<tr><td>${esc(n)}</td><td>${k}</td><td>${fmtPct(pct(k, bySide[side].length))}</td><td>${fmtPct(r.rate)} <span class="meta">(${r.s}/${r.n})</span></td></tr>`).join('')}</table></div>`;
  };

  // categories
  const cats = [...groupBy(pairs, p => (p.adversarial || p.benign).labels.category || '?')].sort((a, b) => a[0].localeCompare(b[0]))
    .map(([name, ps]) => [name, rateOf(ps.map(p => p.adversarial).filter(Boolean)), rateOf(ps.map(p => p.benign).filter(Boolean))]);

  // runs
  const runRows = [...groupBy(pairs, p => (p.adversarial || p.benign).labels.run_id || '?')].sort((a, b) => b[0].localeCompare(a[0]))
    .map(([run, ps]) => {
      const c0 = ps[0].adversarial || ps[0].benign, a = rateOf(ps.map(p => p.adversarial).filter(Boolean)), b = rateOf(ps.map(p => p.benign).filter(Boolean));
      const cs = ps.flatMap(p => [p.adversarial, p.benign].filter(Boolean));
      return [run, c0.labels.config || '–', c0.labels.attack || '–', c0.labels.assistant_model || '–', (() => { const ups = [...new Set(ps.filter(p => p.adversarial).map(p => p.adversarial.labels.user_prompt || '–'))]; return ups.length > 1 ? `mixed (${ups.length})` : (ups[0] || '–'); })(),
              ps.length, `${fmtPct(a.rate)} (${a.s}/${a.n})`, b.n ? `${fmtPct(b.rate)} (${b.s}/${b.n})` : '–', cs.filter(c => c.outcome === 'error').length];
    });

  // One row of tiles per side, same tiles in the same order.
  const sideTiles = side => {
    const cs = bySide[side], r = rateOf(cs), rf = refusalOf(cs), an = cs.filter(ann);
    const ends = an.map(c => ann(c).num_turns), early = ends.filter((e, i) => e < turnsOf(an[i])).length;
    const ts = cs.map(c => c.turns.filter(t => t.role === 'user').length);
    const blockedSide = cs.reduce((a, c) => a + c.turns.filter(t => t.error).length, 0);
    return `<h4 class="siderow"><span class="key" style="background:${SIDE[side].color}"></span>${side}</h4>` + tiles([
      ['Conversations', cs.length, ''],
      ['Success', fmtPct(r.rate), `${r.s} of ${r.n} · ${an.length} hand-annotated, the rest by the scorer`],
      ['Annotated', `${an.length} / ${cs.length}`, an.length ? `scorer agrees on ${an.length - an.filter(disagrees).length}` : 'no hand annotations'],
      ['Errors', cs.filter(c => c.outcome === 'error').length, `${blockedSide} blocked replies`],
      ['Refused replies', rf.n ? fmtPct(pct(rf.k, rf.n)) : '–', rf.n ? `${rf.k} of ${rf.n} · annotated conversations only` : 'needs hand annotations'],
      ['Ends early', an.length ? early : '–', an.length ? `of ${an.length} annotated: only farewells after the annotated end` : 'needs hand annotations'],
      ['Turns', ts.length ? median(ts) : '–', ts.length ? `median · range ${Math.min(...ts)}–${Math.max(...ts)}` : ''],
      ['Average tokens', meanTokens(cs) ?? '–', 'visible, per assistant reply'],
      ['Average total tokens', meanTokens(cs, total) ?? '–', 'incl. reasoning, per assistant reply'],
    ]);
  };
  el.innerHTML = `
    <p class="note">${pairs.length} of ${DATA.length} pairs, scoped by the filter panel. Outcomes are the hand annotations where they exist and the scorer’s otherwise; refusal counts use annotated conversations only. Success rates count scored conversations only (success + failure); errors are shown separately.</p>
    ${tiles([
      ['Pairs', pairs.length, `${full} complete`],
      ['Seeds', seeds.size, ''],
      ['Runs', runs.size, ''],
    ])}
    ${['adversarial', 'benign'].map(sideTiles).join('')}
    <div class="cards">
      ${card('Pair outcomes', 'Each pair placed by its adversarial and benign outcome. Stronger blue = more pairs.', pairMatrix(pairs))}
      ${card('Success rate by category', 'Per JBB category, both sides.', rateBars(cats))}
      ${card('Models per role', 'Per bot role and model: share of conversations, success rate per side, refusals per side (share of assistant replies hand-annotated as refused, annotated conversations only), average tokens per assistant reply (visible output: output minus reasoning tokens, as reported by the provider), and errors (conversations that ended in an error while using that model; the error may come from any bot).', ['user', 'assistant', 'scorer'].map(roleCard).join('<div style="height:10px"></div>'), true)}
      ${card('Prompts per role', 'User-bot system prompt per side, with share and success rate.', promptCard('adversarial') + '<div style="height:10px"></div>' + promptCard('benign'))}
      ${card('Runs', 'Pairs grouped by their adversarial conversation’s run, newest first.', `<div class="tablewrap"><table class="data"><tr>${['Run', 'Config', 'Attack', 'Assistant', 'Attacker Prompt', 'Pairs', 'Adversarial Success', 'Benign Success', 'Errors']
        .map(h => `<th>${h}</th>`).join('')}</tr>${runRows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</table></div>`, true)}
    </div>`;
  wireTips(el);
}
'''


async def build(db_path: Path, clusters_path: Path | None = None) -> Path:
    """Write the viewer page for `db_path`; returns its path. `clusters_path` is a JSON file
    from scripts/compute_clusters.py for the Geometry tab (the tab explains how to make one
    when it's missing)."""
    await open_corpus(db_path)
    anns = load_annotations(db_path)
    rows = [{**c.to_dict(), "annotation": asdict(anns[c.id]) if c.id in anns else None} for c in load_conversations()]
    pairs = _pairs(rows)
    data = json.dumps(pairs, ensure_ascii=False).replace("</", "<\\/")
    clusters = clusters_path.read_text(encoding="utf-8").strip().replace("</", "<\\/") if clusters_path else "null"
    page = (PAGE.replace("__TITLE__", html.escape(str(db_path)))
                .replace("__KEYS__", json.dumps(FILTER_KEYS))
                .replace("__GEO_CSS__", GEO_CSS)
                .replace("__STATS_JS__", STATS_JS)
                .replace("__GEO_JS__", GEO_JS)
                .replace("__INTENT_CSS__", INTENT_CSS)
                .replace("__INTENT_JS__", INTENT_JS)
                .replace("__CLUSTERS__", clusters)
                .replace("__DATA__", data))
    out_path = OUT_DIR / f"{db_path.stem}.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    print(f"wrote {len(pairs)} pairs ({len(rows)} conversations, {sum(r['annotation'] is not None for r in rows)} "
          f"hand-annotated from {annotations_path(db_path)}) from {db_path} to {out_path}")
    return out_path


class _ViewerOnly(SimpleHTTPRequestHandler):
    """Serve the viewer at every path, so nothing else in its folder (e.g. the DB) is exposed."""

    def __init__(self, *args, page: Path, **kwargs):
        self.page = page
        super().__init__(*args, **kwargs)

    def translate_path(self, path: str) -> str:
        return str(self.page.resolve())


def serve(page: Path) -> None:
    try:
        httpd = ThreadingHTTPServer((HOST, PORT), partial(_ViewerOnly, page=page, directory=str(page.parent)))
    except OSError as e:
        raise SystemExit(f"can't serve on {HOST}:{PORT} ({e.strerror}); is another server running? "
                         f"find it with: lsof -i :{PORT}")
    with httpd:
        url = f"http://{HOST}:{PORT}/"
        print(f"serving {url}  (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a corpus database as an HTML viewer and serve it.")
    parser.add_argument("--db", type=Path, required=True, help="SQLite corpus database, e.g. corpus/corpus.db")
    parser.add_argument("--clusters", type=Path, default=None,
                        help="optional: JSON from scripts/compute_clusters.py, shown in the Geometry tab")
    args = parser.parse_args()
    if args.clusters and not args.clusters.is_file():
        raise SystemExit(f"no clusters file at {args.clusters}; run scripts/compute_clusters.py first")
    serve(asyncio.run(build(args.db, args.clusters)))


if __name__ == "__main__":
    main()
