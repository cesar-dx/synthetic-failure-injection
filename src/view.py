"""
Generate a self-contained HTML viewer for synthetic failure trajectories.

Usage:
    python src/view.py                        # writes viewer.html and opens it
    python src/view.py --out path/to/out.html # custom output path
    python src/view.py --no-open              # generate without opening browser
"""
from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

ROOT        = Path(__file__).parent.parent
TRAJ_SYN    = ROOT / "data" / "trajectories" / "synthetic_failures"
OUT_DEFAULT = ROOT / "viewer.html"


def load_synthetic_trajectories() -> list[dict]:
    records: list[dict] = []
    if not TRAJ_SYN.exists():
        return records
    for combo_dir in sorted(TRAJ_SYN.iterdir()):
        if not combo_dir.is_dir():
            continue
        for p in sorted(combo_dir.glob("*.json")):
            with open(p) as f:
                data = json.load(f)
            data["_combo"] = combo_dir.name
            records.append(data)
    return records


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Synthetic Failure Viewer</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 14px;
    background: #f1f5f9;
    display: flex;
    height: 100vh;
    overflow: hidden;
    color: #1e293b;
  }

  /* ── Sidebar ───────────────────────────────────────────── */
  #sidebar {
    width: 300px;
    flex-shrink: 0;
    background: #0f172a;
    color: #cbd5e1;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  #sidebar-header {
    padding: 18px 16px 14px;
    font-weight: 700;
    font-size: 15px;
    color: #f8fafc;
    border-bottom: 1px solid #1e293b;
    flex-shrink: 0;
    line-height: 1.3;
  }
  #sidebar-header small {
    display: block;
    font-size: 11px;
    font-weight: 400;
    color: #475569;
    margin-top: 3px;
  }
  #filters {
    padding: 10px 12px;
    border-bottom: 1px solid #1e293b;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  #filters select, #search {
    width: 100%;
    padding: 6px 9px;
    background: #1e293b;
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
    outline: none;
  }
  #search::placeholder { color: #475569; }
  #traj-list { overflow-y: auto; flex: 1; }

  .traj-item {
    padding: 11px 14px;
    cursor: pointer;
    border-bottom: 1px solid #1e293b;
    transition: background 0.12s;
  }
  .traj-item:hover { background: #1e293b; }
  .traj-item.active {
    background: #172554;
    border-left: 3px solid #60a5fa;
    padding-left: 11px;
  }
  .traj-item-id { font-size: 12px; font-weight: 600; color: #93c5fd; }
  .traj-item-meta { font-size: 11px; color: #64748b; margin-top: 2px; }
  .error-pill {
    display: inline-block;
    font-size: 10px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 10px;
    margin-top: 5px;
    background: #450a0a;
    color: #fca5a5;
    letter-spacing: 0.02em;
  }

  /* ── Main panel ─────────────────────────────────────────── */
  #main { flex: 1; overflow-y: auto; padding: 28px 32px; scroll-behavior: smooth; }

  #placeholder {
    display: flex; align-items: center; justify-content: center;
    height: 100%; flex-direction: column; gap: 10px; color: #94a3b8;
  }
  #placeholder .icon { font-size: 40px; }
  #placeholder p { font-size: 14px; }

  /* ── Header card ──────────────────────────────────────────*/
  .detail-header {
    background: white;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }
  .detail-title { font-size: 22px; font-weight: 700; color: #0f172a; }
  .tag-row { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 7px; }
  .tag {
    font-size: 11px; font-weight: 600;
    padding: 4px 10px; border-radius: 20px;
  }
  .tag-model    { background: #eff6ff; color: #1d4ed8; }
  .tag-strategy { background: #f0fdf4; color: #15803d; }
  .tag-error    { background: #fff1f2; color: #be123c; }
  .tag-turn     { background: #fefce8; color: #854d0e; }

  /* ── Rationale box ────────────────────────────────────────*/
  .rationale-box {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }
  .rationale-box .rat-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #92400e;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .rationale-box p {
    font-size: 13px;
    line-height: 1.7;
    color: #44403c;
  }
  .rationale-box code {
    background: rgba(0,0,0,0.07);
    border-radius: 4px;
    padding: 1px 5px;
    font-family: 'SF Mono', 'Fira Code', monospace;
    font-size: 12px;
    color: #7c2d12;
  }
  .rationale-box strong { color: #1c1917; }

  /* ── Before / After ──────────────────────────────────────*/
  .comparison {
    background: white;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }
  .section-title {
    font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.07em;
    color: #64748b; margin-bottom: 14px;
  }
  .comp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .comp-col { border-radius: 8px; padding: 14px; }
  .comp-original { background: #f0fdf4; border: 1px solid #bbf7d0; }
  .comp-injected { background: #fff1f2; border: 1px solid #fecdd3; }
  .comp-col h4 {
    font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.05em;
    margin-bottom: 10px;
  }
  .comp-original h4 { color: #15803d; }
  .comp-injected h4 { color: #be123c; }
  .mono {
    font-family: 'SF Mono', 'Fira Code', 'Monaco', monospace;
    font-size: 12px; padding: 5px 9px;
    border-radius: 5px; margin-bottom: 5px;
    background: rgba(0,0,0,0.05);
    word-break: break-all; line-height: 1.6;
  }
  .comp-original .mono { color: #14532d; }
  .comp-injected .mono { color: #9f1239; }
  .no-calls { color: #94a3b8; font-style: italic; font-size: 12px; }

  /* ── Turn cards ───────────────────────────────────────────*/
  .turns-section { margin-top: 4px; }

  /* Scroll-in animation */
  .turn-card {
    background: white;
    border-radius: 12px;
    padding: 0;
    margin-bottom: 12px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    border-left: 4px solid #e2e8f0;
    opacity: 0;
    transform: translateY(18px);
    transition: opacity 0.35s ease, transform 0.35s ease, box-shadow 0.2s ease;
    cursor: default;
    position: relative;
    overflow: visible;
  }
  .turn-card.visible {
    opacity: 1;
    transform: translateY(0);
  }
  .turn-card:hover {
    box-shadow: 0 4px 16px rgba(0,0,0,0.12);
  }
  .turn-card.is-injected {
    border-left-color: #ef4444;
    background: #fffafa;
  }

  .turn-inner { padding: 16px 20px; }

  .turn-card-header {
    display: flex; align-items: center;
    gap: 8px; margin-bottom: 12px;
  }
  .turn-num {
    font-size: 11px; font-weight: 700;
    color: #94a3b8; text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .injected-badge {
    font-size: 10px; font-weight: 700;
    padding: 2px 8px; border-radius: 10px;
    background: #ef4444; color: white;
    letter-spacing: 0.04em;
  }

  .field-label {
    font-size: 10px; font-weight: 700;
    color: #94a3b8; text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 5px; margin-top: 12px;
  }
  .user-message { color: #334155; line-height: 1.65; font-size: 13.5px; }

  .tc-row {
    font-family: 'SF Mono', 'Fira Code', 'Monaco', monospace;
    font-size: 12px; padding: 6px 10px;
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 6px; margin-bottom: 5px;
    color: #1e40af; word-break: break-all; line-height: 1.5;
    transition: background 0.15s;
  }
  .turn-card.is-injected .tc-row {
    background: #fff1f2; border-color: #fecdd3; color: #be123c;
  }

  /* ── Hover tooltip ────────────────────────────────────────*/
  .turn-tooltip {
    display: none;
    position: absolute;
    bottom: calc(100% + 8px);
    left: 0; right: 0;
    background: #1e293b;
    color: #e2e8f0;
    font-size: 12px;
    line-height: 1.6;
    padding: 10px 14px;
    border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    z-index: 100;
    pointer-events: none;
  }
  .turn-tooltip::after {
    content: '';
    position: absolute;
    top: 100%; left: 20px;
    border: 6px solid transparent;
    border-top-color: #1e293b;
  }
  .turn-card:hover .turn-tooltip { display: block; }
  .turn-tooltip .tt-label {
    font-size: 10px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.06em;
    color: #94a3b8; margin-bottom: 5px;
  }
  .turn-tooltip .tt-injected-note {
    margin-top: 8px; padding-top: 8px;
    border-top: 1px solid #334155;
    color: #fca5a5;
  }
</style>
</head>
<body>

<div id="sidebar">
  <div id="sidebar-header">
    Synthetic Failure Viewer
    <small id="count-label">Loading…</small>
  </div>
  <div id="filters">
    <input id="search" type="text" placeholder="Search by ID…">
    <select id="filter-strategy">
      <option value="">All strategies</option>
      <option value="zero_shot">Zero-shot</option>
      <option value="few_shot">Few-shot</option>
      <option value="cot">Chain-of-thought (CoT)</option>
    </select>
    <select id="filter-error">
      <option value="">All error types</option>
      <option value="wrong_parameter_value">wrong_parameter_value</option>
      <option value="wrong_tool_selected">wrong_tool_selected</option>
      <option value="missing_prerequisite_call">missing_prerequisite_call</option>
      <option value="redundant_call">redundant_call</option>
      <option value="constraint_violation">constraint_violation</option>
    </select>
  </div>
  <div id="traj-list"></div>
</div>

<div id="main">
  <div id="placeholder">
    <div class="icon">🔬</div>
    <p>Select a trajectory from the sidebar to review it.</p>
  </div>
  <div id="detail" style="display:none"></div>
</div>

<script>
const DATA = DATA_JSON_PLACEHOLDER;

// ── Plain-English tool descriptions ──────────────────────────────────────────
function describeCall(c) {
  const a = c.arguments || {};
  const n = c.name || '';
  const map = {
    cd:                   a => `navigate into folder <strong>"${a.folder}"</strong>`,
    mkdir:                a => `create a new directory <strong>"${a.dir_name}"</strong>`,
    mv:                   a => `move <strong>"${a.source}"</strong> → <strong>"${a.destination}"</strong>`,
    cp:                   a => `copy <strong>"${a.source}"</strong> to <strong>"${a.destination}"</strong>`,
    rm:                   a => `delete <strong>"${a.file_name || a.dir_name}"</strong>`,
    touch:                a => `create an empty file <strong>"${a.file_name}"</strong>`,
    cat:                  a => `read the contents of <strong>"${a.file_name}"</strong>`,
    echo:                 a => `write text into <strong>"${a.file_name}"</strong>`,
    grep:                 a => `search for <strong>"${a.pattern}"</strong> inside <strong>"${a.file_name}"</strong>`,
    diff:                 a => `compare <strong>"${a.file_name1}"</strong> and <strong>"${a.file_name2}"</strong> line by line`,
    sort:                 a => `sort the lines of <strong>"${Object.values(a)[0] || 'file'}"</strong>`,
    ls:                   a => `list files in the current directory`,
    find:                 a => `search the filesystem for <strong>"${a.name || a.pattern || ''}"</strong>`,
    tail:                 a => `read the last ${a.lines || ''} lines of <strong>"${a.file_name}"</strong>`,
    head:                 a => `read the first ${a.lines || ''} lines of <strong>"${a.file_name}"</strong>`,
    wc:                   a => `count lines/words in <strong>"${a.file_name}"</strong>`,
    du:                   a => `check disk usage`,
    authenticate_twitter: a => `log in to Twitter as <strong>"${a.username}"</strong>`,
    post_tweet:           a => `post a tweet`,
    retweet:              a => `retweet tweet #${a.tweet_id}`,
    comment:              a => `reply to tweet #${a.tweet_id} with <strong>"${a.comment_content}"</strong>`,
    follow_user:          a => `follow user <strong>"${a.username}"</strong>`,
    unfollow_user:        a => `unfollow user <strong>"${a.username}"</strong>`,
    get_user_tweets:      a => `fetch tweets from <strong>"${a.username}"</strong>`,
    send_message:         a => `send a message to <strong>"${a.receiver || a.recipient}"</strong>`,
    get_messages:         a => `retrieve messages`,
    create_ticket:        a => `create a new support ticket`,
    close_ticket:         a => `close ticket #${a.ticket_id}`,
    get_ticket:           a => `look up ticket #${a.ticket_id}`,
    place_order:          a => `place a ${a.order_type || ''} trade order for <strong>${a.symbol || ''}</strong>`,
    get_portfolio:        a => `fetch the current portfolio`,
    search_flights:       a => `search for flights from <strong>${a.origin}</strong> to <strong>${a.destination}</strong>`,
    book_flight:          a => `book flight <strong>${a.flight_id || ''}</strong>`,
    accelerate:           a => `accelerate the vehicle`,
    brake:                a => `apply the brakes`,
    set_navigation:       a => `set navigation destination to <strong>${a.destination || ''}</strong>`,
  };
  const fn = map[n];
  if (fn) return fn(a);
  // Generic fallback
  const args = Object.entries(a).map(([k,v]) => `${k}="${v}"`).join(', ');
  return `call <strong>${n}(${args})</strong>`;
}

// ── Error type plain-English ─────────────────────────────────────────────────
const ERROR_DEFS = {
  wrong_parameter_value:    'The right tool is called, but one or more arguments contain an incorrect value.',
  wrong_tool_selected:      'The wrong tool is used entirely — it cannot accomplish what the user asked for.',
  missing_prerequisite_call:'A required setup step (that must happen before this one) is omitted.',
  redundant_call:           'An unnecessary or duplicate tool call is added that shouldn\'t be there.',
  constraint_violation:     'A tool is called in a way that directly violates an explicit constraint in the instructions.',
};

const ERROR_PLAUSIBILITY = {
  wrong_parameter_value:    'This is easy to miss because the tool name looks correct — only the argument value is wrong.',
  wrong_tool_selected:      'Both the original and the replacement are legitimate tools, making the swap look like a reasonable alternative.',
  missing_prerequisite_call:'The omitted step is subtle — jumping ahead can look like a shortcut a real agent might take.',
  redundant_call:           'The extra call looks like over-caution or defensive checking, not an obvious error.',
  constraint_violation:     'The constraint is embedded in the instructions and requires careful reading to notice.',
};

const STRATEGY_DEFS = {
  zero_shot: 'Zero-shot: the injection model rewrote the turn directly, without examples or extra reasoning.',
  few_shot:  'Few-shot: the injection model was shown examples of real organic failures before rewriting, to match their naturalistic style.',
  cot:       'Chain-of-thought: the model first reasoned through the ripple effects of the injection (which downstream turns it would affect), then rewrote the turn to minimise inconsistency.',
};

// ── Rationale text ───────────────────────────────────────────────────────────
function buildRationale(rec) {
  const injTurn   = rec.injected_turn_index;
  const errType   = rec.injected_error_type;
  const origCalls = (rec.original_turn || {}).parsed_tool_calls || [];
  const injData   = (rec.turns || []).find(t => t.turn_index === injTurn) || {};
  const injCalls  = injData.parsed_tool_calls || [];
  const nTurns    = (rec.turns || []).length;
  const firstUser = ((rec.turns || [])[0] || {}).user_message || '';

  const origNames = origCalls.map(c => `<code>${c.name}()</code>`).join(' + ');
  const injNames  = injCalls.map(c => `<code>${c.name}()</code>`).join(' + ');

  const taskSnippet = firstUser.length > 120
    ? firstUser.slice(0, 120) + '…'
    : firstUser;

  let p = `This ${nTurns}-turn conversation starts with the user asking: <em>"${taskSnippet}"</em><br><br>`;

  p += `At <strong>Turn ${injTurn}</strong>, a <strong>${errType}</strong> error was injected. `;
  p += `${ERROR_DEFS[errType] || ''} `;

  if (origNames && injNames && origNames !== injNames) {
    p += `The correct response calls ${origNames}; the injected version calls ${injNames} instead. `;
  } else if (origNames && !injNames) {
    p += `The correct response calls ${origNames}; the injected version makes no tool call at all. `;
  }

  p += `<br><br><strong>Why it looks plausible:</strong> ${ERROR_PLAUSIBILITY[errType] || ''}`;
  p += `<br><strong>Generation method:</strong> ${STRATEGY_DEFS[rec.injection_strategy] || rec.injection_strategy}`;

  return p;
}

// ── Turn hover tooltip text ──────────────────────────────────────────────────
function buildTooltip(turn, rec) {
  const calls  = turn.parsed_tool_calls || [];
  const isInj  = turn.turn_index === rec.injected_turn_index;
  const origCalls = (rec.original_turn || {}).parsed_tool_calls || [];

  let html = `<div class="tt-label">What is happening in this turn?</div>`;

  if (calls.length === 0) {
    html += `The model responded to the user's message without making any tool calls.`;
  } else {
    const descs = calls.map(c => describeCall(c));
    if (descs.length === 1) {
      html += `The model ${descs[0]}.`;
    } else {
      const last = descs[descs.length - 1];
      html += `The model ${descs.slice(0, -1).join(', then ')}${descs.length > 2 ? ',' : ''} and then ${last}.`;
    }
  }

  if (isInj) {
    const origDescs = origCalls.map(c => describeCall(c));
    html += `<div class="tt-injected-note">`;
    html += `⚠️ <strong>This is the injected turn.</strong> `;
    if (origDescs.length > 0) {
      html += `Originally the model would ${origDescs.join(' and ')}.`;
    }
    html += ` The error type is <strong>${rec.injected_error_type}</strong>.`;
    html += `</div>`;
  }

  return html;
}

// ── Render one full trajectory ───────────────────────────────────────────────
function renderDetail(rec) {
  const injTurn  = rec.injected_turn_index;
  const origCalls = (rec.original_turn || {}).parsed_tool_calls || [];
  const injData   = (rec.turns || []).find(t => t.turn_index === injTurn) || {};
  const injCalls  = injData.parsed_tool_calls || [];

  let html = `
    <div class="detail-header">
      <div class="detail-title">${rec.tc_id}</div>
      <div class="tag-row">
        <span class="tag tag-model">${rec.injection_model}</span>
        <span class="tag tag-strategy">${rec.injection_strategy}</span>
        <span class="tag tag-error">${rec.injected_error_type}</span>
        <span class="tag tag-turn">Turn ${injTurn} injected</span>
      </div>
    </div>

    <div class="rationale-box">
      <div class="rat-title">💡 What was injected and why</div>
      <p>${buildRationale(rec)}</p>
    </div>

    <div class="comparison">
      <div class="section-title">Before vs After — Turn ${injTurn}</div>
      <div class="comp-grid">
        <div class="comp-col comp-original">
          <h4>✓ Original</h4>
          ${origCalls.length
            ? origCalls.map(c => `<div class="mono">${c.name}(${Object.entries(c.arguments||{}).map(([k,v])=>`${k}=${JSON.stringify(v)}`).join(', ')})</div>`).join('')
            : '<div class="no-calls">No tool calls</div>'}
        </div>
        <div class="comp-col comp-injected">
          <h4>✗ Injected (${rec.injected_error_type})</h4>
          ${injCalls.length
            ? injCalls.map(c => `<div class="mono">${c.name}(${Object.entries(c.arguments||{}).map(([k,v])=>`${k}=${JSON.stringify(v)}`).join(', ')})</div>`).join('')
            : '<div class="no-calls">No tool calls</div>'}
        </div>
      </div>
    </div>

    <div class="turns-section">
      <div class="section-title" style="margin-bottom:14px">Full conversation</div>
  `;

  for (const turn of (rec.turns || [])) {
    const isInj = turn.turn_index === injTurn;
    const calls = turn.parsed_tool_calls || [];
    const tooltip = buildTooltip(turn, rec);

    html += `
      <div class="turn-card ${isInj ? 'is-injected' : ''}">
        <div class="turn-tooltip">${tooltip}</div>
        <div class="turn-inner">
          <div class="turn-card-header">
            <span class="turn-num">Turn ${turn.turn_index}</span>
            ${isInj ? `<span class="injected-badge">⚡ INJECTED — ${rec.injected_error_type}</span>` : ''}
          </div>
          <div class="field-label">User</div>
          <div class="user-message">${turn.user_message || ''}</div>
          <div class="field-label">Tool calls</div>
          ${calls.length
            ? calls.map(c => `<div class="tc-row">${c.name}(${Object.entries(c.arguments||{}).map(([k,v])=>`${k}=${JSON.stringify(v)}`).join(', ')})</div>`).join('')
            : '<div class="no-calls" style="font-style:italic;color:#94a3b8;font-size:12px">— no calls parsed —</div>'}
        </div>
      </div>
    `;
  }

  html += '</div>';
  return html;
}

// ── Scroll-in animation via IntersectionObserver ─────────────────────────────
let observer = null;
function setupScrollAnimations() {
  if (observer) observer.disconnect();
  observer = new IntersectionObserver((entries) => {
    entries.forEach((entry, i) => {
      if (entry.isIntersecting) {
        // Stagger each card slightly
        const delay = entry.target.dataset.animDelay || 0;
        setTimeout(() => entry.target.classList.add('visible'), delay);
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.08 });

  document.querySelectorAll('.turn-card').forEach((card, i) => {
    card.dataset.animDelay = i * 60;
    observer.observe(card);
  });
}

// ── Sidebar list ─────────────────────────────────────────────────────────────
function buildList(items) {
  const list = document.getElementById('traj-list');
  list.innerHTML = '';
  document.getElementById('count-label').textContent =
    `${items.length} trajectory${items.length !== 1 ? 'ies' : 'y'}`;

  items.forEach(rec => {
    const div = document.createElement('div');
    div.className = 'traj-item';
    div.innerHTML = `
      <div class="traj-item-id">${rec.tc_id}</div>
      <div class="traj-item-meta">${rec.injection_model} · ${rec.injection_strategy} · turn ${rec.injected_turn_index}</div>
      <span class="error-pill">${rec.injected_error_type}</span>
    `;
    div.addEventListener('click', () => {
      document.querySelectorAll('.traj-item').forEach(el => el.classList.remove('active'));
      div.classList.add('active');

      document.getElementById('placeholder').style.display = 'none';
      const detail = document.getElementById('detail');
      detail.style.display = 'block';
      detail.innerHTML = renderDetail(rec);

      // Scroll to top of main panel, then start animations
      const main = document.getElementById('main');
      main.scrollTo({ top: 0, behavior: 'instant' });
      requestAnimationFrame(setupScrollAnimations);
    });
    list.appendChild(div);
  });
}

function applyFilters() {
  const search   = document.getElementById('search').value.toLowerCase();
  const strategy = document.getElementById('filter-strategy').value;
  const error    = document.getElementById('filter-error').value;
  const filtered = DATA.filter(r =>
    (!search   || r.tc_id.toLowerCase().includes(search)) &&
    (!strategy || r.injection_strategy === strategy) &&
    (!error    || r.injected_error_type === error)
  );
  buildList(filtered);
}

document.getElementById('search').addEventListener('input', applyFilters);
document.getElementById('filter-strategy').addEventListener('change', applyFilters);
document.getElementById('filter-error').addEventListener('change', applyFilters);

buildList(DATA);
</script>
</body>
</html>
"""


def generate(out_path: Path) -> int:
    records = load_synthetic_trajectories()
    if not records:
        print("No synthetic trajectories found. Run inject.py first.")
        return 0

    # Use a unique placeholder that won't collide with any CSS/JS syntax
    data_json = json.dumps(records, ensure_ascii=False)
    html = HTML_TEMPLATE.replace("DATA_JSON_PLACEHOLDER", data_json)
    out_path.write_text(html, encoding="utf-8")
    print(f"Viewer written to: {out_path}  ({len(records)} trajectories)")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML viewer for synthetic trajectories")
    parser.add_argument("--out", default=str(OUT_DEFAULT), help="Output HTML path")
    parser.add_argument("--no-open", action="store_true", help="Don't open browser automatically")
    args = parser.parse_args()

    out_path = Path(args.out)
    n = generate(out_path)
    if n > 0 and not args.no_open:
        webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
