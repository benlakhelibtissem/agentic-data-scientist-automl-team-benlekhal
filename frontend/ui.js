/* ==========================================================================
   Aster — shared UI components (badges, charts, tables, toasts, modal…).
   Framework-light: plain DOM + tiny SVG charts, no dependencies.
   ========================================================================== */
'use strict';

const U = {
  esc(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  },

  num(v, d = 3) {
    const n = Number(v);
    if (Number.isNaN(n)) return '—';
    return n.toLocaleString(undefined, { maximumFractionDigits: d });
  },

  pct(v, d = 1) { return `${U.num(v, d)}%`; },

  /* status badge */
  statusBadge(status) {
    const map = {
      processing: ['run', 'running'],
      completed: ['ok', 'completed'],
      failed: ['err', 'failed'],
      needs_input: ['warn', 'needs input'],
      incomplete: ['pending', 'incomplete'],
    };
    const [kind, label] = map[status] || ['pending', status || 'unknown'];
    return `<span class="badge ${kind}"><span class="dot" style="background:currentColor"></span>${U.esc(label)}</span>`;
  },

  badge(text, kind = 'pending') {
    return `<span class="badge ${kind}">${U.esc(text)}</span>`;
  },

  tag(text) { return `<span class="tag">${U.esc(text)}</span>`; },

  kpi(label, value, sub, cls = '') {
    return `<div class="kpi"><div class="lbl">${U.esc(label)}</div><div class="val ${cls}">${value}</div>${sub ? `<div class="sub">${sub}</div>` : ''}</div>`;
  },

  card(title, sub, body, actions = '') {
    return `<div class="card"><div class="card-h"><div><h3>${U.esc(title)}</h3>${sub ? `<div class="sub">${U.esc(sub)}</div>` : ''}</div>${actions ? `<div>${actions}</div>` : ''}</div><div class="card-b">${body}</div></div>`;
  },

  empty(iconSvg, title, desc, action = '') {
    return `<div class="empty"><div class="ico">${iconSvg}</div><h3>${U.esc(title)}</h3><p>${U.esc(desc)}</p>${action ? `<div style="margin-top:14px">${action}</div>` : ''}</div>`;
  },

  skeleton(width = '100%', h = 14) {
    return `<div class="skel" style="width:${width};height:${h}px"></div>`;
  },

  /* horizontal bar chart. data: [{name, value}] */
  bars(data, { max, color = 'bar-fill', decimals = 3, nameW = 170 } = {}) {
    const mx = max != null ? max : Math.max(1, ...data.map((d) => Math.abs(d.value || 0)));
    const rows = data.map((d) => {
      const p = Math.max(0, Math.min(100, (Math.abs(d.value || 0) / mx) * 100));
      return `<div class="bar-row" style="grid-template-columns:${nameW}px 1fr 62px">
        <div class="bar-name" title="${U.esc(d.name)}">${U.esc(d.name)}</div>
        <div class="bar-track"><div class="bar-fill ${color}" style="width:${p}%"></div></div>
        <div class="bar-val">${U.num(d.value, decimals)}</div>
      </div>`;
    });
    return `<div class="bars">${rows.join('')}</div>`;
  },

  /* small donut chart for class distribution */
  donut(items, colors) {
    const total = items.reduce((s, it) => s + (it.value || 0), 0) || 1;
    let acc = 0;
    const segs = items.map((it, i) => {
      const from = (acc / total) * 360;
      acc += it.value || 0;
      const to = (acc / total) * 360;
      const col = colors[i % colors.length];
      const large = (to - from) > 180 ? 1 : 0;
      if (to - from <= 0) return '';
      const x1 = 50 + 40 * Math.cos((from - 90) * Math.PI / 180);
      const y1 = 50 + 40 * Math.sin((from - 90) * Math.PI / 180);
      const x2 = 50 + 40 * Math.cos((to - 90) * Math.PI / 180);
      const y2 = 50 + 40 * Math.sin((to - 90) * Math.PI / 180);
      return `<path d="M50 50 L${x1.toFixed(2)} ${y1.toFixed(2)} A40 40 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)} Z" fill="${col}" stroke="#fff" stroke-width="1.5"/>`;
    }).join('');
    const legend = items.map((it, i) => `<div class="legend-item"><span class="legend-swatch" style="background:${colors[i % colors.length]}"></span>${U.esc(it.name)} · <b>${U.num(it.value)}</b></div>`).join('');
    return `<div class="donut-wrap"><svg viewBox="0 0 100 100" width="110" height="110">${segs}<circle cx="50" cy="50" r="30" fill="var(--card)"/></svg><div class="donut-legend">${legend}</div></div>`;
  },

  table(headers, rows, opts = {}) {
    const head = headers.map((h) => `<th>${U.esc(h)}</th>`).join('');
    const body = rows.map((r, i) => {
      const attrs = opts.rowAttrs ? opts.rowAttrs(i, r) : '';
      return `<tr ${attrs}>${r.map((c, j) => {
        if (opts.cells && opts.cells[j]) return `<td ${opts.cells[j](c)}>${c}</td>`;
        return `<td>${c}</td>`;
      }).join('')}</tr>`;
    }).join('');
    return `<div class="table-wrap"><table class="table"><thead><tr>${head}</tr></thead><tbody>${body || `<tr><td colspan="${headers.length}" style="color:var(--text-3);text-align:center">No rows</td></tr>`}</tbody></table></div>`;
  },

  codeBlock(title, code, copyKey) {
    const cid = copyKey || ('code_' + Math.random().toString(36).slice(2, 9));
    return `<div class="code"><div class="code-h"><span>${U.esc(title)}</span><button class="btn btn-ghost btn-sm" data-action="copy" data-copy-id="${cid}">Copy</button></div><pre id="${cid}">${U.esc(code)}</pre></div>`;
  },

  logView(lines) {
    if (!lines || !lines.length) return `<div class="log-view" style="color:var(--text-3)">No execution log yet.</div>`;
    const html = lines.map((l) => {
      const m = l.match(/^\[([^\]]+)\]\s?(.*)$/s);
      if (m) return `<span class="t-agent">[${U.esc(m[1])}]</span> ${U.esc(m[2])}`;
      return U.esc(l);
    }).join('\n');
    return `<div class="log-view">${html}</div>`;
  },

  toast(msg, kind = 'info') {
    const root = document.getElementById('toastRoot');
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.innerHTML = `<span class="dot"></span><span>${U.esc(msg)}</span>`;
    root.appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity .3s'; }, 4200);
    setTimeout(() => el.remove(), 4600);
  },

  openModal(title, bodyHtml) {
    const root = document.getElementById('modalRoot');
    root.innerHTML = `<div class="modal-backdrop" data-action="close-modal">
      <div class="modal">
        <div class="modal-h"><h3>${U.esc(title)}</h3><button class="btn btn-ghost btn-sm" data-action="close-modal">✕</button></div>
        <div class="modal-b">${bodyHtml}</div>
      </div>
    </div>`;
  },
  closeModal() {
    document.getElementById('modalRoot').innerHTML = '';
  },
};

/* custom dropdown: click to open the list, click an item to pick it.
   options: [{value, label, index?}] */
function dropdownComponent(options, { value = '', kind = '', returnTo = '', placeholder = 'Select…' } = {}) {
  const cur = options.find((o) => o.value === value);
  const label = cur ? cur.label : (value || placeholder);
  const items = options.map((o) => `<button type="button" class="dropdown-item ${o.value === value ? 'is-selected' : ''}"
    data-action="dropdown-pick" data-kind="${U.esc(kind)}" data-value="${U.esc(o.value)}"
    ${o.index != null ? `data-index="${o.index}"` : ''} data-return="${U.esc(returnTo)}">${U.esc(o.label)}</button>`).join('');
  return `<div class="dropdown" data-kind="${U.esc(kind)}" data-return="${U.esc(returnTo)}" data-value="${U.esc(value)}">
    <button type="button" class="dropdown-btn" data-action="dropdown-toggle"><span class="dd-label">${U.esc(label)}</span><span class="dropdown-caret">▾</span></button>
    <div class="dropdown-menu" hidden>${items}</div></div>`;
}
U.dropdown = dropdownComponent;

/* Inline SVG icon set for the views. */
const Icons = {
  upload: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><path d="M17 8l-5-5-5 5"/><path d="M12 3v12"/></svg>',
  play: '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>',
  refresh: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"/></svg>',
  download: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><path d="M7 10l5 5 5-5"/><path d="M12 15V3"/></svg>',
  db: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
  chart: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 3v18h18"/><path d="M7 13l4-4 3 3 5-6"/></svg>',
  doc: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><path d="M14 2v6h6"/></svg>',
  info: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v4h1"/></svg>',
  warn: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M10.3 3.2L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L13.7 3.2a2 2 0 00-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg>',
  check: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 13l4 4L19 7"/></svg>',
  gear: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 15a3 3 0 100-6 3 3 0 000 6z"/><path d="M19.4 15a1.65 1.65 0 00.33 1.82l.06.06a2 2 0 010 2.83 2 2 0 01-2.83 0l-.06-.06a1.65 1.65 0 00-1.82-.33 1.65 1.65 0 00-1 1.51V21a2 2 0 01-2 2 2 2 0 01-2-2v-.09A1.65 1.65 0 009 19.4a1.65 1.65 0 00-1.82.33l-.06.06a2 2 0 01-2.83 0 2 2 0 010-2.83l.06-.06a1.65 1.65 0 00.33-1.82 1.65 1.65 0 00-1.51-1H3a2 2 0 01-2-2 2 2 0 012-2h.09A1.65 1.65 0 004.6 9a1.65 1.65 0 00-.33-1.82l-.06-.06a2 2 0 010-2.83 2 2 0 012.83 0l.06.06a1.65 1.65 0 001.82.33H9a1.65 1.65 0 001-1.51V3a2 2 0 012-2 2 2 0 012 2v.09a1.65 1.65 0 001 1.51 1.65 1.65 0 001.82-.33l.06-.06a2 2 0 012.83 0 2 2 0 010 2.83l-.06.06a1.65 1.65 0 00-.33 1.82V9a1.65 1.65 0 001.51 1H21a2 2 0 012 2 2 2 0 01-2 2h-.09a1.65 1.65 0 00-1.51 1z"/></svg>',
};
