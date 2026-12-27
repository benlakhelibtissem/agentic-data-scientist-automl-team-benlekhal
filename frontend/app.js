/* ==========================================================================
   Aster — application shell: state, routing, polling, events.
   Talks exclusively to the existing backend API through api.js.
   ========================================================================== */
'use strict';

const Store = {
  runs: [],
  settings: null,
  activeRunId: null,
  activeRun: null,
  localCsv: null,          // {file, name, headers, rows, colKinds, colMissing, colUnique, sample, missingTotal, dupes, targetIdx}
  compareSel: new Set(),
  histStatus: 'all',
  histTask: 'all',
  histQ: '',
  predictResult: null,
  riskMode: false,
  pollTimer: null,
  codeCache: {},
  lastSig: '',
};

/* ==========================================================================
   routing
   ========================================================================== */
const VIEW_META = {
  overview: ['overview', 'Research Dashboard'],
  experiments: ['experiments', 'Dataset & Experiment'],
  monitor: ['monitor', 'Run Monitor'],
  results: ['results', 'Experiment Results'],
  ask: ['ask', 'Ask Your Data'],
  history: ['history', 'Experiments'],
  reports: ['reports', 'Reports & Predictions'],
};

function currentView() {
  const h = (location.hash || '').replace('#', '');
  return VIEW_META[h] ? h : 'overview';
}

function navigate(view) {
  const [key, title] = VIEW_META[view] || VIEW_META.overview;
  location.hash = key;
  document.querySelectorAll('#sideNav .nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === key));
  document.getElementById('topCrumb').textContent = key;
  document.getElementById('topTitle').textContent = title;
  render();
}

async function render() {
  const view = currentView();
  const content = document.getElementById('content');
  try {
    const fn = Views[view];
    if (!fn) { navigate('overview'); return; }
    content.innerHTML = fn();
    bindView(view);
    updateChips();
  } catch (err) {
    console.error(err);
    content.innerHTML = `<div class="card"><div class="card-b" style="color:var(--err)">Rendering failed: ${U.esc(err.message)}</div></div>`;
  }
  Store.lastSig = sig();
}

/* change-detection key: only re-render a view when its real data changed */
function sig() {
  const r = Store.activeRun || {};
  return JSON.stringify({
    runs: Store.runs.map((x) => [x.id, x.status, x.best, x.metric]),
    status: r.status,
    steps: (r.steps || []).map((s) => s.node + s.status + (s.seconds || 0)).join('|'),
    log: (r.log || []).length,
    chat: (r.chat || []).length,
    target: r.target,
    predict: Store.predictResult ? Store.predictResult.total : null,
    risk: Store.riskMode,
  });
}

function updateChips() {
  const running = Store.runs.some((r) => r.status === 'processing');
  const badge = document.getElementById('navRunBadge');
  badge.style.display = running ? '' : 'none';
  const chip = document.getElementById('activeRunChip');
  if (Store.activeRun) {
    chip.style.display = '';
    chip.innerHTML = `${U.esc(Store.activeRun.name || Store.activeRun.id)} ${U.statusBadge(Store.activeRun.status)}`;
  } else {
    chip.style.display = 'none';
  }
  const st = Store.settings;
  document.getElementById('engineState').textContent = st && st.configured ? 'Live' : 'offline';
  document.getElementById('engineModel').textContent = (st && st.model) || '—';
}

/* ==========================================================================
   data loading
   ========================================================================== */
async function loadAll() {
  try { Store.settings = await API.settings(); } catch (_) { Store.settings = null; }
  try { Store.runs = await API.listRuns(); } catch (e) { U.toast('Could not load runs: ' + e.message, 'err'); }
  // auto-select a run to show: any live run first, otherwise the newest completed one
  if (!Store.activeRunId) {
    const live = Store.runs.find((x) => x.status === 'processing');
    const done = Store.runs.find((x) => x.status === 'completed');
    if (live) Store.activeRunId = live.id;
    else if (done) Store.activeRunId = done.id;
  }
  if (Store.activeRunId) {
    const r = Store.runs.find((x) => x.id === Store.activeRunId);
    if (r) Store.activeRun = r;
    else Store.activeRunId = null;
  }
  if (Store.activeRun && (Store.activeRun.status === 'processing')) {
    try { Store.activeRun = await API.getRun(Store.activeRun.id); } catch (_) { /* keep last */ }
  }
  updateChips();
}

/* background poller while a run is live or a data view is open */
function startPolling() {
  if (Store.pollTimer) return;
  Store.pollTimer = setInterval(async () => {
    const view = currentView();
    const needsLive = ['monitor', 'results', 'ask', 'reports', 'overview'].includes(view);
    if (needsLive || Store.runs.some((r) => r.status === 'processing')) {
      await loadAll();
      const rerun = ['monitor', 'results', 'ask', 'reports'].includes(view);
      // re-render ONLY when the underlying data actually changed
      // (prevents the classification-report / chat / charts from flickering)
      if (rerun && sig() !== Store.lastSig) render();
    }
  }, 1600);
}
function stopPolling() {
  if (Store.pollTimer) { clearInterval(Store.pollTimer); Store.pollTimer = null; }
}

/* ==========================================================================
   settings modal
   ========================================================================== */
function openSettings() {
  const st = Store.settings || {};
  const saved = localStorage.getItem('aq_groq_key') || '';
  U.openModal('Groq · Qwen settings', `
    <p class="note" style="margin-bottom:12px">Used by the planner, code-generation agents and the AI Data Scientist. Saved to <code>configs/.secrets.json</code> in the project folder (local, git-ignored) so it survives restarts — never hardcoded or printed.</p>
    <div class="field"><label for="setKey">Groq API key</label><input class="input mono" id="setKey" type="password" value="${U.esc(saved)}" placeholder="gsk_..." autocomplete="off" /></div>
    <div class="field"><label for="setModel">Qwen model (Groq)</label>
      ${U.dropdown(['qwen/qwen3.8-27b', 'openai/gpt-oss-120b'].map((m) => ({ value: m, label: m })), { value: st.model || 'qwen/qwen3.8-27b', kind: 'model' })}
    </div>
    <div class="row">
      <button class="btn btn-primary" data-action="save-settings">Save</button>
      <button class="btn btn-danger" data-action="clear-settings">Clear key</button>
    </div>
    <div class="note" style="margin-top:10px" id="settingsStatus">${st.configured ? '✓ Groq configured (' + (st.override_from_env ? 'from GROQ_API_KEY env' : (st.key_source === 'file' ? 'saved in configs/.secrets.json' : 'in server memory')) + ')' : 'No key — offline rule mode.'}</div>`);
}

/* ==========================================================================
   view-specific bindings (inputs that delegation cannot reach)
   ========================================================================== */
function bindView(view) {
  const $ = (id) => document.getElementById(id);
  if (view === 'experiments') {
    const input = $('csvInput');
    input.addEventListener('change', (e) => { const f = e.target.files && e.target.files[0]; if (f) readLocalCsv(f); });
    const drop = document.querySelector('[data-action="pick-csv"]');
    if (drop) {
      drop.addEventListener('click', () => input.click());
      drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('drag'); });
      drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
      drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('drag'); const f = e.dataTransfer.files[0]; if (f) readLocalCsv(f); });
    }
    const goal = $('objGoal');
    if (goal && Store.localCsv) goal.value = Store.localCsv.goal || '';
    if (goal) goal.addEventListener('input', () => updateStart());
    updateStart();
  }
  if (view === 'ask') {
    const input = $('askInput');
    if (input) input.addEventListener('keydown', (e) => { if (e.key === 'Enter') askSend(); });
  }
  if (view === 'history') {
    const q = $('histQ');
    if (q) q.addEventListener('keydown', (e) => { if (e.key === 'Enter') applyFilters(); });
  }
  if (view === 'reports') {
    const run = Store.activeRun;
    if (run && run.status === 'completed' && !Store.predictResult) {
      fetch(API.fileUrl(run.id, 'predictions.csv')).then(async (r) => {
        if (!r.ok) return;
        const { headers, rows } = parseCSV(await r.text());
        Store.predictResult = { columns: headers, rows, total: rows.length, notes: [] };
        render();
      }).catch(() => {});
    }
    const input = $('predCsvInput');
    if (input) {
      input.addEventListener('change', (e) => { const f = e.target.files && e.target.files[0]; if (f) Store.predFile = f; });
      const drop = document.querySelector('[data-action="pick-pred-csv"]');
      if (drop) {
        drop.addEventListener('click', () => input.click());
        drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('drag'); });
        drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
        drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('drag'); const f = e.dataTransfer.files[0]; if (f) Store.predFile = f; });
      }
    }
  }
  if (view === 'monitor') {
    // preload generated code files if already cached
    const cont = $('codeContainer');
    if (cont && Store.codeCache[Store.activeRun && Store.activeRun.id]) cont.innerHTML = Store.codeCache[Store.activeRun.id];
  }
  if (view === 'results') {
    const box = $('classesBox');
    if (box && Store.activeRun && Store.activeRun.status === 'completed' && Store.activeRun.task === 'classification') {
      const key = 'classes_' + Store.activeRun.id;
      if (Store.codeCache[key]) {
        box.innerHTML = Store.codeCache[key];
      } else {
        fetch(API.fileUrl(Store.activeRun.id, 'classes.txt')).then((r) => (r.ok ? r.text() : '')).then((t) => {
          if (t && box.innerHTML === '') {
            Store.codeCache[key] = U.codeBlock('classification report (classes.txt)', t);
            box.innerHTML = Store.codeCache[key];
          }
        }).catch(() => {});
      }
    }
  }
}

/* experiments helpers */
function updateStart() {
  const goal = document.getElementById('objGoal');
  const start = document.getElementById('startBtn');
  if (start) start.disabled = !(Store.localCsv && goal && goal.value.trim().length >= 3);
  const hint = document.getElementById('taskHint');
  if (hint && Store.localCsv && Store.localCsv.targetIdx >= 0) {
    const i = Store.localCsv.targetIdx;
    hint.textContent = Store.localCsv.colKinds[i] === 'number' && Store.localCsv.colUnique[i] > 10
      ? 'Likely regression — the backend scores with R².'
      : 'Likely classification — the backend scores with ROC AUC / F1.';
  }
}

function detectTarget(goal, headers) {
  const g = (goal || '').toLowerCase().replace(/[_\s]+/g, '');
  let best = -1, bestLen = 0;
  headers.forEach((h, i) => {
    const hn = h.toLowerCase().replace(/[_\s]+/g, '');
    if (hn && g.includes(hn) && hn.length > bestLen) { best = i; bestLen = hn.length; }
  });
  if (best >= 0) return best;
  const common = ['churn', 'target', 'outcome', 'label', 'class', 'y', 'price', 'sales', 'default', 'fraud', 'score'];
  const low = headers.map((h) => h.toLowerCase());
  const idx = low.findIndex((h) => common.includes(h));
  return idx >= 0 ? idx : -1;
}

function readLocalCsv(file) {
  if (file.size > 5 * 1024 * 1024) return U.toast('Files up to 5 MB are supported.', 'err');
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const { headers, rows } = parseCSV(reader.result);
      const colKinds = [], colMissing = [], colUnique = [], sample = [];
      let missingTotal = 0;
      for (let c = 0; c < headers.length; c++) {
        const vals = rows.map((r) => (r[c] || '').trim());
        const nonEmpty = vals.filter((v) => v !== '');
        const nums = nonEmpty.filter((v) => !Number.isNaN(Number(v)));
        colKinds.push(nonEmpty.length && nums.length === nonEmpty.length ? 'number' : 'text');
        colMissing.push(vals.filter((v) => v === '').length);
        missingTotal += colMissing[c];
        colUnique.push(new Set(vals.filter((v) => v !== '')).size);
        sample.push(nonEmpty[0] || '');
      }
      const seen = new Set();
      let dupes = 0;
      rows.forEach((r) => { const k = r.join('\u0001'); if (seen.has(k)) dupes++; else seen.add(k); });
      Store.localCsv = { file, name: file.name, headers, rows, colKinds, colMissing, colUnique, sample, missingTotal, dupes, targetIdx: -1, goal: '' };
      render();
      U.toast(`Parsed ${file.name} locally (${rows.length.toLocaleString()} rows).`, 'ok');
    } catch (e) {
      U.toast('Could not parse that CSV: ' + e.message, 'err');
    }
  };
  reader.readAsText(file);
}

function askSend() {
  const input = document.getElementById('askInput');
  const q = input ? input.value.trim() : '';
  if (!q || !Store.activeRun) return;
  API.ask(Store.activeRun.id, q)
    .then(async () => { input.value = ''; Store.activeRun = await API.getRun(Store.activeRun.id); render(); })
    .catch((e) => U.toast(e.message, 'err'));
}

function applyFilters() {
  const s = document.querySelector('[data-kind="status"].dropdown');
  const t = document.querySelector('[data-kind="task"].dropdown');
  Store.histStatus = s ? s.dataset.value : 'all';
  Store.histTask = t ? t.dataset.value : 'all';
  Store.histQ = document.getElementById('histQ') ? document.getElementById('histQ').value : '';
  render();
}

function startExperiment() {
  const goal = document.getElementById('objGoal');
  if (!Store.localCsv || !goal) return;
  const g = goal.value.trim();
  if (g.length < 3) return U.toast('Describe the objective in a sentence.', 'err');
  const td = document.querySelector('[data-kind="target"].dropdown');
  const target = td ? td.dataset.value : '';
  const fd = new FormData();
  fd.append('file', Store.localCsv.file);
  fd.append('goal', g);
  if (target) fd.append('target', target);
  API.createRun(fd)
    .then((d) => {
      Store.activeRunId = d.id;
      Store.predictResult = null;
      U.toast('Experiment launched — monitoring the LangGraph pipeline.', 'ok');
      navigate('monitor');
      startPolling();
    })
    .catch((e) => U.toast(e.message, 'err'));
}

/* ==========================================================================
   global event delegation
   ========================================================================== */
document.addEventListener('click', async (e) => {
  // clicking outside any open dropdown closes it
  if (!e.target.closest('.dropdown')) {
    document.querySelectorAll('.dropdown-menu').forEach((m) => { m.hidden = true; });
  }
  // sidebar / any [data-view] element navigates
  const viewEl = e.target.closest('[data-view]');
  if (viewEl) {
    const v = viewEl.dataset.view;
    if (VIEW_META[v]) { navigate(v); }
    return;
  }
  const el = e.target.closest('[data-action]');
  if (!el) return;
  const a = el.dataset.action;
  const id = el.dataset.id;
  try {
    switch (a) {
      case 'goto': navigate(el.dataset.view); break;
      case 'open-run':
        Store.activeRunId = id;
        Store.predictResult = null;
        Store.activeRun = Store.runs.find((r) => r.id === id) || null;
        navigate('monitor');
        if (Store.activeRun && Store.activeRun.status === 'processing') startPolling();
        break;
      case 'goto-run-results':
        Store.activeRunId = id;
        Store.activeRun = Store.runs.find((r) => r.id === id) || null;
        navigate('results');
        break;
      case 'ask-delete': {
        const r = Store.runs.find((x) => x.id === id);
        U.openModal('Delete experiment?', `<p class="note">This permanently deletes <b>${U.esc(r ? r.name : id)}</b>, its artifacts and its history entry. This cannot be undone.</p>
          <div class="row" style="margin-top:14px">
            <button class="btn btn-danger" data-action="confirm-delete" data-id="${id}">Delete permanently</button>
            <button class="btn btn-ghost" data-action="close-modal">Cancel</button>
          </div>`);
        break;
      }
      case 'confirm-delete':
        await API.deleteRun(id);
        if (Store.activeRunId === id) { Store.activeRunId = null; Store.activeRun = null; Store.predictResult = null; }
        Store.compareSel.delete(id);
        await loadAll();
        U.closeModal();
        render();
        U.toast('Run deleted.', 'ok');
        break;
      case 'chat-clear': {
        const r = Store.runs.find((x) => x.id === id);
        U.openModal('Delete all questions?', `<p class="note">This deletes every question and answer for <b>${U.esc(r ? r.name : id)}</b>. The CSV, model and reports are kept. This cannot be undone.</p>
          <div class="row" style="margin-top:14px">
            <button class="btn btn-danger" data-action="confirm-chat-clear" data-id="${id}">Delete questions</button>
            <button class="btn btn-ghost" data-action="close-modal">Cancel</button>
          </div>`);
        break;
      }
      case 'confirm-chat-clear':
        await API.clearChat(id);
        await loadAll();
        Store.activeRun = await API.getRun(Store.activeRunId);
        U.closeModal();
        render();
        U.toast('Questions deleted.', 'ok');
        break;
      case 'dropdown-toggle': {
        const menu = el.closest('.dropdown').querySelector('.dropdown-menu');
        document.querySelectorAll('.dropdown-menu').forEach((m) => { if (m !== menu) m.hidden = true; });
        menu.hidden = !menu.hidden;
        break;
      }
      case 'dropdown-pick': {
        const dd = el.closest('.dropdown');
        dd.dataset.value = el.dataset.value;
        dd.querySelector('.dd-label').textContent = el.textContent;
        dd.querySelectorAll('.dropdown-item').forEach((i) => i.classList.toggle('is-selected', i === el));
        dd.querySelector('.dropdown-menu').hidden = true;
        const kind = el.dataset.kind;
        if (kind === 'run') {
          Store.activeRunId = el.dataset.value;
          Store.activeRun = Store.runs.find((r) => r.id === el.dataset.value) || null;
          Store.predictResult = null;
          Store.riskMode = false;
          navigate(el.dataset.return || 'monitor');
        } else if (kind === 'target') {
          if (Store.localCsv) Store.localCsv.targetIdx = Number(el.dataset.index);
          render();
        } else if (kind === 'status') { Store.histStatus = el.dataset.value; render(); }
        else if (kind === 'task') { Store.histTask = el.dataset.value; render(); }
        break;
      }
      case 'refresh-all': await loadAll(); render(); U.toast('Refreshed.', 'ok'); break;
      case 'open-settings': openSettings(); break;
      case 'close-modal':
        // only close when the backdrop itself or the ✕ button is clicked —
        // clicks *inside* the modal (e.g. focusing/pasting into the key field)
        // must not close it
        if (el === e.target) U.closeModal();
        break;
      case 'save-settings':
        {
          const mdd = document.querySelector('[data-kind="model"].dropdown');
          const model = mdd ? mdd.dataset.value : 'qwen/qwen3.8-27b';
          await API.setSettings(document.getElementById('setKey').value.trim(), model);
          Store.settings = await API.settings();
          document.getElementById('settingsStatus').textContent = Store.settings.configured ? '✓ Groq configured.' : 'Key saved (offline rule mode).';
          localStorage.setItem('aq_groq_key', document.getElementById('setKey').value.trim());
          updateChips(); U.toast('Settings saved.', 'ok'); U.closeModal();
        }
        break;
      case 'clear-settings':
        {
          const mdd = document.querySelector('[data-kind="model"].dropdown');
          const model = mdd ? mdd.dataset.value : 'qwen/qwen3.8-27b';
          await API.setSettings('', model);
          Store.settings = await API.settings();
          updateChips(); U.toast('Groq key cleared.', 'ok'); U.closeModal();
        }
        break;
      case 'pick-csv': break; // handled by binder (dropzone)
      case 'clear-csv': Store.localCsv = null; render(); break;
      case 'start-experiment': startExperiment(); break;
      case 'resume-run':
        await API.resumeRun(id, el.dataset.target);
        U.toast(`Resuming with target ${el.dataset.target}…`, 'ok');
        Store.activeRun.status = 'processing'; render(); startPolling();
        break;
      case 'load-code':
        if (!Store.codeCache[id]) Store.codeCache[id] = '';
        fetch(API.fileUrl(id, el.dataset.file))
          .then(async (r) => {
            const t = r.ok ? await r.text() : '/* file not generated yet */';
            Store.codeCache[id] = U.codeBlock(el.dataset.title, t);
            const cont = document.getElementById('codeContainer');
            if (cont) cont.innerHTML = Store.codeCache[id];
          }).catch((err) => U.toast('Could not load code: ' + err.message, 'err'));
        break;
      case 'ask-suggest': document.getElementById('askInput').value = el.dataset.q; askSend(); break;
      case 'ask-send': askSend(); break;
      case 'toggle-compare':
        if (Store.compareSel.has(id)) Store.compareSel.delete(id); else Store.compareSel.add(id);
        render();
        break;
      case 'clear-compare': Store.compareSel.clear(); render(); break;
      case 'apply-filters': applyFilters(); break;
      case 'predict-record': {
        const inputs = Store.activeRun.inputs || {};
        const rec = {};
        Object.keys(inputs).forEach((k) => {
          const v = document.querySelector(`[data-pred-field="${CSS.escape(k)}"]`);
          rec[k] = v ? v.value : '';
        });
        const res = await API.predictJson(id, rec);
        Store.predictResult = res; Store.riskMode = false; render();
        U.toast(`Predicted ${res.total} record(s).`, 'ok');
        break;
      }
      case 'predict-csv': {
        const f = Store.predFile;
        if (!f) return U.toast('Choose a CSV file to score first.', 'err');
        const res = await API.predictCsv(id, f);
        Store.predictResult = res; Store.riskMode = false; render();
        U.toast(`Scored ${res.total} row(s).`, 'ok');
        break;
      }
      case 'risk-toggle': Store.riskMode = !Store.riskMode; render(); break;
      case 'copy': {
        const src = document.getElementById(el.dataset.copyId);
        if (src) { navigator.clipboard.writeText(src.textContent).then(() => U.toast('Copied to clipboard.', 'ok')); }
        break;
      }
    }
  } catch (err) {
    U.toast(err.message || 'Request failed', 'err');
  }
});

/* navigate when the hash changes */
window.addEventListener('hashchange', () => {
  document.querySelectorAll('#sideNav .nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === currentView()));
  render();
  startPolling();
});

/* ==========================================================================
   boot
   ========================================================================== */
(async function boot() {
  await loadAll();          // settings + runs + auto-select the active run
  navigate(currentView());
  startPolling();
})();
