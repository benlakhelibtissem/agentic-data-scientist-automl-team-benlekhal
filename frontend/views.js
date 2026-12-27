/* ==========================================================================
   Aster — page views. Every view reads ONLY real backend data (Store.runs /
   API responses). No hardcoded statistics. Components come from ui.js.
   ========================================================================== */
'use strict';

const STAGES = [
  ['supervisor', 'Supervisor / Planner', 'Resolve the target column and detect the task type (classification / regression / time-series).'],
  ['cleaning', 'Data Cleaning', 'Clean and normalise the dataset inside the sandbox; missing / text / currency / date handling.'],
  ['eda', 'Exploratory Analysis', 'Target distribution, feature histograms and the correlation matrix.'],
  ['features', 'Feature Engineering', 'Drop identifiers and date columns; leakage filter runs inside every fold.'],
  ['model_selection', 'Model Selection', 'Propose and score candidate estimators (scikit-learn + XGBoost) with cross-validation.'],
  ['planning', 'Retrieval Planning', 'Retrieve similar cases, compare several candidate plans in parallel and keep the best.'],
  ['tuning', 'Hyperparameter Tuning', 'Optuna search over the winning model family (20 trials, TPE sampler, seed 42).'],
  ['evaluation', 'Evaluation', 'Out-of-fold validation on development data; baseline and overfitting checks.'],
  ['reviewer', 'Reviewer', 'Revise, warn or approve using development data only.'],
  ['final_test', 'Final Test', 'Score the untouched 20% hold-out test set once.'],
  ['narrative', 'Narrative', 'Plain-language business summary built only from calculated numbers.'],
  ['report', 'Report Generation', 'PDF reports (technical + business), diagnostics and reproducibility notes.'],
];
const STAGE_NAMES = STAGES.map((s) => s[0]);
const Views = {};

/* derived "performance" number for a completed run (higher = better) */
function runScore(run) {
  if (run.status !== 'completed' || !run.metrics) return null;
  const m = run.metrics;
  const key = (run.metric || '');
  if (key.includes('roc_auc')) return { name: 'ROC AUC', value: m.roc_auc };
  if (key.includes('f1')) return { name: 'F1', value: m.f1 };
  if (key.includes('r2')) return { name: 'R²', value: m.r2 };
  if (key.includes('rmse')) return { name: 'RMSE', value: m.rmse != null ? -m.rmse : null };
  if (m.roc_auc != null) return { name: 'ROC AUC', value: m.roc_auc };
  if (m.accuracy != null) return { name: 'Accuracy', value: m.accuracy };
  if (m.r2 != null) return { name: 'R²', value: m.r2 };
  return null;
}

function stageStatus(run, node) {
  const st = (run.steps || []).find((s) => s.node === node);
  if (!st) return 'pending';
  return st.status === 'running' ? 'running' : st.status === 'done' ? 'done' : st.status === 'failed' ? 'failed' : 'pending';
}

function stageSeconds(run, node) {
  const st = (run.steps || []).find((s) => s.node === node);
  return st && st.seconds != null ? st.seconds : null;
}

function elapsed(run) {
  const s = (run.steps || []).reduce((a, x) => a + (x.seconds || 0), 0);
  return s ? `${s.toFixed(1)}s` : '—';
}

function runSelector(currentId, opts = {}) {
  const runs = Store.runs.filter((r) => !opts.onlyCompleted || r.status === 'completed');
  if (!runs.length) return '';
  const options = runs.map((r) => ({ value: r.id, label: `${r.name || r.id} · ${r.status}${r.best ? ' · ' + r.best : ''}` }));
  return U.dropdown(options, { value: currentId, kind: 'run', returnTo: opts.returnTo || 'monitor', placeholder: 'Select a run…' });
}

/* ==========================================================================
   OVERVIEW — research dashboard (all numbers computed from /api/runs)
   ========================================================================== */
Views.overview = function () {
  const runs = Store.runs;
  if (!runs.length) {
    return `
      <div class="page-head"><div><div class="eyebrow">Workspace</div><h1>Research Dashboard</h1><div class="sub">No experiments yet.</div></div>
        <button class="btn btn-primary" data-action="goto" data-view="experiments">${Icons.upload} New Experiment</button></div>
      ${U.empty(Icons.db, 'The workspace is empty', 'Upload a CSV and define a problem objective to launch your first AutoML experiment. All statistics here are computed from real backend runs.')}`;
  }
  const completed = runs.filter((r) => r.status === 'completed');
  const failed = runs.filter((r) => r.status === 'failed');
  const running = runs.filter((r) => r.status === 'processing');
  const models = new Set(completed.map((r) => r.best).filter(Boolean));
  const datasets = new Set(runs.map((r) => r.name));
  const avgTime = (() => {
    const times = runs.map((r) => (r.steps || []).reduce((a, s) => a + (s.seconds || 0), 0)).filter(Boolean);
    if (!times.length) return '—';
    return `${(times.reduce((a, b) => a + b, 0) / times.length).toFixed(1)}s`;
  })();
  let best = null, bestScore = -Infinity;
  for (const r of completed) {
    const sc = runScore(r);
    if (sc && sc.value != null && sc.value > bestScore) { bestScore = sc.value; best = r; }
  }

  // performance trend across runs (chronological)
  const trendData = runs.slice().reverse().map((r) => {
    const sc = runScore(r);
    return { label: (r.name || r.id).slice(0, 14), value: sc ? sc.value : null };
  });
  const trend = trendData.length ? lineChart(trendData, 640, 260) : '';

  const recent = runs.slice(0, 6).map((r) => {
    const sc = runScore(r);
    return [`<span class="strong">${U.esc(r.name || r.id)}</span>`,
      `<span class="mono">${U.esc(r.goal || '')}</span>`,
      r.task ? U.tag(r.task) : '<span class="note">—</span>',
      r.best ? U.tag(r.best) : '<span class="note">—</span>',
      sc ? U.num(sc.value) : '<span class="note">—</span>',
      U.statusBadge(r.status),
      `<span class="mono">${U.esc(r.created)}</span>`];
  });

  return `
    <div class="page-head"><div><div class="eyebrow">Workspace</div><h1>Research Dashboard</h1>
      <div class="sub">Every statistic is computed from the real backend run history (SQLite).</div></div>
      <button class="btn btn-primary" data-action="goto" data-view="experiments">${Icons.upload} New Experiment</button></div>

    <div class="grid grid-4">
      ${U.kpi('Experiments', runs.length, `${datasets.size} dataset(s) in the workspace`)}
      ${U.kpi('Successful', completed.length, completed.length ? 'runs completed' : 'waiting for a completed run', completed.length ? 'ok' : '')}
      ${U.kpi('Failed', failed.length, failed.length ? 'need attention' : '', failed.length ? 'err' : 'ok')}
      ${U.kpi('Running now', running.length, running.length ? 'live pipeline' : '', running.length ? 'warn' : '')}
    </div>
    <div class="grid grid-4" style="margin-top:14px">
      ${U.kpi('Models trained', models.size || '—', [...models].join(', ') || 'no completed runs yet')}
      ${U.kpi('Avg execution time', avgTime, 'across all runs in history')}
      ${U.kpi('Best experiment', best ? best.name || best.id : '—', best ? `${best.best} · ${best.created}` : '—', 'ok')}
      ${U.kpi('Best score', best && runScore(best) ? U.num(runScore(best).value) : '—', best ? `${runScore(best).name} on hold-out` : '', 'ok')}
    </div>

    <div class="grid grid-2" style="margin-top:16px">
      ${U.card('Experiment performance trend', 'Hold-out metric per run, oldest first (higher is better)', trend || U.empty(Icons.chart, 'Not enough data', 'A trend appears once runs have final hold-out scores.'))}
      ${U.card('Dataset history', `${datasets.size} distinct source file(s)`, U.table(['Dataset', 'Runs', 'Statuses'], [...datasets].map((d) => {
        const rr = runs.filter((x) => x.name === d);
        const st = [...new Set(rr.map((x) => x.status))].join(', ');
        return [`<span class="strong">${U.esc(d)}</span>`, rr.length, st];
      })))}
    </div>

    ${U.card('Recent workflow runs', 'Click a row to open its live execution trace', U.table(['Run', 'Objective', 'Task', 'Model', 'Score', 'Status', 'Created'], recent, {
      rowAttrs: (i) => `class="clickable" data-action="open-run" data-id="${U.esc((runs.slice(0, 6)[i] || {}).id)}"`,
      cells: { 4: (c) => 'class="num"' },
    }))}
  `;
};

/* ==========================================================================
   EXPERIMENTS — dataset & experiment configuration
   ========================================================================== */
Views.experiments = function () {
  const csv = Store.localCsv;
  let profileBlock = '';
  if (csv) {
    const num = csv.headers.filter((h, i) => csv.colKinds[i] === 'number').length;
    const cat = csv.headers.length - num;
    const missing = csv.missingTotal;
    const rows = csv.rows.length;
    profileBlock = `
      <div class="grid grid-4" style="margin-top:14px">
        ${U.kpi('Rows', rows.toLocaleString(), 'parsed locally from the file')}
        ${U.kpi('Columns', csv.headers.length, `${num} numeric · ${cat} categorical`)}
        ${U.kpi('Missing cells', missing.toLocaleString(), missing ? 'shown empty in the CSV' : '', missing ? 'warn' : 'ok')}
        ${U.kpi('Duplicate rows', csv.dupes, 'full-row duplicates', csv.dupes ? 'warn' : 'ok')}
      </div>
      <div style="margin-top:14px">${U.table(['Column', 'Kind', 'Missing', 'Unique', 'Example'], csv.headers.map((h, i) => [
        `<span class="strong">${U.esc(h)}</span>`,
        csv.colKinds[i] === 'number' ? U.tag('numeric') : U.tag('categorical'),
        csv.colMissing[i],
        csv.colUnique[i],
        U.esc(csv.sample[i] || ''),
      ]))}</div>`;
  }
  const targetOpts = csv ? [{ value: '', label: 'Auto-detect' }].concat(csv.headers.map((h, i) => ({ value: h, label: h, index: i }))) : [];
  const targetValue = csv && csv.targetIdx >= 0 ? csv.headers[csv.targetIdx] : '';
  const taskHint = csv && csv.targetIdx >= 0
    ? (csv.colKinds[csv.targetIdx] === 'number' && csv.colUnique[csv.targetIdx] > 10
        ? 'Likely regression — the backend scores with R².'
        : 'Likely classification — the backend scores with ROC AUC / F1.')
    : 'Problem type is detected automatically after you pick a target.';

  return `
    <div class="page-head"><div><div class="eyebrow">Configuration</div><h1>Dataset & Experiment</h1>
      <div class="sub">Upload data, profile it locally, and launch the agent workflow.</div></div></div>
    <div class="grid grid-2">
      <div class="card">
        <div class="card-h"><h3>1 · Dataset</h3><div class="sub">CSV up to 5 MB</div></div>
        <div class="card-b">
          ${csv ? `<div class="file-chip">${Icons.db} ${U.esc(csv.name)} · ${csv.rows.length.toLocaleString()} rows <button class="btn btn-ghost btn-sm" data-action="clear-csv" style="margin-left:6px">✕</button></div>` : `
          <div class="dropzone" data-action="pick-csv">
            <div class="dz-title">${Icons.upload} Drop a CSV file here</div>
            <div style="margin-top:6px">or click to browse your computer</div>
          </div>`}
          <input type="file" id="csvInput" accept=".csv,text/csv" style="display:none" />
          ${profileBlock}
        </div>
      </div>
      <div class="card">
        <div class="card-h"><h3>2 · Problem definition</h3><div class="sub">What should the agents predict?</div></div>
        <div class="card-b">
          <div class="field"><label for="objGoal">Objective (natural language)</label>
            <textarea class="textarea" id="objGoal" placeholder="e.g. predict churn from customer behaviour and explain the main drivers" maxlength="600"></textarea>
            <div class="hint">Used by the supervisor to pick the target; the backend identifies or asks you to confirm it.</div></div>
          <div class="field"><label for="objTarget">Target column ${csv ? '(optional — auto-detected from the objective)' : ''}</label>
            <div id="targetDD">${csv ? U.dropdown(targetOpts, { value: targetValue, kind: 'target', placeholder: 'Auto-detect' }) : '<p class="note">Upload a CSV to choose the target column.</p>'}</div></div>
          <div class="field"><div class="note" id="taskHint" style="padding:8px 10px;background:var(--card-2);border:1px solid var(--border);border-radius:8px">${U.esc(taskHint)}</div></div>
          <div class="field"><div class="note">The metric, split and seeds follow configs/default.yaml (seed 42 data, 80/20 split, 5-fold CV, 20 Optuna trials). The backend chooses the evaluation metric from the detected task.</div></div>
          <button class="btn btn-primary" data-action="start-experiment" id="startBtn" disabled>${Icons.play} Start Experiment</button>
        </div>
      </div>
    </div>
  `;
};

/* ==========================================================================
   RUN MONITOR — live agent execution (polls /api/runs/<id>)
   ========================================================================== */
Views.monitor = function () {
  const run = Store.activeRun;
  if (!Store.runs.length) {
    return U.empty(Icons.play, 'No runs to monitor', 'Launch an experiment first — the live LangGraph execution trace appears here.');
  }
  if (!run) return `<div class="page-head"><div><div class="eyebrow">Execution Trace</div><h1>Run Monitor</h1></div>${runSelector(Store.activeRunId, { returnTo: 'monitor' })}</div><div class="card"><div class="card-b" style="text-align:center;color:var(--text-3);padding:34px">Select a run above to inspect its execution trace.</div></div>`;

  const pills = STAGES.map(([node, label]) => {
    const st = stageStatus(run, node);
    const secs = stageSeconds(run, node);
    return `<li class="station ${st}" title="${U.esc(label)}: ${st}${secs != null ? ', ' + secs + 's' : ''}"><i></i>${U.esc(label)}</li>`;
  }).join('');

  const stageRows = STAGES.map(([node, label, desc]) => {
    const st = stageStatus(run, node);
    const secs = stageSeconds(run, node);
    const col = { running: 'var(--accent-2)', done: 'var(--ok)', failed: 'var(--err)', pending: 'var(--text-3)' }[st];
    const stLbl = { running: 'running', done: 'done', failed: 'failed', pending: 'pending' }[st];
    return `<div class="stage-row">
      <span class="stage-state" style="background:${col}"></span>
      <div class="stage-main">
        <div class="stage-top"><span class="stage-name">${U.esc(label)}</span>${U.badge(stLbl, st === 'running' ? 'run' : st === 'done' ? 'ok' : st === 'failed' ? 'err' : 'pending')}${secs != null ? `<span class="stage-sec">${secs}s</span>` : ''}</div>
        <div class="stage-desc">${U.esc(desc)}</div>
      </div>
    </div>`;
  }).join('');

  const isActive = run.status === 'processing';
  const planChips = run.plan && run.plan.steps ? run.plan.steps.map((s) => U.tag(s)).join(' ') : '';
  const resumeBlock = run.status === 'needs_input'
    ? `<div class="card" style="border-color:rgba(251,191,36,.4)">
        <div class="card-h"><h3>Human escalation — your turn</h3></div>
        <div class="card-b">
          <p class="note" style="margin-bottom:10px">The supervisor could not confidently infer a target from the objective. Choose a column to resume the workflow.</p>
          <div class="row" style="flex-wrap:wrap">${(run.profile || []).map((p) => `<button class="btn btn-ghost btn-sm" data-action="resume-run" data-id="${run.id}" data-target="${U.esc(p[0])}">${U.esc(p[0])}</button>`).join('')}</div>
        </div></div>`
    : '';
  const warnBlock = (run.warnings || []).length ? `<div class="card" style="border-color:rgba(251,191,36,.35)"><div class="card-h"><h3>Warnings</h3></div><div class="card-b"><div class="log-view" style="color:var(--warn)">${(run.warnings || []).map((w) => '⚠ ' + U.esc(w)).join('\n\n')}</div></div></div>` : '';
  const errBlock = run.status === 'failed' ? `<div class="card" style="border-color:rgba(251,113,133,.45)"><div class="card-h"><h3>Workflow failed</h3></div><div class="card-b"><div class="log-view" style="color:var(--err)">${U.esc(run.error || 'Unknown error')}</div></div></div>` : '';

  return `
    <div class="page-head">
      <div><div class="eyebrow">Execution Trace</div><h1>Run Monitor</h1><div class="sub">Live LangGraph state — every stage, duration and log comes from the real workflow.</div></div>
      ${runSelector(run.id, { returnTo: 'monitor' })}
    </div>

    <div class="card">
      <div class="card-h"><h3>${U.esc(run.name || run.id)} <span style="font-weight:400;color:var(--text-3);font-size:12px">· ${U.esc(run.goal || '')}</span></h3>
        <div class="row">${U.statusBadge(run.status)}${isActive ? `<span class="badge run"><span class="dot live"></span>running</span>` : ''}<span class="tag">${U.esc(run.created)}</span></div></div>
      <div class="card-b">
        <div class="grid grid-4" style="margin-bottom:16px">
          ${U.kpi('Status', U.statusBadge(run.status), 'current workflow state')}
          ${U.kpi('Target / Task', `${U.esc(run.target || '—')} · ${U.esc(run.task || '?')}`, 'detected by the supervisor')}
          ${U.kpi('Elapsed', elapsed(run), 'sum of completed stage durations')}
          ${U.kpi('Metric', U.esc(run.metric || '—'), 'cross-validation scoring used', 'ok')}
        </div>
        ${planChips ? `<div style="margin-bottom:14px"><span class="note" style="margin-right:8px">Plan:</span>${planChips}</div>` : ''}
        <div class="eyebrow" style="margin-bottom:8px">LangGraph state pipeline</div>
        <ol class="line-map">${pills}</ol>
      </div>
    </div>

    ${resumeBlock}
    ${errBlock}

    <div class="grid grid-2">
      <div class="card">
        <div class="card-h"><h3>Stage detail</h3></div>
        <div class="card-b">${stageRows}</div>
      </div>
      <div class="stack">
        <div class="card"><div class="card-h"><h3>Agent execution log</h3><div class="sub">streamed from the LangGraph nodes</div></div>
          <div class="card-b">${U.logView(run.log)}</div></div>
        <div class="card"><div class="card-h"><h3>Generated code</h3><div class="sub">cleaning.py and training.py written by the agents</div></div>
          <div class="card-b">
            <div class="row" style="flex-wrap:wrap;gap:8px">
              <button class="btn btn-ghost btn-sm" data-action="load-code" data-id="${run.id}" data-file="cleaning.py" data-title="cleaning.py">Show cleaning.py</button>
              <button class="btn btn-ghost btn-sm" data-action="load-code" data-id="${run.id}" data-file="training.py" data-title="training.py">Show training.py</button>
            </div>
            <div id="codeContainer"></div>
          </div></div>
        ${warnBlock}
      </div>
    </div>

    ${run.status === 'completed' ? `<div style="margin-top:16px"><button class="btn btn-primary" data-action="goto-run-results" data-id="${run.id}">${Icons.chart} Open model results</button></div>` : ''}
  `;
};

/* ==========================================================================
   RESULTS — model analysis & evaluation
   ========================================================================== */
Views.results = function () {
  const run = Store.activeRun;
  if (!Store.runs.length) return U.empty(Icons.chart, 'No experiments yet', 'Launch an experiment to see model analysis here.');
  if (!run) return `<div class="page-head"><div><div class="eyebrow">Analysis</div><h1>Experiment Results</h1></div>${runSelector(Store.activeRunId, { returnTo: 'results' })}</div><div class="card"><div class="card-b" style="text-align:center;color:var(--text-3);padding:34px">Select a run to inspect its results.</div></div>`;
  if (run.status !== 'completed') {
    return `<div class="page-head"><div><div class="eyebrow">Analysis</div><h1>Experiment Results</h1></div>${runSelector(run.id, { returnTo: 'results' })}</div>
      <div class="card"><div class="card-b" style="padding:30px">
        ${U.skeleton('60%', 16)}<div style="height:12px"></div>${U.skeleton('40%', 14)}<div style="height:12px"></div>${U.skeleton('80%', 14)}
        <p class="note" style="margin-top:14px">This run is ${U.esc(run.status)}. Results appear once the workflow completes. Open the Run Monitor to watch it live.</p>
        <button class="btn btn-ghost btn-sm" data-action="goto" data-view="monitor">Open Run Monitor</button>
      </div></div>`;
  }
  const sc = runScore(run);
  const scores = Object.entries(run.scores || {}).map(([name, v]) => ({ name, value: v }));
  const importance = Object.entries(run.importance || {}).map(([name, v]) => ({ name, value: v }));
  const dist = (run.distribution || []).map(([name, v]) => ({ name, value: v }));

  // validation vs final hold-out table
  const keys = [...new Set([...Object.keys(run.validation || {}), ...Object.keys(run.metrics || {})])];
  const cmpRows = keys.map((k) => [`<span class="strong">${U.esc(k)}</span>`,
    `<span class="mono">${run.validation && run.validation[k] != null ? U.num(run.validation[k], 4) : '—'}</span>`,
    `<span class="mono">${run.metrics[k] != null ? U.num(run.metrics[k], 4) : '—'}</span>`]);

  const checks = run.checks || null;
  const checksBlock = checks ? `
    <div class="card"><div class="card-h"><h3>Baseline vs trained (development data)</h3><div class="sub">dummy majority/mean baseline compared with the selected model</div></div>
      <div class="card-b">
        <div class="grid grid-4">${U.kpi('Dummy baseline', U.num(checks.baseline, 4), run.metric || '', checks.beats_baseline ? '' : 'warn')}
        ${U.kpi('Validation', U.num(checks.validation, 4), 'out-of-fold', 'ok')}
        ${U.kpi('Train score', U.num(checks.train, 4), 'in-sample')}
        ${U.kpi('Overfit gap', U.num(checks.gap, 4), 'train − validation', checks.gap > 0.15 ? 'warn' : 'ok')}</div>
        ${checks.beats_baseline != null ? `<div style="margin-top:10px" class="note">${checks.beats_baseline ? '✓ Beats the baseline by more than 0.02.' : '✗ Not better than the baseline — this model should not be deployed.'}</div>` : ''}
      </div></div>` : '';

  const decisions = (run.decisions || []).map((d) => `<div class="stage-row"><span class="stage-state" style="background:${d.verdict === 'approve' ? 'var(--ok)' : d.verdict === 'reject' ? 'var(--err)' : 'var(--warn)'}"></span><div class="stage-main"><div class="stage-top"><span class="stage-name">Round ${d.round} · ${U.esc(d.verdict)} → ${U.esc(d.next)}</span>${U.badge(d.verdict, d.verdict === 'approve' ? 'ok' : d.verdict === 'reject' ? 'err' : 'warn')}</div><div class="stage-desc">${U.esc(d.reason)}</div><div class="stage-sec">Effect: ${U.esc(d.effect)}</div></div></div>`).join('');

  return `
    <div class="page-head"><div><div class="eyebrow">Analysis</div><h1>Experiment Results</h1><div class="sub">${U.esc(run.name || run.id)} · ${U.esc(run.goal || '')}</div></div>
      ${runSelector(run.id, { returnTo: 'results' })}</div>

    <div class="card"><div class="card-b">
      <div class="grid grid-4">
        ${U.kpi('Best model', U.esc(run.best || '—'), 'highest cross-validation score', 'ok')}
        ${U.kpi('Hold-out score', sc ? U.num(sc.value) : '—', sc ? `${sc.name} on the untouched test set` : '', 'ok')}
        ${U.kpi('Task', U.esc(run.task || '—'), 'detected by supervisor')}
        ${U.kpi('Review', U.esc(run.review || '—'), 'reviewer verdict', 'ok')}
      </div>
      ${run.narrative ? `<div style="margin-top:14px;padding:12px 14px;background:var(--card-2);border:1px solid var(--border);border-radius:9px;color:var(--text-2)">${U.esc(run.narrative)}</div>` : ''}
    </div></div>

    <div class="grid grid-2">
      ${U.card('Model comparison — cross-validation', 'CV score per candidate model', U.bars(scores))}
      ${U.card('Feature importance', 'permutation importance on the hold-out set (association, not cause)', U.bars(importance))}
    </div>

    ${checksBlock}

    <div class="grid grid-2">
      <div class="card"><div class="card-h"><h3>Validation vs final hold-out</h3><div class="sub">development data vs the untouched 20% test set</div></div>
        <div class="card-b">${U.table(['Metric', 'Validation', 'Hold-out'], cmpRows, { cells: { 1: () => 'class="num"', 2: () => 'class="num"' } })}</div></div>
      <div class="card"><div class="card-h"><h3>Target distribution</h3></div>
        <div class="card-b">${dist.length ? U.donut(dist.slice(0, 10), ['#1f4fd8', '#d6293e', '#f2a900', '#087f5b', '#7a2fb8', '#0b90c2', '#e8641b', '#626a78']) : '<p class="note">Not returned by this run.</p>'}</div></div>
    </div>

    <div class="grid grid-2">
      <div class="card"><div class="card-h"><h3>Tuned hyper-parameters</h3><div class="sub">Optuna best (or defaults kept)</div></div>
        <div class="card-b">${run.params && Object.keys(run.params).length
          ? `<dl class="kv">${Object.entries(run.params).map(([k, v]) => `<dt>${U.esc(k)}</dt><dd>${U.esc(v)}</dd>`).join('')}</dl>`
          : '<p class="note">Defaults were kept (tuning did not improve the CV score).</p>'}</div></div>
      <div class="card"><div class="card-h"><h3>Reviewer decisions</h3><div class="sub">development-data only</div></div>
        <div class="card-b">${decisions || '<p class="note">No decisions recorded.</p>'}</div></div>
    </div>

    <div class="card"><div class="card-h"><h3>Diagnostics</h3><div class="sub">confusion matrix / ROC / PR for classification, residuals for regression</div></div>
      <div class="card-b">
        <img src="${API.fileUrl(run.id, 'diagnostics.png')}" alt="model diagnostics" style="max-width:100%;border-radius:9px;border:1px solid var(--border)" onerror="this.style.display='none'"/>
        <div id="classesBox"></div>
      </div></div>

    <div class="card"><div class="card-h"><h3>Reports</h3></div>
      <div class="card-b"><div class="row" style="flex-wrap:wrap">
        <a class="btn btn-ghost" href="${API.fileUrl(run.id, 'report.pdf')}" target="_blank">${Icons.doc} Technical report.pdf</a>
        <a class="btn btn-ghost" href="${API.fileUrl(run.id, 'business_report.pdf')}" target="_blank">${Icons.doc} Business report.pdf</a>
        <a class="btn btn-ghost" href="${API.fileUrl(run.id, 'bundle.pkl')}" download>${Icons.download} Model bundle.pkl</a>
        <a class="btn btn-ghost" href="${API.fileUrl(run.id, 'model.pkl')}" download>${Icons.download} model.pkl</a>
      </div></div></div>
  `;
};

/* ==========================================================================
   ASK YOUR DATA — analytical assistant
   ========================================================================== */
Views.ask = function () {
  const run = Store.activeRun;
  if (!Store.runs.some((r) => r.status === 'completed')) {
    return U.empty(Icons.info, 'Nothing to ask yet', 'Ask Your Data answers questions about a completed run. Finish an experiment first.');
  }
  if (!run || run.status !== 'completed') {
    return `<div class="page-head"><div><div class="eyebrow">Assistant</div><h1>Ask Your Data</h1></div>${runSelector(Store.activeRunId, { returnTo: 'ask' })}</div>
      <div class="card"><div class="card-b" style="text-align:center;color:var(--text-3);padding:34px">Pick a completed run to start analysing its dataset.</div></div>`;
  }
  const chat = run.chat || [];
  const msgs = chat.map((m, i) => {
    if (m[0] === 'user') return `<div class="msg msg-user">${U.esc(m[1])}</div>`;
    const text = m[1] || '';
    const chart = m[2] || null;
    const image = m[3] || null;
    const chartHtml = chart && chart.length
      ? `<div class="chart-box">${U.bars(chart.map(([n, v]) => ({ name: n, value: v })), { decimals: 3, nameW: 150 })}</div>` : '';
    const imgHtml = image ? `<div class="chart-box"><img src="${API.fileUrl(run.id, image)}" alt="diagnostics" onerror="this.style.display='none'"/></div>` : '';
    return `<div class="msg msg-ai"><pre>${U.esc(text)}</pre>${chartHtml}${imgHtml}</div>`;
  }).join('');

  const cols = (run.profile || []).map((p) => p[0]).filter((c) => c !== run.target);
  const target = run.target;
  const suggests = [
    'Which columns have the most missing values?',
    target ? `What is the distribution of ${target}?` : null,
    target ? `Compare average values by ${target}` : null,
    target ? `Which features are most correlated with ${target}?` : null,
    'Are there any unusual or outlier values?',
    'How many rows and duplicates are there?',
    'Why was this model selected?',
    'How accurate is the model?',
  ].filter(Boolean).slice(0, 6).map((s) => `<button class="btn btn-sm" data-action="ask-suggest" data-q="${U.esc(s)}">${U.esc(s)}</button>`).join('');

  return `
    <div class="page-head"><div><div class="eyebrow">Assistant</div><h1>Ask Your Data</h1>
      <div class="sub">Python computes every number; Qwen only picks the analytical tool and columns. Dataset: ${U.esc(run.name)} · target ${U.esc(target || '—')}.</div></div>
      ${runSelector(run.id, { returnTo: 'ask' })}</div>

    <div class="card"><div class="card-b">
      <div class="chat" id="chatBox">${msgs || `<div class="msg msg-ai" style="color:var(--text-3)">Ask a question about this dataset — the answer is computed by the backend analytical tools, not generated from scratch.</div>`}</div>
      <div class="suggest" style="margin-top:14px">${suggests}</div>
      ${chat.length ? `<div style="margin-top:14px;text-align:right"><button class="btn btn-danger btn-sm" data-action="chat-clear" data-id="${run.id}">Delete all questions</button></div>` : ''}
      <div class="chat-input">
        <input class="input" id="askInput" placeholder="Ask a question about this dataset…" maxlength="500" />
        <button class="btn btn-primary" data-action="ask-send">${Icons.play} Ask</button>
      </div>
    </div></div>
  `;
};

/* ==========================================================================
   HISTORY — run history & experiment comparison
   ========================================================================== */
Views.history = function () {
  const runs = Store.runs.slice();
  if (!runs.length) return U.empty(Icons.db, 'No experiments yet', 'Completed runs will appear here with their configuration, results and reports.');

  const stFilter = Store.histStatus || 'all';
  const tkFilter = Store.histTask || 'all';
  const q = (Store.histQ || '').toLowerCase();
  const filtered = runs.filter((r) =>
    (stFilter === 'all' || r.status === stFilter) &&
    (tkFilter === 'all' || (r.task || '') === tkFilter) &&
    (!q || `${r.name} ${r.goal} ${r.target} ${r.best}`.toLowerCase().includes(q)));

  const statuses = [...new Set(runs.map((r) => r.status))];
  const tasks = [...new Set(runs.map((r) => r.task).filter(Boolean))];
  const sel = Store.compareSel || new Set();
  const rows = filtered.map((r) => {
    const sc = runScore(r);
    const picked = sel.has(r.id);
    return [`<span class="badge ${picked ? 'ok' : 'pending'}" style="cursor:pointer">${picked ? '☑ selected' : '☐'}</span>`,
      `<span class="strong">${U.esc(r.name || r.id)}</span>`,
      `<span class="mono">${U.esc(r.goal || '')}</span>`,
      r.task ? U.tag(r.task) : '—',
      r.best ? U.tag(r.best) : '—',
      sc ? U.num(sc.value) : '—',
      U.statusBadge(r.status),
      `<span class="mono">${U.esc(r.created)}</span>`,
      `<button class="btn btn-ghost btn-sm" data-action="open-run" data-id="${r.id}">Open</button>`,
      `<button class="btn btn-danger btn-sm" data-action="ask-delete" data-id="${r.id}" title="Delete this run and its artifacts">Delete</button>`];
  });

  const compareBlock = sel.size >= 2 ? (() => {
    const rr = runs.filter((x) => sel.has(x.id));
    const rows2 = rr.map((r) => {
      const sc = runScore(r);
      const v = r.metric;
      return [`<span class="strong">${U.esc(r.name || r.id)}</span>`,
        r.best || '—', sc ? U.num(sc.value) : '—', v || '—',
        elapsed(r), U.statusBadge(r.status), U.esc(r.created)];
    });
    const chart = U.bars(rr.map((r) => { const sc = runScore(r); return { name: (r.name || r.id).slice(0, 16), value: sc ? sc.value : 0 }; }), { decimals: 3, nameW: 190 });
    return `<div class="card"><div class="card-h"><h3>Experiment comparison (${sel.size} runs)</h3><div class="sub">Select 2+ runs with the ☐ badge to compare their models and hold-out scores side by side.</div></div>
      <div class="card-b">${chart}<div style="height:16px"></div>${U.table(['Run', 'Model', 'Hold-out score', 'Metric', 'Elapsed', 'Status', 'Created'], rows2, { cells: { 2: () => 'class="num"' } })}</div></div>`;
  })() : '';

  return `
    <div class="page-head"><div><div class="eyebrow">History</div><h1>Experiments</h1>
      <div class="sub">Browse past runs, open their traces, and compare selected experiments.</div></div></div>
    <div class="card"><div class="card-b filters">
      <input class="input" id="histQ" placeholder="Search name, goal, target, model…" value="${U.esc(q)}" style="width:240px" />
      ${U.dropdown([{ value: 'all', label: 'All statuses' }].concat(statuses.map((s) => ({ value: s, label: s }))), { value: stFilter, kind: 'status' })}
      ${U.dropdown([{ value: 'all', label: 'All tasks' }].concat(tasks.map((t) => ({ value: t, label: t }))), { value: tkFilter, kind: 'task' })}
      <button class="btn btn-ghost btn-sm" data-action="apply-filters">Apply</button>
      <span class="note">${filtered.length} of ${runs.length} runs</span>
      ${sel.size >= 2 ? `<button class="btn btn-ghost btn-sm" data-action="clear-compare">Clear selection</button>` : ''}
    </div></div>

    ${compareBlock}

    <div class="card"><div class="card-b">${U.table(['', 'Run', 'Objective', 'Task', 'Model', 'Score', 'Status', 'Created', '', ''], rows, {
      rowAttrs: (i) => `class="clickable" data-action="toggle-compare" data-id="${U.esc(filtered[i] ? filtered[i].id : '')}"`,
      cells: { 5: () => 'class="num"' },
    })}</div>
    <div class="card-b" style="padding-top:6px"><span class="note">☐ toggles a run into the comparison view (select 2+); “Delete” permanently removes a run, its artifacts and its history entry.</span></div></div>
  `;
};

/* ==========================================================================
   REPORTS & PREDICTIONS
   ========================================================================== */
Views.reports = function () {
  const run = Store.activeRun;
  if (!Store.runs.length) return U.empty(Icons.doc, 'No experiments yet', 'Reports and predictions are tied to a trained model from a completed run.');
  if (!run) return `<div class="page-head"><div><div class="eyebrow">Deliverables</div><h1>Reports & Predictions</h1></div>${runSelector(Store.activeRunId, { returnTo: 'reports' })}</div><div class="card"><div class="card-b" style="text-align:center;color:var(--text-3);padding:34px">Select a run.</div></div>`;
  if (run.status !== 'completed') {
    return `<div class="page-head"><div><div class="eyebrow">Deliverables</div><h1>Reports & Predictions</h1></div>${runSelector(run.id, { returnTo: 'reports' })}</div>
      <div class="card"><div class="card-b" style="text-align:center;color:var(--text-3);padding:34px">Reports and a prediction bundle are created when the workflow completes (status: ${U.esc(run.status)}).</div></div>`;
  }

  const inputs = Object.entries(run.inputs || {});
  const pred = Store.predictResult;
  const hasRisk = pred && pred.columns && pred.columns.includes('positive_class_probability');
  const riskToggle = hasRisk
    ? `<button class="btn btn-ghost btn-sm" data-action="risk-toggle" style="${Store.riskMode ? 'border-color:var(--accent);color:var(--accent)' : ''}">${Store.riskMode ? 'Showing top 10 risk — click for all' : 'Top 10 highest risk'}</button>` : '';
  const predTable = pred ? (() => {
    const rows = pred.rows || [];
    const cols = pred.columns || [];
    let shown = rows;
    if (Store.riskMode && hasRisk) {
      const ri = cols.indexOf('positive_class_probability');
      shown = rows.slice().sort((a, b) => Number(b[ri]) - Number(a[ri])).slice(0, 10);
    }
    const head = cols.map((c) => U.esc(c));
    return `<div class="card"><div class="card-h"><h3>Prediction results</h3><div class="sub">${pred.total || shown.length} row(s) · showing ${shown.length}</div>${riskToggle}</div>
      <div class="card-b">${U.table(head, shown.slice(0, 25))}
        <div style="margin-top:10px" class="row">
          ${!Store.riskMode && pred.total > 25 ? `<span class="note">Showing the first 25 of ${pred.total} — download the full file below.</span>` : ''}
          <a class="btn btn-ghost btn-sm" href="${API.fileUrl(run.id, 'predictions.csv')}" download>${Icons.download} Download predictions.csv</a>
        </div>
        ${(pred.notes || []).length ? `<div class="note" style="margin-top:8px;color:var(--warn)">${pred.notes.map((n) => '⚠ ' + U.esc(n)).join('<br/>')}</div>` : ''}
      </div></div>`;
  })() : '';

  const fields = inputs.map(([name, kind]) => `<div class="field"><label>${U.esc(name)}</label><input class="input mono" data-pred-field="${U.esc(name)}" type="${kind === 'number' ? 'number' : 'text'}" step="${kind === 'number' ? 'any' : ''}" /></div>`).join('');
  const predInputBlock = inputs.length
    ? `<div class="grid grid-2">
        <div class="card"><div class="card-h"><h3>Predict one record</h3></div>
          <div class="card-b">${fields}<button class="btn btn-primary" data-action="predict-record" data-id="${run.id}">${Icons.play} Predict record</button></div></div>
        <div class="card"><div class="card-h"><h3>Score a CSV batch</h3></div>
          <div class="card-b">
            <input type="file" id="predCsvInput" accept=".csv,text/csv" style="display:none" />
            <div class="dropzone" data-action="pick-pred-csv"><div class="dz-title">${Icons.upload} Drop a CSV with the model's input columns</div><div style="margin-top:5px">or click to browse</div></div>
            <div style="margin-top:12px"><button class="btn btn-ghost" data-action="predict-csv" data-id="${run.id}">${Icons.play} Score uploaded CSV</button></div>
          </div></div>
      </div>`
    : '<div class="card"><div class="card-b"><p class="note">This run has no prediction bundle (time-series runs are not supported for prediction).</p></div></div>';

  return `
    <div class="page-head"><div><div class="eyebrow">Deliverables</div><h1>Reports & Predictions</h1><div class="sub">${U.esc(run.name || run.id)}</div></div>
      ${runSelector(run.id, { returnTo: 'reports' })}</div>

    <div class="grid grid-2">
      <div class="card"><div class="card-h"><h3>Generated reports</h3></div>
        <div class="card-b"><div class="stack">
          <div class="row row-between"><div><span class="strong">Technical report</span><div class="note">validation, test metrics, feature importance, decisions, code</div></div><a class="btn btn-ghost btn-sm" href="${API.fileUrl(run.id, 'report.pdf')}" target="_blank">${Icons.doc} Open</a></div>
          <div class="row row-between"><div><span class="strong">Business report</span><div class="note">plain-language conclusion for stakeholders</div></div><a class="btn btn-ghost btn-sm" href="${API.fileUrl(run.id, 'business_report.pdf')}" target="_blank">${Icons.doc} Open</a></div>
        </div></div></div>
      <div class="card"><div class="card-h"><h3>Final model</h3></div>
        <div class="card-b"><dl class="kv">
          <dt>Model</dt><dd>${U.esc(run.best || '—')}</dd>
          <dt>Task</dt><dd>${U.esc(run.task || '—')}</dd>
          <dt>Metric</dt><dd>${U.esc(run.metric || '—')}</dd>
          <dt>Hold-out</dt><dd>${runScore(run) ? U.num(runScore(run).value) : '—'}</dd>
        </dl>
        <div class="row" style="margin-top:12px;flex-wrap:wrap">
          <a class="btn btn-ghost btn-sm" href="${API.fileUrl(run.id, 'bundle.pkl')}" download>${Icons.download} bundle.pkl</a>
          <a class="btn btn-ghost btn-sm" href="${API.fileUrl(run.id, 'model.pkl')}" download>${Icons.download} model.pkl</a>
        </div></div></div>
    </div>

    ${predInputBlock}
    ${predTable}
  `;
};

/* --------------------------------------------------------------------------
   tiny SVG line chart (trend)
   -------------------------------------------------------------------------- */
function lineChart(points, w, h) {
  const vals = points.map((p) => p.value).filter((v) => v != null);
  if (!vals.length) return '';
  const pad = 26, foot = 72, left = 72;
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = max - min || 1;
  const n = points.length;
  const X = (i) => left + (i * (w - left - pad)) / Math.max(1, n - 1);
  const Y = (v) => h - foot - ((v - min) / span) * (h - foot - pad);
  const path = points.length >= 2
    ? points.map((p, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${(p.value != null ? Y(p.value) : h - foot).toFixed(1)}`).join(' ')
    : '';
  const dots = points.map((p, i) => p.value != null
    ? `<circle cx="${X(i).toFixed(1)}" cy="${Y(p.value).toFixed(1)}" r="3" fill="#1f4fd8"><title>${U.esc(p.label)}: ${U.num(p.value)}</title></circle>` : '').join('');
  const labels = points.map((p, i) => `<text x="${X(i).toFixed(1)}" y="${h - foot + 16}" text-anchor="end" transform="rotate(-35 ${X(i).toFixed(1)} ${h - foot + 16})" font-size="9" fill="#626a78" font-family="var(--mono)">${U.esc(p.label)}</text>`).join('');
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px">
    <path d="${path}" fill="none" stroke="#1f4fd8" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    ${dots}${labels}</svg>`;
}
