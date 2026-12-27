/* ==========================================================================
   Aster — API client. Talks to the existing Flask backend (/api/*).
   Contracts are preserved: nothing here invents new endpoints.
   ========================================================================== */
'use strict';

const API = {
  async get(url) {
    const res = await fetch(url);
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try { msg = (await res.json()).error || msg; } catch (_) { /* ignore */ }
      throw new Error(msg);
    }
    return res.json();
  },

  async postJson(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  },

  /* ---- settings (Groq key + Qwen model) ---- */
  settings: () => API.get('/api/settings'),
  setSettings: (api_key, model) => API.postJson('/api/settings', { api_key, model }),

  /* ---- runs ---- */
  listRuns: () => API.get('/api/runs'),
  getRun: (id) => API.get(`/api/runs/${id}`),

  createRun(formData) {
    return fetch('/api/runs', { method: 'POST', body: formData })
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        return data;
      });
  },

  resumeRun: (id, target) => API.postJson(`/api/runs/${id}/resume`, { target }),

  deleteRun(id) {
    return fetch(`/api/runs/${id}`, { method: 'DELETE' }).then(async (res) => {
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    });
  },

  /* ---- predictions ---- */
  predictJson(id, record) {
    return fetch(`/api/runs/${id}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(record),
    }).then(async (res) => {
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    });
  },
  predictCsv(id, file) {
    const fd = new FormData();
    fd.append('file', file);
    return fetch(`/api/runs/${id}/predict`, { method: 'POST', body: fd })
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        return data;
      });
  },

  /* ---- ask your data ---- */
  ask: (id, question) => API.postJson(`/api/runs/${id}/ask`, { question }),

  clearChat(id) {
    return fetch(`/api/runs/${id}/chat`, { method: 'DELETE' }).then(async (res) => {
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    });
  },

  /* ---- artifacts ---- */
  fileUrl: (id, name) => `/api/runs/${id}/file/${name}`,
};

/* Parse a CSV string into {headers, rows} (used for local previews and
   predictions.csv loading). */
function parseCSV(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== '');
  if (!lines.length) return { headers: [], rows: [] };
  const headers = lines[0].split(',').map((h) => h.replace(/^"|"$/g, '').trim());
  const rows = lines.slice(1).map((l) => l.split(','));
  return { headers, rows };
}
