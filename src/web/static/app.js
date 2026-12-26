/* ClauseInsight — page-aware workspace shell
   Home runs the full-viewport cursor-reactive tube field; every other page is a
   normal page with a normal cursor. One script, initialised by body[data-page]. */

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const page = document.body.dataset.page || 'home';

const state = {
  contracts: [],
  selected: localStorage.getItem('ci-selected') || '',
};

/* ── helpers ───────────────────────────────────────────────── */

function esc(value = '') {
  return String(value).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

const toast = (message) => {
  const el = $('#toast');
  if (!el) return;
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove('show'), 3200);
};
const showToastError = (error) => toast(error.message || String(error));

/* A visitor can save their own OpenAI API key in this browser (home page
   button). Every model-backed request then carries it in X-OpenAI-Key; with
   no saved key the server falls back to the key in .env. */
const API_KEY_STORAGE = 'ci-openai-key';

function userApiKey() {
  try { return (localStorage.getItem(API_KEY_STORAGE) || '').trim(); } catch { return ''; }
}

async function api(path, body) {
  const key = userApiKey();
  const headers = { 'Content-Type': 'application/json' };
  if (key) headers['X-OpenAI-Key'] = key;
  const opts = body === undefined ? {} : { method: 'POST', headers, body: JSON.stringify(body) };
  const response = await fetch(path, opts);
  let data;
  try { data = await response.json(); } catch { throw new Error(`The server returned ${response.status}.`); }
  if (!response.ok || data.error) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

function setBusy(button, busy, text = 'Working…') {
  if (!button) return;
  if (busy) {
    button.dataset.old = button.textContent;
    button.disabled = true;
    button.textContent = text;
  } else {
    button.disabled = false;
    button.textContent = button.dataset.old || button.textContent;
  }
}

const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const finePointer = () => matchMedia('(pointer:fine)').matches;

/* ── reveal motion ─────────────────────────────────────────── */

function initReveal() {
  if (!('IntersectionObserver' in window)) return;
  const revealer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add('in');
        revealer.unobserve(entry.target);
      }
    });
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.12 });
  $$('[data-reveal]').forEach((el, i) => {
    el.style.transitionDelay = `${Math.min(i % 4, 3) * 70}ms`;
    revealer.observe(el);
  });
}

/* ── counters ──────────────────────────────────────────────── */

function countTo(el, target) {
  if (!el) return;
  const end = Number(target) || 0;
  if (reducedMotion()) { el.textContent = String(end); return; }
  const start = Number(String(el.dataset.value || '0')) || 0;
  el.dataset.value = String(end);
  const duration = 950;
  const t0 = performance.now();
  const pad = (v) => (end < 10 ? String(v).padStart(2, '0') : String(v));
  function step(now) {
    const p = Math.min(1, (now - t0) / duration);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = pad(Math.round(start + (end - start) * eased));
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

async function initHomeStats() {
  try {
    const data = await api('/api/contracts');
    state.contracts = data.contracts || [];
  } catch { /* the landing page still works without the API */ }
  const clauses = state.contracts.reduce((sum, c) => sum + (Number(c.chunk_count) || 0), 0);
  const pages = state.contracts.reduce((sum, c) => sum + (Number(c.last_page) || 0), 0);
  countTo($('#stat-docs'), state.contracts.length);
  countTo($('#stat-clauses'), clauses);
  countTo($('#stat-pages'), pages);
}

/* ── home: tubes cursor across the whole interface ─────────── */

async function initTubes() {
  const canvas = $('#tubes');
  if (!canvas) return;
  if (!finePointer() || reducedMotion()) {
    document.body.classList.add('no-tubes');
    canvas.remove();
    return;
  }
  try {
    // Vendored threejs-components tubes build — three.js is bundled inside it.
    const module = await import('/vendor/tubes1.min.js');
    const TubesCursor = module.default || module.TubesCursor;
    const app = TubesCursor(canvas, {
      tubes: {
        colors: ['#ccff00', '#10b981', '#e9ff9c'],
        lights: { intensity: 200, colors: ['#ccff00', '#10b981', '#d9ff7a', '#ffffff'] },
      },
    });
    window.__clauseTubes = app;
    document.body.classList.add('tubes-live');
  } catch (error) {
    console.warn('3D cursor unavailable, continuing without it.', error);
    document.body.classList.add('no-tubes');
    canvas.remove();
  }
}

function initMagnetic() {
  if (!finePointer() || reducedMotion()) return;
  $$('.magnetic, .cta-button, .action-button').forEach((el) => {
    el.addEventListener('mousemove', (ev) => {
      const r = el.getBoundingClientRect();
      const dx = (ev.clientX - (r.left + r.width / 2)) / r.width;
      const dy = (ev.clientY - (r.top + r.height / 2)) / r.height;
      el.style.transform = `translate(${dx * 6}px, ${dy * 6}px) scale(1.04)`;
    });
    el.addEventListener('mouseleave', () => { el.style.transform = ''; });
  });
}

function initApiKey() {
  const dialog = $('#api-key-dialog');
  const trigger = $('#api-key-button');
  if (!dialog || !trigger) return;
  const form = $('#api-key-form');
  const input = $('#api-key-input');
  const status = $('#api-key-status');
  const clearButton = $('#api-key-clear');

  const paint = () => {
    const has = Boolean(userApiKey());
    trigger.classList.toggle('is-active', has);
    trigger.textContent = has ? 'Your OpenAI key is active' : 'Use your own OpenAI API key';
    trigger.title = has
      ? 'Change or remove the OpenAI key saved in this browser'
      : 'Use your own OpenAI key instead of the server default';
    status.textContent = has
      ? 'A key is saved in this browser. Requests use it instead of the server default.'
      : 'No key saved. Requests use the server default from .env.';
    status.classList.toggle('is-active', has);
    clearButton.disabled = !has;
  };
  const open = () => {
    input.value = userApiKey();
    dialog.hidden = false;
    paint();
    input.focus();
  };
  const close = () => {
    dialog.hidden = true;
    trigger.focus();
  };

  trigger.addEventListener('click', open);
  $('#api-key-close').addEventListener('click', close);
  $('#api-key-cancel').addEventListener('click', close);
  dialog.addEventListener('click', (event) => { if (event.target === dialog) close(); });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !dialog.hidden) close();
  });
  clearButton.addEventListener('click', () => {
    try { localStorage.removeItem(API_KEY_STORAGE); } catch { /* storage unavailable */ }
    input.value = '';
    paint();
    toast('Using the server default key.');
    close();
  });
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const key = input.value.trim();
    if (!key) { toast('Enter an OpenAI API key, or use the server default.'); input.focus(); return; }
    if (key.length > 200 || /\s/.test(key)) { toast('That OpenAI API key is not valid.'); input.focus(); return; }
    try { localStorage.setItem(API_KEY_STORAGE, key); } catch { toast('This browser cannot save the key.'); return; }
    paint();
    close();
    toast('Your OpenAI key is saved for this browser.');
  });
  paint();
}

function initHome() {
  initTubes();
  initMagnetic();
  initHomeStats();
  initApiKey();
}

/* ── contracts page ────────────────────────────────────────── */

function contractRow(c) {
  const name = esc(c.source_name);
  const selected = c.source_name === state.selected;
  const pages = c.first_page || c.last_page ? `${c.first_page || '—'}–${c.last_page || '—'}` : '—';
  const ingested = (c.last_ingested || '').slice(0, 10);
  return `<div class="contract-row${selected ? ' is-selected' : ''}">
    <span class="file-mark">PDF</span>
    <span class="file-info">
      <b title="${name}">${name}</b>
      <small><span>${Number(c.chunk_count)} clauses</span><span>PAGES ${esc(pages)}</span>${ingested ? `<span>${esc(ingested)}</span>` : ''}</small>
    </span>
    <span class="contract-actions">
      <button type="button" class="view-pdf" data-pdf-name="${name}" data-pdf-page="1" title="View this PDF">View PDF</button>
      <button data-select="${name}" aria-pressed="${selected}">${selected ? 'Selected ✓' : 'Select'}</button>
      <button class="remove" data-delete="${name}" title="Remove contract" aria-label="Remove ${name}">×</button>
    </span>
  </div>`;
}

async function loadContracts() {
  const list = $('#contract-list');
  try {
    const data = await api('/api/contracts');
    state.contracts = data.contracts || [];
    $('#contract-count').textContent = `${String(state.contracts.length).padStart(2, '0')} document${state.contracts.length === 1 ? '' : 's'}`;

    if (!state.contracts.length) {
      list.innerHTML = `<div class="empty-state"><span class="empty-mark" aria-hidden="true">⌁</span><b>Your library is ready</b><p>Uploaded contracts appear here with clause counts, page ranges, and ingestion dates.</p></div>`;
      return;
    }
    if (!state.contracts.some((c) => c.source_name === state.selected)) state.selected = state.contracts[0].source_name;
    localStorage.setItem('ci-selected', state.selected);
    list.innerHTML = state.contracts.map(contractRow).join('');
  } catch (e) {
    list.innerHTML = `<div class="empty-state"><b>Could not load your library</b><p>${esc(e.message)}</p></div>`;
  }
}

function initContracts() {
  const fileInput = $('#file-input');
  const dropzone = $('#dropzone');

  $('#choose-file').addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
  dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  dropzone.addEventListener('click', (e) => { if (!e.target.closest('#choose-file')) fileInput.click(); });
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragging'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragging'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragging');
    if (e.dataTransfer.files[0]) ingest(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) ingest(fileInput.files[0]); });

  $('#refresh').addEventListener('click', loadContracts);
  $('#refresh-list')?.addEventListener('click', loadContracts);

  $('#contract-list').addEventListener('click', async (e) => {
    const select = e.target.closest('[data-select]');
    const del = e.target.closest('[data-delete]');
    if (select) {
      state.selected = select.dataset.select;
      localStorage.setItem('ci-selected', state.selected);
      loadContracts();
      return;
    }
    if (del) {
      const name = del.dataset.delete;
      if (!confirm(`Remove “${name}” and all of its indexed clauses?`)) return;
      try {
        await api('/api/delete', { name });
        if (state.selected === name) state.selected = '';
        await loadContracts();
        toast('Contract removed from the library.');
      } catch (err) { showToastError(err); }
    }
  });

  loadContracts();
}

async function ingest(file) {
  if (file.type !== 'application/pdf' && !file.name.toLowerCase().endsWith('.pdf')) {
    toast('This workspace currently accepts PDF contracts.');
    return;
  }
  $('#upload-progress').hidden = false;
  $('#upload-status').textContent = 'Reading and preparing the PDF…';
  try {
    const maxMb = Number((await api('/api/contracts')).max_upload_mb || 50);
    if (file.size > maxMb * 1024 * 1024) throw new Error(`Choose a PDF smaller than ${maxMb} MB.`);
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('Could not read this PDF.'));
      reader.readAsDataURL(file);
    });
    const data = await api('/api/ingest', { name: file.name, content: String(dataUrl).split(',')[1] });
    state.selected = data.name;
    localStorage.setItem('ci-selected', state.selected);
    await loadContracts();
    $('#upload-status').textContent = `Ready · ${data.pages} pages · ${data.clauses} clauses · ${data.embedded} embedded`;
    toast(`“${data.name}” is ready for review.`);
    if (data.ocr_used) toast(`OCR recovered text for ${data.ocr_page_count} pages.`);
  } catch (e) {
    $('#upload-status').textContent = 'Could not process this PDF';
    showToastError(e);
  } finally {
    $('#file-input').value = '';
    setTimeout(() => { $('#upload-progress').hidden = true; }, 5200);
  }
}

/* ── tool pages: Q&A, risk, obligations, deadlines ─────────── */

async function initTool() {
  const select = $('#contract-select');
  const form = $('#tool-form');
  const submit = $('#run-button');

  if (page === 'qa') initQaChat();

  try {
    const data = await api('/api/contracts');
    state.contracts = data.contracts || [];
  } catch (e) {
    showToastError(e);
  }

  if (!state.contracts.length) {
    restoreToolState();
    $('#no-contracts').hidden = false;
    $('#contract-select').disabled = true;
    $('#batch').disabled = true;
    $('#top-only')?.setAttribute('disabled', '');
    $('.text-input')?.setAttribute('disabled', '');
    submit.disabled = true;
    return;
  }

  if (page === 'qa') {
    select.innerHTML = `<option value="">All uploaded contracts</option>${state.contracts
      .map((c) => `<option value="${esc(c.source_name)}">${esc(c.source_name)}</option>`).join('')}`;
  } else {
    const chosen = state.contracts.some((c) => c.source_name === state.selected)
      ? state.selected
      : state.contracts[0].source_name;
    state.selected = chosen;
    localStorage.setItem('ci-selected', chosen);
    select.innerHTML = state.contracts
      .map((c) => `<option value="${esc(c.source_name)}" ${c.source_name === chosen ? 'selected' : ''}>${esc(c.source_name)}</option>`).join('');
    select.value = chosen;
    select.addEventListener('change', () => {
      state.selected = select.value;
      localStorage.setItem('ci-selected', state.selected);
    });
  }

  form.addEventListener('input', persistToolState);
  form.addEventListener('change', persistToolState);
  restoreToolState();

  resumeJob();
  $('#result').addEventListener('click', (event) => {
    if (event.target.closest('#job-cancel')) cancelJob();
    const groundButton = event.target.closest('[data-ground]');
    if (groundButton) groundClause(groundButton);
  });

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const runners = { qa: runQa, risk: runRisk, obligations: runObligations, deadlines: runDeadlines };
    (runners[page] || (() => {}))();
  });

  if (page === 'qa') {
    $('#query').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); form.requestSubmit(); }
    });
    if (!$('#result').innerHTML.trim()) $('#query').focus();
  }
}

/* Results survive page navigation: every page keeps its last result and its
   form state for the lifetime of the tab (sessionStorage). */

const RESULT_KEY = `ci-results:v2:${page}`; // v2 drops old risk results that repeated the assessment cell
const TOOL_KEY = `ci-tool:${page}`;

function setResultsNote(text) {
  const el = $('#results-note');
  if (el) el.textContent = text;
}

function rememberResult(html, note) {
  setResultsNote(note);
  try { sessionStorage.setItem(RESULT_KEY, JSON.stringify({ html, note, at: Date.now() })); } catch { /* storage unavailable */ }
}

function persistToolState() {
  const data = {};
  if ($('#query')) data.query = $('#query').value;
  if ($('#batch')) data.batch = $('#batch').value;
  if ($('#top-only')) data.topOnly = $('#top-only').checked;
  if ($('#contract-select')) data.contract = $('#contract-select').value;
  try { sessionStorage.setItem(TOOL_KEY, JSON.stringify(data)); } catch { /* storage unavailable */ }
}

function restoreToolState() {
  let saved = null;
  let savedResult = null;
  try {
    saved = JSON.parse(sessionStorage.getItem(TOOL_KEY) || 'null');
    savedResult = JSON.parse(sessionStorage.getItem(RESULT_KEY) || 'null');
  } catch { /* ignore unreadable storage */ }

  if (saved) {
    if (typeof saved.query === 'string' && $('#query')) $('#query').value = saved.query;
    if (saved.batch && $('#batch')) $('#batch').value = saved.batch;
    if (typeof saved.topOnly === 'boolean' && $('#top-only')) $('#top-only').checked = saved.topOnly;
    const select = $('#contract-select');
    if (select && typeof saved.contract === 'string' && [...select.options].some((o) => o.value === saved.contract)) {
      select.value = saved.contract;
      if (page !== 'qa' && saved.contract) {
        state.selected = saved.contract;
        localStorage.setItem('ci-selected', state.selected);
      }
    }
  }

  // Q&A keeps its own conversation log (ci-chat) instead of the single-result slot.
  if (savedResult && savedResult.html && page !== 'qa') {
    $('#placeholder').hidden = true;
    $('#result').innerHTML = savedResult.html;
    setResultsNote(savedResult.note || 'Restored from this session');
  }
}

function beginRun(button, result, label) {
  $('#placeholder').hidden = true;
  persistToolState();
  setBusy(button, true, label);
  setResultsNote(label);
  result.innerHTML = `<div class="loading"><i></i>${esc(label)}</div>`;
}

function endRun(button, result, html, note) {
  result.innerHTML = html;
  setBusy(button, false);
  rememberResult(html, note);
}

function failRun(button, result, error) {
  result.innerHTML = `<div class="error-box">${esc(error.message || String(error))}</div>`;
  setBusy(button, false);
  setResultsNote('Last run failed');
}

/* Q&A is a conversation: each turn keeps its question and answer on the
   thread, the composer sits below the latest exchange, and the whole
   thing survives navigation for the lifetime of the tab. */

const CHAT_KEY = 'ci-chat';
const MAX_TURNS = 30;

let chat = [];

function loadChat() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(CHAT_KEY) || '[]');
    return Array.isArray(saved) ? saved : [];
  } catch { return []; }
}

function saveChat() {
  try { sessionStorage.setItem(CHAT_KEY, JSON.stringify(chat)); } catch { /* storage unavailable */ }
}

function chatMeta(turn) {
  return [
    turn.scope || 'All contracts',
    turn.mode === 'overview' ? 'whole document' : turn.mode ? 'matched clauses' : '',
    turn.tokens ? `≈${turn.tokens} tokens` : '',
  ].filter(Boolean).join(' · ');
}

function chatChunkDetails(chunks = []) {
  if (!chunks.length) return '';
  return `<details class="chat-sources"><summary class="mono">Retrieved clause text (${chunks.length})</summary>${chunks.map((c) => `<div class="chat-source"><div class="chat-source-head"><b>${esc(c.clause_id)} · ${esc(c.source_name)} · page ${esc(c.page_start)}</b>${pdfLink(c.source_name, c.page_start, c.clause_id, 'View in PDF')}</div><span>${esc(c.full_text)}</span></div>`).join('')}</details>`;
}

/* A citation chip is a button: it opens the stored PDF at the clause's page
   and highlights the cited text there (see the PDF viewer at the end). */

function pdfAttrs(chunk) {
  return `data-pdf-name="${esc(chunk.source_name || '')}" data-pdf-page="${esc(chunk.page_start || 1)}" data-pdf-clause="${esc(chunk.clause_id || '')}"`;
}

function chatCitationList(turn) {
  const chunks = turn.chunks || [];
  const cites = turn.citations || [];
  const chips = [];
  for (let i = 0; i < Math.max(chunks.length, cites.length); i += 1) {
    const chunk = chunks[i];
    const label = cites[i] || (chunk ? `${chunk.clause_id} · ${chunk.source_name} · p.${chunk.page_start}` : '');
    if (!label) continue;
    if (!chunk || !chunk.source_name) {
      chips.push(`<span class="citation-chip">${esc(label)}</span>`);
      continue;
    }
    chips.push(`<button type="button" class="citation-chip citation-link" ${pdfAttrs(chunk)} title="Open this citation in the PDF"><span>${esc(label)}</span><i aria-hidden="true">PDF ↗</i></button>`);
  }
  return chips.length ? `<div class="citation-list">${chips.join('')}</div>` : '';
}

function renderTurn(turn) {
  const body = turn.status === 'loading'
    ? '<div class="loading"><i></i>Reading the contract…</div>'
    : turn.status === 'error'
      ? `<div class="error-box">${esc(turn.error || 'Something went wrong.')}</div>`
      : `<div class="answer-text">${esc(turn.answer || '')}</div>${chatCitationList(turn)}${chatChunkDetails(turn.chunks)}`;
  return `<article class="chat-turn" data-state="${esc(turn.status || 'done')}">
    <div class="chat-msg chat-msg-user">
      <span class="chat-role mono">You</span>
      <p class="chat-bubble">${esc(turn.q)}</p>
      <span class="chat-meta mono">${esc(chatMeta(turn))}</span>
    </div>
    <div class="chat-msg chat-msg-bot">
      <span class="chat-role mono">ClauseInsight</span>
      <div class="chat-bubble chat-bubble-bot">${body}</div>
    </div>
  </article>`;
}

function renderChat() {
  const log = $('#result');
  if (!log) return;
  log.innerHTML = chat.map(renderTurn).join('');
  log.classList.toggle('is-empty', !chat.length);
  $('#placeholder').hidden = chat.length > 0;
  const clear = $('#clear-chat');
  if (clear) clear.disabled = !chat.length;
  const loading = chat.some((turn) => turn.status === 'loading');
  setResultsNote(loading
    ? 'Reading the contract…'
    : chat.length
      ? `${chat.length} question${chat.length === 1 ? '' : 's'} in this conversation`
      : 'Nothing asked yet');
}

function scrollChat() {
  const log = $('#result');
  const last = log?.lastElementChild;
  if (!last) return;
  requestAnimationFrame(() => last.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'nearest' }));
}

function initQaChat() {
  chat = loadChat();
  renderChat();

  const dialog = $('#clear-dialog');
  const clear = $('#clear-chat');
  if (!dialog || !clear) return;

  const openDialog = () => { dialog.hidden = false; $('#clear-cancel').focus(); };
  const closeDialog = () => { dialog.hidden = true; clear.focus(); };

  clear.addEventListener('click', () => { if (chat.length) openDialog(); });
  $('#clear-cancel').addEventListener('click', closeDialog);
  $('#clear-confirm').addEventListener('click', () => {
    chat = [];
    saveChat();
    renderChat();
    closeDialog();
    toast('All responses cleared.');
    $('#query').focus();
  });
  dialog.addEventListener('click', (event) => { if (event.target === dialog) closeDialog(); });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !dialog.hidden) closeDialog();
  });
}

async function runQa() {
  const button = $('#run-button');
  const query = $('#query').value.trim();
  if (!query) { $('#query').focus(); toast('Type a question about the contract.'); return; }
  const scope = $('#contract-select').value;
  const topK = Number($('#batch').value);
  const turn = { q: query, scope: scope || '', mode: '', tokens: 0, status: 'loading', at: Date.now() };

  chat.push(turn);
  if (chat.length > MAX_TURNS) chat = chat.slice(-MAX_TURNS);
  $('#query').value = '';
  persistToolState();
  renderChat();
  scrollChat();

  const idleLabel = button.dataset.idle || (button.dataset.idle = button.innerHTML);
  button.innerHTML = 'Thinking…';
  button.disabled = true;

  try {
    const data = await api('/api/ask', { query, contracts: scope ? [scope] : null, top_k: topK });
    Object.assign(turn, {
      status: 'done',
      answer: data.answer || '',
      citations: data.citations || [],
      chunks: data.chunks || [],
      mode: data.retrieval_mode || '',
      tokens: Number(data.token_estimate) || 0,
    });
  } catch (e) {
    Object.assign(turn, { status: 'error', error: e.message || String(e) });
  } finally {
    button.disabled = false;
    button.innerHTML = idleLabel;
    saveChat();
    renderChat();
    scrollChat();
    $('#query').focus();
  }
}

/* ---- background scans: progress, batch counts, cancel, resume ---- */

const JOB_KEY = `ci-job:${page}`;
const JOB_LABELS = { risk: 'Risk scan', obligations: 'Obligation extraction', deadlines: 'Deadline extraction' };

let pollTimer = 0;

const jobLabel = () => JOB_LABELS[page] || 'Analysis';

function saveJob(info) {
  try { sessionStorage.setItem(JOB_KEY, JSON.stringify(info)); } catch { /* storage unavailable */ }
}

function loadJob() {
  try { return JSON.parse(sessionStorage.getItem(JOB_KEY) || 'null'); } catch { return null; }
}

function clearJob() {
  clearTimeout(pollTimer);
  pollTimer = 0;
  try { sessionStorage.removeItem(JOB_KEY); } catch { /* storage unavailable */ }
}

function progressMarkup(snap) {
  const total = Number(snap.total_batches) || 0;
  const done = Number(snap.completed_batches) || 0;
  const percent = Math.max(0, Math.min(100, Number(snap.percent) || 0));
  const batches = total ? `Batch ${done} of ${total}` : 'Preparing clauses…';
  const cancelling = !!snap.cancel_requested;
  return `<div class="job-card">
    <div class="job-top">
      <span class="mono job-state"><i class="dot"></i> ${esc(jobLabel())} running</span>
      <span class="job-pct">${percent}%</span>
    </div>
    <div class="job-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}" aria-label="${esc(jobLabel())} progress"><i style="width:${percent}%"></i></div>
    <div class="job-foot">
      <span class="mono job-batches">${esc(batches)}</span>
      <span class="mono job-elapsed">${Math.round(Number(snap.elapsed_seconds) || 0)}s elapsed</span>
      <button type="button" class="cancel-button" id="job-cancel" ${cancelling ? 'disabled' : ''}>${cancelling ? 'Cancelling…' : 'Cancel run'}</button>
    </div>
    <p class="mono job-hint">You can leave this page — the run keeps going and the result will be waiting when you come back.</p>
  </div>`;
}

function renderProgress(snap) {
  $('#placeholder').hidden = true;
  const button = $('#run-button');
  if (button) button.textContent = 'Running…';
  $('#result').innerHTML = progressMarkup(snap);
  const total = Number(snap.total_batches) || 0;
  setResultsNote(total
    ? `${jobLabel()} · ${snap.percent}% · batch ${snap.completed_batches}/${total}`
    : `${jobLabel()} · starting…`);
}

async function cancelJob() {
  const saved = loadJob();
  if (!saved) return;
  const button = $('#job-cancel');
  if (button) { button.disabled = true; button.textContent = 'Cancelling…'; }
  try {
    await api('/api/jobs/cancel', { id: saved.id });
    setResultsNote('Cancelling after the current batch…');
  } catch (e) {
    toast(e.message || 'Could not cancel this run.');
  }
}

function watchJob(jobId) {
  clearTimeout(pollTimer);
  pollTimer = 0;
  const tick = async () => {
    let snap;
    try {
      snap = await api(`/api/jobs?id=${encodeURIComponent(jobId)}`);
    } catch (error) {
      clearJob();
      failRun($('#run-button'), $('#result'), error);
      return;
    }
    if (snap.state === 'missing') {
      clearJob();
      setBusy($('#run-button'), false);
      $('#placeholder').hidden = false;
      $('#result').innerHTML = '';
      setResultsNote('That run is no longer available');
      return;
    }
    if (snap.state === 'running') {
      renderProgress(snap);
      pollTimer = setTimeout(tick, 1100);
      return;
    }
    handleJobDone(snap);
  };
  tick();
}

function handleJobDone(snap) {
  clearJob();
  setBusy($('#run-button'), false);
  if (snap.state === 'error') {
    $('#result').innerHTML = `<div class="error-box">${esc(snap.error || 'The run failed.')}</div>`;
    setResultsNote('Last run failed');
    return;
  }
  const cancelledNote = snap.state === 'cancelled'
    ? `Cancelled after batch ${snap.completed_batches} of ${snap.total_batches}`
    : '';
  const data = snap.result || {};
  if (page === 'risk') renderRisk(data, cancelledNote);
  else if (page === 'obligations') renderObligations(data, cancelledNote);
  else renderDeadlines(data, cancelledNote);
}

async function startJobFlow(kind, options) {
  const button = $('#run-button');
  const result = $('#result');
  beginRun(button, result, `Starting ${jobLabel().toLowerCase()}…`);
  try {
    const snap = await api('/api/jobs', { kind, name: $('#contract-select').value, ...options });
    saveJob({ id: snap.id, kind, name: snap.name, startedAt: Date.now() });
    renderProgress(snap);
    watchJob(snap.id);
  } catch (e) {
    failRun(button, result, e);
  }
}

function resumeJob() {
  const saved = loadJob();
  if (!saved) return;
  setBusy($('#run-button'), true, 'Running…');
  $('#placeholder').hidden = true;
  watchJob(saved.id);
}

function runRisk() {
  return startJobFlow('scan', {
    skip_sub_clauses: $('#top-only').checked,
    batch_size: Number($('#batch').value),
  });
}

function runObligations() {
  return startJobFlow('obligations', {
    skip_sub_clauses: $('#top-only').checked,
    batch_size: Number($('#batch').value),
  });
}

function runDeadlines() {
  return startJobFlow('obligations', {
    skip_sub_clauses: $('#top-only').checked,
    batch_size: Number($('#batch').value),
  });
}

const RISK_RANK = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3, UNKNOWN: 4 };

function riskLevel(value) {
  return String(value || '').trim().toUpperCase() || 'UNKNOWN';
}

/* Only flagged clauses get a web lookup — LOW terms are rarely worth external
   validation, and the grounding pass is scoped the same way. */
const WEB_SEARCH_LEVELS = new Set(['HIGH', 'CRITICAL', 'MEDIUM']);

function webQueryText(x) {
  const topic = (x.heading || x.category || '').trim()
    || (x.reason || '').split(/\s+/).slice(0, 8).join(' ');
  return `${topic} clause commercial contract`.replace(/\s+/g, ' ').trim();
}

function duckLinkFor(x) {
  return `https://duckduckgo.com/?q=${encodeURIComponent(webQueryText(x))}&ia=web`;
}

function webSearchButton(x) {
  if (!WEB_SEARCH_LEVELS.has(x.level)) return '';
  return `<button type="button" class="web-search" data-ground data-clause="${esc(x.clause_id)}"
    data-source="${esc(x.source_name)}" data-category="${esc(x.category || '')}"
    data-heading="${esc(x.heading || '')}" data-reason="${esc(x.reason || '')}"
    data-level="${esc(x.level)}" data-page="${esc(x.page_start ?? '')}"
    data-duck="${esc(duckLinkFor(x))}">Search web <i aria-hidden="true">↗</i></button>`;
}

function webSourcesPanel(x) {
  return WEB_SEARCH_LEVELS.has(x.level) ? '<div class="web-sources" hidden></div>' : '';
}

const webHost = (url) => {
  try { return new URL(url).hostname.replace(/^www\./, ''); } catch { return 'source'; }
};

function webSourcesMarkup(data, duck) {
  const sources = data.sources || [];
  const query = data.query_used
    ? `<p class="mono web-query">duckduckgo · “${esc(data.query_used)}”</p>` : '';
  const fallback = `<a class="web-source-link" href="${esc(duck)}" target="_blank" rel="noopener noreferrer">Open on DuckDuckGo ↗</a>`;
  if (data.error) {
    return `${query}<p class="web-note web-note-error">${esc(data.error)}</p>${fallback}`;
  }
  if (!sources.length) {
    return `${query}<p class="web-note">No supporting sources came back for this clause.</p>${fallback}`;
  }
  const list = sources.map((s) => `<li>
      <a class="web-source" href="${esc(s.url)}" target="_blank" rel="noopener noreferrer"><b>${esc(s.title)}</b><span class="web-source-host">${esc(webHost(s.url))}</span></a>
      ${s.snippet ? `<p>${esc(s.snippet)}</p>` : ''}
    </li>`).join('');
  return `${query}<ul class="web-source-list">${list}</ul>${fallback}`;
}

async function groundClause(button) {
  if (button.dataset.busy === '1') return;
  const panel = button.closest('tr')?.querySelector('.web-sources');
  if (!panel) return;
  const duck = button.dataset.duck || '';
  button.dataset.busy = '1';
  button.disabled = true;
  button.textContent = 'Searching DuckDuckGo…';
  panel.hidden = false;
  panel.innerHTML = '<p class="web-note">Searching DuckDuckGo for supporting sources…</p>';
  try {
    const data = await api('/api/ground', {
      name: button.dataset.source,
      clause_id: button.dataset.clause,
      category: button.dataset.category,
      heading: button.dataset.heading,
      reason: button.dataset.reason,
      risk_level: button.dataset.level,
      page_start: Number(button.dataset.page) || 0,
    });
    panel.innerHTML = webSourcesMarkup(data, duck);
    button.textContent = 'Search again';
  } catch (error) {
    panel.innerHTML = `<p class="web-note web-note-error">${esc(error.message || String(error))}</p>`
      + `<a class="web-source-link" href="${esc(duck)}" target="_blank" rel="noopener noreferrer">Open on DuckDuckGo ↗</a>`;
    button.textContent = 'Search web';
  } finally {
    delete button.dataset.busy;
    button.disabled = false;
  }
  rememberResult($('#result').innerHTML, $('#results-note')?.textContent || '');
}

function renderRisk(d, cancelled = '') {
  const labels = (d.labels || [])
    .map((x) => ({ ...x, level: riskLevel(x.risk_level) }))
    .sort((a, b) => (RISK_RANK[a.level] ?? 9) - (RISK_RANK[b.level] ?? 9));
  const counts = labels.reduce((acc, x) => { acc[x.level] = (acc[x.level] || 0) + 1; return acc; }, {});
  const name = d.source_name || $('#contract-select').value;
  const total = Number(d.total_clauses) || 0;
  const unknown = counts.UNKNOWN || 0;
  const cards = [
    { cls: 'high', label: 'High risk', note: 'Act before signing' },
    { cls: 'medium', label: 'Medium risk', note: 'Review and negotiate' },
    { cls: 'low', label: 'Low risk', note: 'Acceptable as drafted' },
  ].map((c) => {
    const level = c.cls.toUpperCase();
    const value = (counts[level] || 0) + (level === 'HIGH' ? counts.CRITICAL || 0 : 0);
    return `<div class="kpi-card kpi-${c.cls}">
      <span class="mono kpi-label">${c.label}</span>
      <b class="kpi-value">${value}</b>
      <span class="kpi-note">${c.note}</span>
    </div>`;
  }).join('');
  const note = cancelled
    ? `${cancelled} · ${labels.length} classified`
    : `${name} · ${total} clauses · ${counts.HIGH || 0} high risk`;
  endRun($('#run-button'), $('#result'), `<div class="result-box">
    <h3>${esc(name)} · ${total} clauses reviewed</h3>
    <p class="result-sub">${cancelled ? `<span class="cancel-note">${esc(cancelled)}</span> · ` : ''}${labels.length} classified · ${unknown} unknown · ${Number(d.elapsed_seconds || 0).toFixed(1)} sec · sorted high to low</p>
    <div class="kpi-row">${cards}</div>
    ${labels.length ? `<table class="result-table"><thead><tr><th>Risk / clause</th><th>Assessment &amp; next step</th></tr></thead><tbody>${labels.map((x) => `<tr>
      <td><span class="badge ${esc(x.level)}">${esc(x.level.toLowerCase())}</span><div class="cell-lead">${esc(x.clause_id)}</div><small>${esc(x.source_name)} · p.${esc(x.page_start)}</small>${pdfLink(x.source_name || name, x.page_start, x.clause_id)}${webSearchButton(x)}</td>
      <td><b>${esc(x.heading || x.category)}</b><br>${esc(x.reason)}${x.recommended_action ? `<br><br><span class="ok">Suggested action:</span> ${esc(x.recommended_action)}` : ''}${webSourcesPanel(x)}</td>
    </tr>`).join('')}</tbody></table>` : '<p class="result-sub">No clause classifications were returned.</p>'}
  </div>`, note);
}

function renderObligations(d, cancelled = '') {
  const rows = (d.obligations || []).filter((x) => !x.is_extraction_failure);
  const dated = rows.filter((x) => x.date_value);
  const sourceName = d.source_name || $('#contract-select').value;
  const note = cancelled
    ? `${cancelled} · ${rows.length} obligations`
    : `${rows.length} obligations · ${dated.length} with dates`;
  endRun($('#run-button'), $('#result'), `<div class="result-box">
    <h3>${esc(sourceName)} · ${rows.length} obligations</h3>
    <p class="result-sub">${cancelled ? `<span class="cancel-note">${esc(cancelled)}</span> · ` : ''}${dated.length} with fixed dates · ${d.total_clauses} clauses checked · ${Number(d.elapsed_seconds || 0).toFixed(1)} sec${d.failed_count ? ` · ${d.failed_count} clauses failed` : ''}</p>
    ${rows.length ? `<table class="result-table"><thead><tr><th>Type / date</th><th>Obligation</th><th>Source</th></tr></thead><tbody>${rows.map((x) => `<tr>
      <td><span class="badge">${esc(x.obligation_type)}</span><div class="cell-lead">${esc(x.date_value || x.period_value || 'Date not specified')}</div></td>
      <td>${esc(x.description)}</td>
      <td>${esc(x.clause_id)}<br><small>${esc(x.source_name)} · p.${esc(x.page_start)}</small>${pdfLink(x.source_name, x.page_start, x.clause_id)}</td>
    </tr>`).join('')}</tbody></table>` : '<p class="result-sub">No obligations were found in the selected contract.</p>'}
  </div>`, note);
}

function dateValue(value) {
  const t = Date.parse(value);
  return Number.isNaN(t) ? Number.POSITIVE_INFINITY : t;
}

function renderDeadlines(d, cancelled = '') {
  const rows = (d.obligations || []).filter((x) => !x.is_extraction_failure);
  const dated = rows.filter((x) => x.date_value);
  dated.sort((a, b) => dateValue(a.date_value) - dateValue(b.date_value));
  const sourceName = d.source_name || $('#contract-select').value;
  const note = cancelled
    ? `${cancelled} · ${dated.length} dated`
    : `${dated.length} dated deadlines · sorted by date`;
  endRun($('#run-button'), $('#result'), `<div class="result-box">
    <h3>${esc(sourceName)} · ${dated.length} dated deadlines</h3>
    <p class="result-sub">${cancelled ? `<span class="cancel-note">${esc(cancelled)}</span> · ` : ''}${rows.length - dated.length} period-based terms stayed on the obligations page · ${d.total_clauses} clauses checked · ${Number(d.elapsed_seconds || 0).toFixed(1)} sec</p>
    ${dated.length ? `<div class="deadline-list">${dated.map((x) => `<div class="deadline-row">
      <div class="deadline-date"><span class="mono">deadline</span><b>${esc(x.date_value)}</b></div>
      <div class="deadline-body"><b>${esc(x.description)}</b><span class="mono">${esc(x.clause_id)} · ${esc(x.source_name)} · p.${esc(x.page_start)}</span>${pdfLink(x.source_name, x.page_start, x.clause_id)}</div>
      <span class="badge">${esc(x.obligation_type)}</span>
    </div>`).join('')}</div>` : '<p class="result-sub">No dated deadlines were found in the selected contract.</p>'}
  </div>`, note);
}

/* ── boot ──────────────────────────────────────────────────── */

initReveal();

if (page === 'home') initHome();
else if (page === 'contracts') initContracts();
else if (['qa', 'risk', 'obligations', 'deadlines'].includes(page)) initTool();

const PDF_ZOOMS = [1, 1.4, 2, 2.75];
const PDF_DEFAULT_ZOOM_INDEX = 1;
const pdfViewer = { root: null, name: '', page: 1, pages: 0, clause: '', zoomIndex: PDF_DEFAULT_ZOOM_INDEX, seq: 0, opener: null };

function pdfLink(name, page, clause, label = 'View PDF') {
  if (!name) return '';
  return `<button type="button" class="pdf-inline" data-pdf-name="${esc(name)}" data-pdf-page="${esc(page || 1)}" data-pdf-clause="${esc(clause || '')}" title="Open the PDF at this clause">${esc(label)} <i aria-hidden="true">↗</i></button>`;
}

function ensurePdfViewer() {
  if (pdfViewer.root) return pdfViewer.root;
  const root = document.createElement('div');
  root.className = 'pdf-backdrop';
  root.id = 'pdf-viewer';
  root.hidden = true;
  root.innerHTML = `<div class="pdf-modal" role="dialog" aria-modal="true" aria-labelledby="pdf-viewer-title">
    <header class="pdf-head">
      <div class="pdf-title-wrap">
        <span class="modal-kicker mono">View PDF</span>
        <h2 id="pdf-viewer-title"></h2>
      </div>
      <div class="pdf-tools">
        <button type="button" class="pdf-tool" id="pdf-prev" aria-label="Previous page">← Prev</button>
        <span class="mono pdf-page-count" id="pdf-page-count">Page 1</span>
        <button type="button" class="pdf-tool" id="pdf-next" aria-label="Next page">Next →</button>
        <button type="button" class="pdf-tool" id="pdf-zoom-out" aria-label="Zoom out">−</button>
        <span class="mono pdf-zoom-label" id="pdf-zoom-label"></span>
        <button type="button" class="pdf-tool" id="pdf-zoom-in" aria-label="Zoom in">+</button>
        <a class="pdf-tool" id="pdf-raw" href="#" target="_blank" rel="noopener noreferrer">Open original ↗</a>
        <button type="button" class="pdf-close" id="pdf-close" aria-label="Close PDF viewer">×</button>
      </div>
    </header>
    <p class="mono pdf-status" id="pdf-status" role="status"></p>
    <div class="pdf-stage" id="pdf-stage"></div>
  </div>`;
  document.body.appendChild(root);
  pdfViewer.root = root;

  root.addEventListener('click', (event) => { if (event.target === root) closePdfViewer(); });
  $('#pdf-close', root).addEventListener('click', closePdfViewer);
  $('#pdf-prev', root).addEventListener('click', () => stepPdfPage(-1));
  $('#pdf-next', root).addEventListener('click', () => stepPdfPage(1));
  $('#pdf-zoom-in', root).addEventListener('click', () => stepPdfZoom(1));
  $('#pdf-zoom-out', root).addEventListener('click', () => stepPdfZoom(-1));
  return root;
}

function openPdfViewer({ name, page = 1, clause = '' }) {
  const root = ensurePdfViewer();
  pdfViewer.opener = document.activeElement;
  pdfViewer.name = name || '';
  pdfViewer.page = Math.max(1, Number(page) || 1);
  pdfViewer.pages = 0;
  pdfViewer.clause = clause || '';
  pdfViewer.zoomIndex = PDF_DEFAULT_ZOOM_INDEX;
  root.hidden = false;
  document.body.classList.add('pdf-open');
  $('#pdf-viewer-title', root).textContent = pdfViewer.name || 'Document';
  $('#pdf-raw', root).href = `/api/pdf?name=${encodeURIComponent(pdfViewer.name)}`;
  $('#pdf-prev', root).disabled = true;
  $('#pdf-next', root).disabled = true;
  $('#pdf-zoom-label', root).textContent = `${Math.round(PDF_ZOOMS[pdfViewer.zoomIndex] * 100)}%`;
  loadPdfPage();
  $('#pdf-close', root).focus();
}

function closePdfViewer() {
  if (!pdfViewer.root || pdfViewer.root.hidden) return;
  pdfViewer.seq += 1; // drop a page that is still rendering
  pdfViewer.root.hidden = true;
  document.body.classList.remove('pdf-open');
  const opener = pdfViewer.opener;
  pdfViewer.opener = null;
  if (opener && typeof opener.focus === 'function') opener.focus({ preventScroll: true });
}

function stepPdfPage(delta) {
  const next = pdfViewer.page + delta;
  if (next < 1 || (pdfViewer.pages && next > pdfViewer.pages)) return;
  pdfViewer.page = next;
  loadPdfPage();
}

function stepPdfZoom(delta) {
  const next = Math.max(0, Math.min(PDF_ZOOMS.length - 1, pdfViewer.zoomIndex + delta));
  if (next === pdfViewer.zoomIndex) return;
  pdfViewer.zoomIndex = next;
  $('#pdf-zoom-label', pdfViewer.root).textContent = `${Math.round(PDF_ZOOMS[next] * 100)}%`;
  loadPdfPage();
}

async function loadPdfPage() {
  const root = pdfViewer.root;
  if (!root) return;
  const seq = ++pdfViewer.seq;
  const stage = $('#pdf-stage', root);
  const status = $('#pdf-status', root);
  const prev = $('#pdf-prev', root);
  const next = $('#pdf-next', root);
  stage.innerHTML = '<div class="loading"><i></i>Rendering page…</div>';
  status.textContent = `Loading page ${pdfViewer.page}…`;
  status.classList.remove('is-warn');
  prev.disabled = pdfViewer.page <= 1;
  next.disabled = true;
  try {
    const params = new URLSearchParams({
      name: pdfViewer.name,
      page: String(pdfViewer.page),
      zoom: String(PDF_ZOOMS[pdfViewer.zoomIndex]),
    });
    if (pdfViewer.clause) params.set('clause', pdfViewer.clause);
    const data = await api(`/api/pdf/page?${params.toString()}`);
    if (seq !== pdfViewer.seq) return; // a newer page was requested, or the viewer closed
    pdfViewer.page = Number(data.page) || pdfViewer.page;
    pdfViewer.pages = Number(data.pages) || 0;
    $('#pdf-page-count', root).textContent = `Page ${pdfViewer.page} of ${pdfViewer.pages}`;
    prev.disabled = pdfViewer.page <= 1;
    next.disabled = pdfViewer.page >= pdfViewer.pages;
    stage.innerHTML = `<img src="${data.image}" width="${data.width}" height="${data.height}" alt="${esc(`Page ${data.page} of ${data.pages} of ${pdfViewer.name}`)}">`;
    if (pdfViewer.clause && data.highlighted) {
      status.textContent = data.message || `Clause highlighted on page ${pdfViewer.page}.`;
      status.classList.remove('is-warn');
    } else if (pdfViewer.clause) {
      status.textContent = data.message || 'No clause highlight is available on this page.';
      status.classList.add('is-warn');
    } else {
      status.textContent = `Showing page ${pdfViewer.page} of ${pdfViewer.pages}.`;
      status.classList.remove('is-warn');
    }
    stage.scrollTop = 0;
  } catch (error) {
    if (seq !== pdfViewer.seq) return;
    stage.innerHTML = `<div class="error-box">${esc(error.message || String(error))}</div>`;
    status.textContent = '';
    next.disabled = true;
  }
}

function initPdfViewer() {
  document.addEventListener('click', (event) => {
    const trigger = event.target.closest('[data-pdf-name]');
    if (!trigger) return;
    event.preventDefault();
    openPdfViewer({
      name: trigger.dataset.pdfName,
      page: Number(trigger.dataset.pdfPage) || 1,
      clause: trigger.dataset.pdfClause || '',
    });
  });
  document.addEventListener('keydown', (event) => {
    if (!pdfViewer.root || pdfViewer.root.hidden) return;
    if (event.key === 'Escape') { event.preventDefault(); closePdfViewer(); }
    else if (event.key === 'ArrowLeft') { event.preventDefault(); stepPdfPage(-1); }
    else if (event.key === 'ArrowRight') { event.preventDefault(); stepPdfPage(1); }
    else if (event.key === '+' || event.key === '=') { event.preventDefault(); stepPdfZoom(1); }
    else if (event.key === '-') { event.preventDefault(); stepPdfZoom(-1); }
  });
}

initPdfViewer();

/* ── Custom dropdown panels ───────────────────────────────── */
/* Native <select> popups are drawn by the operating system and cannot be
   styled. Keep the real <select> (focus, label, change events) but open a
   themed listbox of our own whenever it is clicked or activated. */

let openDropdown = null;

function closeSelectDropdown() {
  if (!openDropdown) return;
  openDropdown.menu.remove();
  openDropdown.select.removeAttribute('aria-expanded');
  document.removeEventListener('keydown', openDropdown.onKeydown, true);
  openDropdown = null;
}

function openSelectDropdown(select) {
  if (select.disabled) return;
  closeSelectDropdown();

  const options = [...select.options];
  if (!options.length) return;

  let activeIndex = Math.max(0, select.selectedIndex);
  const menu = document.createElement('div');
  menu.className = 'ci-select-menu';
  menu.setAttribute('role', 'listbox');

  const paint = () => {
    menu.innerHTML = options.map((option, i) => `<div class="ci-select-option${i === activeIndex ? ' is-active' : ''}${i === select.selectedIndex ? ' is-selected' : ''}" role="option" aria-selected="${i === select.selectedIndex}" data-i="${i}"><span>${esc(option.textContent)}</span><i aria-hidden="true">✓</i></div>`).join('');
    // Scroll the panel itself (never the page) to keep the active row visible.
    const active = menu.querySelector('.is-active');
    if (active) {
      const top = active.offsetTop;
      const bottom = top + active.offsetHeight;
      if (top < menu.scrollTop) menu.scrollTop = top - 6;
      else if (bottom > menu.scrollTop + menu.clientHeight) menu.scrollTop = bottom - menu.clientHeight + 6;
    }
  };

  const choose = (index) => {
    const option = options[index];
    if (!option) return;
    select.value = option.value;
    select.dispatchEvent(new Event('change', { bubbles: true }));
    closeSelectDropdown();
    select.focus({ preventScroll: true });
  };

  const onKeydown = (event) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End', 'Enter', ' ', 'Escape', 'Tab'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Escape' || event.key === 'Tab') { closeSelectDropdown(); select.focus({ preventScroll: true }); return; }
    if (event.key === 'Enter' || event.key === ' ') { choose(activeIndex); return; }
    if (event.key === 'Home') activeIndex = 0;
    else if (event.key === 'End') activeIndex = options.length - 1;
    else if (event.key === 'ArrowDown') activeIndex = Math.min(options.length - 1, activeIndex + 1);
    else activeIndex = Math.max(0, activeIndex - 1);
    paint();
  };

  menu.addEventListener('pointerdown', (event) => event.preventDefault());
  menu.addEventListener('click', (event) => {
    const row = event.target.closest('[data-i]');
    if (row) choose(Number(row.dataset.i));
  });

  document.body.appendChild(menu);
  paint();
  select.setAttribute('aria-expanded', 'true');

  // Anchor the panel to the control and re-anchor on scroll/resize instead of
  // closing it (focusing a control can scroll the page slightly).
  const position = () => {
    const rect = select.getBoundingClientRect();
    const width = Math.min(Math.max(rect.width, 168), window.innerWidth - 16);
    menu.style.minWidth = `${width}px`;
    menu.style.left = `${Math.min(Math.max(8, rect.left), window.innerWidth - width - 8)}px`;
    const below = window.innerHeight - rect.bottom - 14;
    if (menu.offsetHeight + 8 > below && rect.top > below) {
      menu.style.top = 'auto';
      menu.style.bottom = `${window.innerHeight - rect.top + 8}px`;
    } else {
      menu.style.bottom = 'auto';
      menu.style.top = `${rect.bottom + 8}px`;
    }
  };
  position();

  openDropdown = { select, menu, onKeydown, position };
  document.addEventListener('keydown', onKeydown, true);
}

function initSelectDropdowns() {
  document.addEventListener('pointerdown', (event) => {
    if (!openDropdown) return;
    if (openDropdown.menu.contains(event.target) || openDropdown.select.contains(event.target)) return;
    closeSelectDropdown();
  }, true);
  window.addEventListener('resize', () => openDropdown?.position());
  // Non-capture: page scrolling re-anchors the panel, the panel's own scrolling does not.
  window.addEventListener('scroll', () => openDropdown?.position());

  $$('select.select').forEach((select) => {
    if (select.dataset.ciSelect) return;
    select.dataset.ciSelect = 'true';
    select.addEventListener('mousedown', (event) => {
      if (select.disabled) return;
      event.preventDefault();
      select.focus({ preventScroll: true });
      // Clicking the control while its own panel is open toggles it shut.
      if (openDropdown?.select === select) { closeSelectDropdown(); return; }
      openSelectDropdown(select);
    });
    select.addEventListener('keydown', (event) => {
      // The open menu handles keys in the capture phase; don't reopen on the
      // same keystroke that just picked an option.
      if (event.defaultPrevented) return;
      if (select.disabled || openDropdown?.select === select) return;
      if (['Enter', ' ', 'ArrowDown', 'ArrowUp'].includes(event.key)) {
        event.preventDefault();
        openSelectDropdown(select);
      }
    });
  });
}

initSelectDropdowns();
