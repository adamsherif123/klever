'use strict';

// ── Config ────────────────────────────────────────────────────────────────

const API = '/api/v1';

// ── App state ─────────────────────────────────────────────────────────────

const state = {
  projectId: null,
  pendingFile: null,     // { file: File, name: string } | null  (discovery upload)
  sending: false,
  runFiles: [],          // File[] pending for the run panel
  lastRunResults: null,  // last successful run results (for CSV download)
  activeTab: 'discovery',
  outputDest: 'csv',     // 'csv' | 'sheets'
};

// ── DOM refs ──────────────────────────────────────────────────────────────

const el = {
  messages:          document.getElementById('messages'),
  input:             document.getElementById('message-input'),
  sendBtn:           document.getElementById('send-btn'),
  attachBtn:         document.getElementById('attach-btn'),
  fileInput:         document.getElementById('file-input'),
  fileChips:         document.getElementById('file-chips'),
  statusContent:     document.getElementById('status-content'),
  completionBanner:  document.getElementById('completion-banner'),
  generateSpecBtn:   document.getElementById('generate-spec-btn'),
  newProjectBtn:     document.getElementById('new-project-btn'),
  projectList:       document.getElementById('project-list'),
  // Panels
  panelDiscovery:    document.getElementById('panel-discovery'),
  panelAgent:        document.getElementById('panel-agent'),
  panelRun:          document.getElementById('panel-run'),
  agentViewContent:  document.getElementById('agent-view-content'),
  // Tab buttons
  headerTabs:        document.getElementById('header-tabs'),
  tabAgent:          document.getElementById('tab-agent'),
  tabRun:            document.getElementById('tab-run'),
  // Run panel
  runDropZone:       document.getElementById('run-drop-zone'),
  runBrowseBtn:      document.getElementById('run-browse-btn'),
  runFileInput:      document.getElementById('run-file-input'),
  runFileChips:      document.getElementById('run-file-chips'),
  runBtn:            document.getElementById('run-btn'),
  runStatusMsg:      document.getElementById('run-status-msg'),
  runResults:        document.getElementById('run-results'),
  runSummary:        document.getElementById('run-summary'),
  downloadCsvBtn:    document.getElementById('download-csv-btn'),
  runTableHead:      document.getElementById('run-table-head'),
  runTableBody:      document.getElementById('run-table-body'),
  // Output destination
  destCsvRadio:      document.getElementById('dest-csv'),
  destSheetsRadio:   document.getElementById('dest-sheets'),
  destPdfRadio:      document.getElementById('dest-pdf'),
  sheetsOptions:     document.getElementById('sheets-options'),
  sheetsSelect:      document.getElementById('sheets-select'),
  sheetsOpenLink:    document.getElementById('sheets-open-link'),
  sheetTabInput:     document.getElementById('sheet-tab-input'),
  alsoCsvCb:         document.getElementById('also-csv-cb'),
  sheetsConnectArea: document.getElementById('sheets-connect-area'),
  sheetsConnectMsg:  document.getElementById('sheets-connect-msg'),
  sheetsConnectBtn:  document.getElementById('sheets-connect-btn'),
};

// ── Utilities ─────────────────────────────────────────────────────────────

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  const div = document.createElement('div');
  div.textContent = String(str);
  return div.innerHTML;
}

// ── API helpers ───────────────────────────────────────────────────────────

async function apiPost(path, body) {
  const resp = await fetch(API + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || `HTTP ${resp.status}`);
  }
  return resp.json();
}

async function apiPatch(path, body) {
  const resp = await fetch(API + path, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || `HTTP ${resp.status}`);
  }
  return resp.json();
}

async function createProject() {
  const now = new Date();
  const name = `Project ${now.toLocaleDateString()} ${now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  return apiPost('/projects', { name });
}

async function uploadFile(projectId, file) {
  const form = new FormData();
  form.append('file', file);
  const resp = await fetch(`${API}/projects/${projectId}/upload`, {
    method: 'POST',
    body: form,
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || `Upload failed (HTTP ${resp.status})`);
  }
  return resp.json();
}

async function sendMessage(projectId, message, filePaths) {
  return apiPost(`/projects/${projectId}/messages`, {
    message,
    uploaded_files: filePaths.length ? filePaths : null,
  });
}

// ── Tab switching ─────────────────────────────────────────────────────────

function switchTab(tabName) {
  state.activeTab = tabName;

  for (const btn of el.headerTabs.querySelectorAll('.header-tab')) {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  }

  el.panelDiscovery.hidden = tabName !== 'discovery';
  el.panelAgent.hidden     = tabName !== 'agent';
  el.panelRun.hidden       = tabName !== 'run';

  if (tabName === 'run' && state.projectId) loadPastRuns();
  if (tabName === 'agent' && state.projectId) loadAgentSummary();
}

function unlockAgentTabs() {
  el.tabAgent.hidden = false;
  el.tabRun.hidden   = false;
  localStorage.setItem('klever_agent_built', '1');
}

function restoreAgentTabsIfBuilt() {
  if (localStorage.getItem('klever_agent_built') === '1') {
    el.tabAgent.hidden = false;
    el.tabRun.hidden   = false;
    switchTab('run');
  }
}

// ── Welcome screen ────────────────────────────────────────────────────────

const _EXAMPLE_STARTERS = [
  {
    icon: '📄',
    title: 'Invoice Extractor',
    desc: 'Extract fields from PDF invoices into a spreadsheet automatically',
    starter: 'We receive invoices as PDFs and someone manually types the details into a spreadsheet every week. I want an agent that reads each invoice and extracts the key fields automatically.',
  },
  {
    icon: '🎫',
    title: 'Support Ticket Classifier',
    desc: 'Read support messages and route them to the right team',
    starter: 'We get customer support messages and someone manually reads each one and decides which team to send it to. I want an agent that can classify each message and route it to the right team automatically.',
  },
  {
    icon: '📋',
    title: 'Document Summariser',
    desc: 'Turn long contracts or reports into structured summaries',
    starter: 'We receive long contracts and reports regularly and nobody has time to read them in full. I want an agent that reads each document and produces a structured summary with the key points.',
  },
];

function showWelcomeScreen() {
  el.messages.innerHTML = '';
  const screen = document.createElement('div');
  screen.className = 'welcome-screen';

  let cardsHtml = '';
  for (const ex of _EXAMPLE_STARTERS) {
    cardsHtml += `
      <button class="welcome-card" data-starter="${escapeHtml(ex.starter)}">
        <span class="welcome-card-icon">${ex.icon}</span>
        <div class="welcome-card-text">
          <div class="welcome-card-title">${escapeHtml(ex.title)}</div>
          <div class="welcome-card-desc">${escapeHtml(ex.desc)}</div>
        </div>
      </button>`;
  }

  screen.innerHTML = `
    <h1 class="welcome-heading">What would you like to automate?</h1>
    <p class="welcome-subtitle">Describe your task and Klever will build a custom AI agent for you.</p>
    <div class="welcome-cards">${cardsHtml}</div>`;

  screen.querySelectorAll('.welcome-card').forEach(card => {
    card.addEventListener('click', () => {
      el.input.value = card.dataset.starter;
      resizeInput();
      el.input.focus();
    });
  });

  el.messages.appendChild(screen);
}

// ── Chat UI ───────────────────────────────────────────────────────────────

function appendMessage(role, content, uiMeta = null) {
  const welcome = el.messages.querySelector('.welcome-screen, .welcome-msg');
  if (welcome) welcome.remove();

  const wrap = document.createElement('div');
  wrap.className = `message message-${role}`;

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.innerHTML = content
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\n/g, '<br>');
  wrap.appendChild(bubble);

  el.messages.appendChild(wrap);
  el.messages.scrollTop = el.messages.scrollHeight;
  if (role === 'assistant' && uiMeta) {
    _renderUiMeta(wrap, uiMeta.question_type, uiMeta.suggested_answers || []);
  }
  return wrap;
}

function showLoadingBubble() {
  const wrap = document.createElement('div');
  wrap.className = 'message message-assistant';
  wrap.id = 'loading-bubble';
  const bubble = document.createElement('div');
  bubble.className = 'bubble loading-bubble';
  bubble.textContent = '•••';
  wrap.appendChild(bubble);
  el.messages.appendChild(wrap);
  el.messages.scrollTop = el.messages.scrollHeight;
}

function removeLoadingBubble() {
  document.getElementById('loading-bubble')?.remove();
}

function showError(msg) {
  appendMessage('error', `⚠ ${msg}`);
}

// ── Status panel ──────────────────────────────────────────────────────────

const FIELD_LABELS = {
  'problem_summary':             'Problem description',
  'inputs (at least one)':       'Input documents / data',
  'outputs (at least one)':      'Output format',
  'decision_logic (at least one step)': 'Processing steps',
  'success_criteria (at least one)':    'Success criteria',
};
const FIELD_KEYS = Object.keys(FIELD_LABELS);

function updateStatus(missingFields, readyForSpec, depthGaps) {
  if (readyForSpec) {
    el.completionBanner.hidden = false;
    el.statusContent.innerHTML =
      '<p class="status-all-done">✓ All required fields gathered</p>';
    return;
  }

  if (depthGaps && depthGaps.length > 0) {
    el.statusContent.innerHTML =
      '<p class="status-depth">⚡ Almost complete — clarifying details</p>';
    return;
  }

  const missingSet = new Set(missingFields);
  const rows = FIELD_KEYS.map(key => {
    const done = !missingSet.has(key);
    return `<li class="field-row ${done ? 'done' : 'missing'}">
      <span class="field-check">${done ? '✓' : '○'}</span>
      <span class="field-label">${FIELD_LABELS[key]}</span>
    </li>`;
  }).join('');

  el.statusContent.innerHTML = `<ul class="field-list">${rows}</ul>`;
}

// ── Spec generation ───────────────────────────────────────────────────────

async function generateSpec() {
  el.generateSpecBtn.disabled = true;
  el.generateSpecBtn.textContent = 'Generating…';

  try {
    const result = await apiPost(`/projects/${state.projectId}/spec`, {});
    el.statusContent.innerHTML =
      `<p class="spec-label">✓ Spec generated (v${escapeHtml(result.spec_data.schema_version)})</p>` +
      `<pre class="spec-pre">${escapeHtml(JSON.stringify(result.spec_data, null, 2))}</pre>` +
      `<button class="build-agent-btn" id="build-agent-btn">Build agent →</button>`;
    document.getElementById('build-agent-btn').addEventListener('click', buildAgent);
    // Refresh sidebar — project may have been auto-named and is now "Spec ready"
    refreshSidebar();
  } catch (err) {
    showError('Spec generation failed: ' + err.message);
    el.generateSpecBtn.disabled = false;
    el.generateSpecBtn.textContent = 'Generate spec →';
  }
}

async function buildAgent() {
  const btn = document.getElementById('build-agent-btn');
  if (btn) { btn.disabled = true; btn.textContent = 'Building…'; }

  try {
    const result = await apiPost(`/projects/${state.projectId}/build`, {});
    renderAgentConfig(result);
    updateAgentPanel(result);
    unlockAgentTabs();
    // Refresh sidebar — project is now "Agent built"
    refreshSidebar();
  } catch (err) {
    showError('Build failed: ' + err.message);
    if (btn) { btn.disabled = false; btn.textContent = 'Build agent →'; }
  }
}

function renderAgentConfig(result) {
  const toolsHtml = result.tools.length > 0
    ? `<p class="agent-section-label">Tools (${result.tools.length})</p>` +
      `<pre class="spec-pre">${escapeHtml(JSON.stringify(result.tools, null, 2))}</pre>`
    : `<p class="agent-section-label">Tools — none</p>`;

  const examplesHtml = result.few_shot_examples.length > 0
    ? `<p class="agent-section-label">Few-shot examples (${result.few_shot_examples.length})</p>` +
      `<pre class="spec-pre">${escapeHtml(JSON.stringify(result.few_shot_examples, null, 2))}</pre>`
    : `<p class="agent-section-label">Few-shot examples — none</p>`;

  el.statusContent.innerHTML =
    `<p class="spec-label">✓ Agent built (${escapeHtml(result.template_id)})</p>` +
    `<p class="agent-section-label">System prompt</p>` +
    `<pre class="spec-pre">${escapeHtml(result.system_prompt)}</pre>` +
    toolsHtml +
    examplesHtml;
}

function updateAgentPanel(_result) {
  // Agent tab content is rendered on demand when the tab is opened.
  // switchTab('agent') → loadAgentSummary() handles all rendering.
}

// ── Agent summary card ────────────────────────────────────────────────────

async function loadAgentSummary() {
  if (!state.projectId) return;

  el.agentViewContent.innerHTML = '<p class="status-hint">Loading…</p>';

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/agent/summary`);
    if (resp.status === 404) {
      el.agentViewContent.innerHTML = '<p class="status-hint">Build the agent first.</p>';
      return;
    }
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    _renderAgentSummaryCard(await resp.json());
  } catch {
    el.agentViewContent.innerHTML = '<p class="status-hint">Could not load agent summary.</p>';
  }
}

function _renderAgentSummaryCard(data) {
  const TEMPLATE_LABELS = {
    extract_fill:       'Extraction',
    classify_route:     'Classification',
    summarize:          'Summary',
    multistep_workflow: 'Workflow',
  };
  const TEMPLATE_BADGE = {
    extract_fill:       'badge-spec',
    classify_route:     'badge-agent',
    summarize:          'badge-discovery',
    multistep_workflow: 'badge-agent',
  };

  const tLabel = TEMPLATE_LABELS[data.template_id] || data.template_id;
  const tBadge = TEMPLATE_BADGE[data.template_id] || 'badge-discovery';
  const builtDate = new Date(data.built_at).toLocaleDateString('en-US', {
    month: 'long', day: 'numeric', year: 'numeric',
  });

  let html = `<div class="agent-summary-card">`;

  // Header
  html += `
    <div class="asc-header">
      <div class="asc-header-top">
        <h1 class="asc-agent-name">${escapeHtml(data.agent_name)}</h1>
        <span class="status-badge ${tBadge} asc-template-badge">${escapeHtml(tLabel)}</span>
      </div>
      <p class="asc-built-date">Built on ${escapeHtml(builtDate)}</p>
    </div>
    <hr class="asc-divider">`;

  // What it does
  html += `<section class="asc-section">
    <p class="asc-section-label">What it does</p>
    <p class="asc-body">${escapeHtml(data.problem_summary)}</p>`;

  if (data.input_types.length > 0) {
    html += `<div class="asc-meta-row">
      <span class="asc-meta-label">Accepts:</span>
      <div class="file-chips asc-chips-inline" id="asc-input-type-chips"></div>
    </div>`;
  }

  if (data.output_description) {
    html += `<div class="asc-meta-row">
      <span class="asc-meta-label">Produces:</span>
      <span class="asc-output-desc">${escapeHtml(data.output_description)}</span>
    </div>`;
  }

  html += `</section><hr class="asc-divider">`;

  // How it works
  html += `<section class="asc-section">
    <p class="asc-section-label">How it works</p>`;

  if (data.decision_logic.length > 0) {
    const steps = data.decision_logic
      .map(step => `<li>${escapeHtml(step)}</li>`)
      .join('');
    html += `<ol class="asc-steps">${steps}</ol>`;
  }

  if (data.tools.length > 0) {
    const toolChips = data.tools
      .map(t => `<span class="file-chip asc-chip">${escapeHtml(t)}</span>`)
      .join('');
    html += `<div class="asc-meta-row asc-tools-row">
      <span class="asc-meta-label">Uses:</span>
      <div class="file-chips asc-chips-inline">${toolChips}</div>
    </div>`;
  }

  html += `</section>`;

  // Performance (only when there are runs)
  if (data.total_runs > 0) {
    const okPct = data.ok_rate !== null
      ? Math.round(data.ok_rate * 100) + '%'
      : '—';

    html += `<hr class="asc-divider">
    <section class="asc-section">
      <p class="asc-section-label">Performance</p>
      <div class="asc-stats">
        <div class="asc-stat-box">
          <div class="asc-stat-number">${data.total_runs}</div>
          <div class="asc-stat-label">runs</div>
        </div>
        <div class="asc-stat-box">
          <div class="asc-stat-number">${data.total_files_processed}</div>
          <div class="asc-stat-label">files processed</div>
        </div>
        <div class="asc-stat-box">
          <div class="asc-stat-number">${escapeHtml(okPct)}</div>
          <div class="asc-stat-label">success rate</div>
        </div>
      </div>`;

    if (data.last_run_at) {
      html += `<p class="asc-last-run">Last run: ${escapeHtml(_relativeTime(data.last_run_at))}</p>`;
    }

    html += `</section>`;
  }

  html += `</div>`;

  // Edit section (below the card, separated by a light divider)
  html += `
    <div class="asc-divider" style="max-width:640px;margin:20px auto 16px"></div>
    <div style="max-width:640px;margin:0 auto">
      <p class="asc-section-label">Edit agent</p>
      <div class="agent-edit-form">
        <input type="text" id="agent-edit-input" class="agent-edit-input"
               placeholder="Describe what you want to change…" />
        <button id="agent-edit-btn" class="agent-edit-btn">Apply change</button>
      </div>
      <p id="agent-edit-status" class="agent-edit-status"></p>
    </div>`;

  el.agentViewContent.innerHTML = html;

  // Render each input type as its own chip (must happen after innerHTML assignment)
  if (data.input_types.length > 0) {
    const chipsContainer = document.getElementById('asc-input-type-chips');
    for (const type of data.input_types) {
      const chip = document.createElement('span');
      chip.className = 'file-chip asc-chip';
      chip.textContent = type;
      chipsContainer.appendChild(chip);
    }
  }

  // Wire up edit button (must happen after innerHTML assignment)
  const editBtn = document.getElementById('agent-edit-btn');
  const editInput = document.getElementById('agent-edit-input');
  const editStatus = document.getElementById('agent-edit-status');

  editInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); editBtn.click(); }
  });

  editBtn.addEventListener('click', async () => {
    const desc = editInput.value.trim();
    if (!desc) return;

    editBtn.disabled = true;
    editBtn.textContent = 'Updating agent…';
    editStatus.textContent = '';
    editStatus.className = 'agent-edit-status';

    try {
      const result = await apiPost(`/projects/${state.projectId}/edit`, { change_description: desc });
      editStatus.textContent = `Agent updated — version ${result.spec_version}`;
      editStatus.className = 'agent-edit-status success';
      editInput.value = '';
      // Reload the summary card to reflect the new spec
      setTimeout(() => loadAgentSummary(), 600);
    } catch (err) {
      editStatus.textContent = `⚠ ${err.message}`;
      editStatus.className = 'agent-edit-status error';
      editBtn.disabled = false;
      editBtn.textContent = 'Apply change';
    }
  });
}

function _relativeTime(isoString) {
  const then = new Date(isoString);
  const diffMs = Date.now() - then.getTime();
  const diffMin = Math.floor(diffMs / 60000);
  const diffHr  = Math.floor(diffMin / 60);
  const diffDay = Math.floor(diffHr / 24);

  if (diffMin < 1)  return 'just now';
  if (diffMin < 60) return `${diffMin} minute${diffMin !== 1 ? 's' : ''} ago`;
  if (diffHr < 24)  return `${diffHr} hour${diffHr !== 1 ? 's' : ''} ago`;
  if (diffDay === 1) return 'yesterday';
  if (diffDay < 7)  return `${diffDay} days ago`;
  return then.toLocaleDateString('en-US', { month: 'long', day: 'numeric' });
}

// ── File attachment (discovery) ───────────────────────────────────────────

function setPendingFile(file) {
  state.pendingFile = file ? { file, name: file.name } : null;
  renderFileChips();
}

function renderFileChips() {
  el.fileChips.innerHTML = '';
  if (!state.pendingFile) return;

  const chip = document.createElement('div');
  chip.className = 'file-chip';

  const nameSpan = document.createElement('span');
  nameSpan.className = 'chip-name';
  nameSpan.title = state.pendingFile.name;
  nameSpan.textContent = state.pendingFile.name;

  const removeBtn = document.createElement('button');
  removeBtn.className = 'chip-remove';
  removeBtn.title = 'Remove file';
  removeBtn.textContent = '×';
  removeBtn.addEventListener('click', () => {
    setPendingFile(null);
    el.fileInput.value = '';
  });

  chip.appendChild(nameSpan);
  chip.appendChild(removeBtn);
  el.fileChips.appendChild(chip);
}

// ── Send flow ─────────────────────────────────────────────────────────────

// ── Suggestion button helpers ─────────────────────────────────────────────

function _expireOldSuggestions() {
  for (const div of el.messages.querySelectorAll('.suggested-answers:not(.suggestions-expired)')) {
    div.classList.add('suggestions-expired');
  }
}

function _applyMessageResult(result) {
  _expireOldSuggestions();
  appendMessage('assistant', result.reply, {
    question_type: result.question_type,
    suggested_answers: result.suggested_answers || [],
  });
  updateStatus(result.missing_fields ?? [], result.ready_for_spec, result.confidence_gaps ?? []);
}

function _renderUiMeta(wrapEl, questionType, suggestedAnswers) {
  if ((questionType === 'yes_no' || questionType === 'multiple_choice') && suggestedAnswers.length > 0) {
    const div = document.createElement('div');
    div.className = 'suggested-answers';
    for (const label of suggestedAnswers) {
      const btn = document.createElement('button');
      btn.className = 'suggestion-btn';
      btn.textContent = label;
      btn.addEventListener('click', () => {
        div.classList.add('suggestions-expired');
        _sendSuggestion(label);
      });
      div.appendChild(btn);
    }
    wrapEl.appendChild(div);
  } else if (questionType === 'file_request') {
    _renderInlineUpload(wrapEl);
  }
}

async function _sendSuggestion(label) {
  if (state.sending) return;

  state.sending = true;
  el.sendBtn.disabled = true;
  el.input.disabled = true;

  try {
    appendMessage('user', label);
    showLoadingBubble();
    const result = await sendMessage(state.projectId, label, []);
    removeLoadingBubble();
    _applyMessageResult(result);
  } catch (err) {
    removeLoadingBubble();
    showError(err.message);
  } finally {
    state.sending = false;
    el.sendBtn.disabled = false;
    el.input.disabled = false;
    el.input.focus();
  }
}

function _renderInlineUpload(wrapEl) {
  const zone = document.createElement('div');
  zone.className = 'inline-upload-zone';

  const hint = document.createElement('span');
  hint.textContent = '📎 Upload a sample file';

  const fileInput = document.createElement('input');
  fileInput.type = 'file';
  fileInput.className = 'inline-file-input';

  const uploadBtn = document.createElement('button');
  uploadBtn.className = 'inline-upload-btn';
  uploadBtn.textContent = 'Upload & continue';

  uploadBtn.addEventListener('click', async () => {
    if (!fileInput.files || fileInput.files.length === 0) return;
    if (state.sending) return;
    const file = fileInput.files[0];

    state.sending = true;
    el.sendBtn.disabled = true;
    el.input.disabled = true;
    uploadBtn.disabled = true;
    uploadBtn.textContent = 'Uploading…';

    try {
      const { path } = await uploadFile(state.projectId, file);
      zone.hidden = true;
      const msgText = `I've uploaded a sample file: ${file.name}`;
      appendMessage('user', msgText);
      showLoadingBubble();
      const result = await sendMessage(state.projectId, msgText, [path]);
      removeLoadingBubble();
      _applyMessageResult(result);
    } catch (err) {
      uploadBtn.disabled = false;
      uploadBtn.textContent = 'Upload & continue';
      showError(err.message);
    } finally {
      state.sending = false;
      el.sendBtn.disabled = false;
      el.input.disabled = false;
      el.input.focus();
    }
  });

  zone.appendChild(hint);
  zone.appendChild(fileInput);
  zone.appendChild(uploadBtn);
  wrapEl.appendChild(zone);
}

async function handleSend() {
  const text = el.input.value.trim();
  if (!text || state.sending) return;

  state.sending = true;
  el.sendBtn.disabled = true;
  el.input.disabled = true;

  try {
    let filePaths = [];
    if (state.pendingFile) {
      const { path } = await uploadFile(state.projectId, state.pendingFile.file);
      filePaths = [path];
      setPendingFile(null);
    }

    appendMessage('user', text);
    el.input.value = '';
    resizeInput();

    showLoadingBubble();

    const result = await sendMessage(state.projectId, text, filePaths);
    removeLoadingBubble();

    _applyMessageResult(result);

  } catch (err) {
    removeLoadingBubble();
    showError(err.message);
  } finally {
    state.sending = false;
    el.sendBtn.disabled = false;
    el.input.disabled = false;
    el.input.focus();
  }
}

// ── Run panel ─────────────────────────────────────────────────────────────

function setRunFiles(files) {
  state.runFiles = Array.from(files);
  renderRunFileChips();
  el.runBtn.disabled = state.runFiles.length === 0;
}

function renderRunFileChips() {
  el.runFileChips.innerHTML = '';
  for (const file of state.runFiles) {
    const chip = document.createElement('div');
    chip.className = 'file-chip';

    const nameSpan = document.createElement('span');
    nameSpan.className = 'chip-name';
    nameSpan.title = file.name;
    nameSpan.textContent = file.name;

    chip.appendChild(nameSpan);
    el.runFileChips.appendChild(chip);
  }
}

// ── Progress bar helpers ──────────────────────────────────────────────────

function _showProgressBar(total) {
  let wrap = document.getElementById('run-progress-wrap');
  if (!wrap) {
    wrap = document.createElement('div');
    wrap.id = 'run-progress-wrap';
    wrap.className = 'run-progress-wrap';
    wrap.innerHTML =
      '<div class="run-progress-bar">' +
        '<div class="run-progress-fill" id="run-progress-fill"></div>' +
      '</div>';
    el.runResults.insertAdjacentElement('beforebegin', wrap);
  }
  wrap.hidden = false;
  _updateProgressBar(0, total);
}

function _hideProgressBar() {
  const wrap = document.getElementById('run-progress-wrap');
  if (wrap) wrap.hidden = true;
}

function _updateProgressBar(done, total) {
  const fill = document.getElementById('run-progress-fill');
  if (!fill) return;
  fill.style.width = (total > 0 ? Math.round((done / total) * 100) : 0) + '%';
}

// ── Streaming table helpers ───────────────────────────────────────────────

function _renderTableHeader(fieldKeys) {
  const headRow = document.createElement('tr');

  const mkTh = (label, meta) => {
    const th = document.createElement('th');
    th.textContent = label;
    if (meta) th.classList.add('th-metadata');
    return th;
  };

  headRow.appendChild(mkTh('Filename'));
  for (const key of fieldKeys) {
    headRow.appendChild(mkTh(toDisplayName(key), key.startsWith('_')));
  }
  headRow.appendChild(mkTh('Review Flag'));

  el.runTableHead.innerHTML = '';
  el.runTableHead.appendChild(headRow);
}

// ── Cell rendering helpers ────────────────────────────────────────────────

function _looksLikeCsv(str) {
  if (!str.includes('\n') || !str.includes(',')) return false;
  const firstLine = str.slice(0, str.indexOf('\n'));
  return (firstLine.match(/,/g) || []).length >= 2;
}

function _renderStepsCell(td, val) {
  td.classList.add('cell-rich');
  if (!Array.isArray(val) || val.length === 0) {
    const note = document.createElement('span');
    note.className = 'cell-empty-italic';
    note.textContent = 'No steps recorded';
    td.appendChild(note);
    return;
  }

  const count = val.length;
  const wrapper = document.createElement('div');
  wrapper.className = 'steps-cell';

  const badge = document.createElement('span');
  badge.className = 'pill pill-gray';
  badge.textContent = `${count} step${count !== 1 ? 's' : ''}`;

  const toggle = document.createElement('button');
  toggle.className = 'btn-link';
  toggle.textContent = ' ▼ View steps';

  const panel = document.createElement('div');
  panel.className = 'steps-panel';
  panel.hidden = true;

  for (const step of val) {
    const stepDiv = document.createElement('div');
    const result = String(step.result || '');
    stepDiv.className = 'step-item' + (result.includes('INCOMPLETE') ? ' step-incomplete' : '');

    const desc = String(step.description || '');
    const heading = document.createElement('div');
    heading.className = 'step-heading';
    heading.textContent = `Step ${step.step} — ${desc.length > 60 ? desc.slice(0, 60) + '…' : desc}`;

    const resultEl = document.createElement('div');
    resultEl.className = 'step-result';
    resultEl.textContent = `Result: ${result.length > 120 ? result.slice(0, 120) + '…' : result}`;

    stepDiv.appendChild(heading);
    stepDiv.appendChild(resultEl);
    panel.appendChild(stepDiv);
  }

  toggle.addEventListener('click', () => {
    panel.hidden = !panel.hidden;
    toggle.textContent = panel.hidden ? ' ▼ View steps' : ' ▲ Hide steps';
  });

  wrapper.appendChild(badge);
  wrapper.appendChild(toggle);
  wrapper.appendChild(panel);
  td.appendChild(wrapper);
}

function _renderNotesCell(td, val) {
  const str = String(val);
  td.classList.add('cell-rich');

  const span = document.createElement('span');
  span.className = 'cell-notes';

  if (str.length <= 100) {
    span.textContent = str;
    td.appendChild(span);
    return;
  }

  const textNode = document.createTextNode('');
  let expanded = false;
  const more = document.createElement('button');
  more.className = 'btn-link';

  const update = () => {
    textNode.textContent = (expanded ? str : str.slice(0, 100) + '…') + ' ';
    more.textContent = expanded ? 'less' : 'more';
  };
  update();

  more.addEventListener('click', () => { expanded = !expanded; update(); });
  span.appendChild(textNode);
  span.appendChild(more);
  td.appendChild(span);
}

function _renderLongText(td, val, columnName) {
  td.appendChild(document.createTextNode(val.slice(0, 80) + '… '));
  const btn = document.createElement('button');
  btn.className = 'btn-link';
  btn.textContent = 'View';
  btn.addEventListener('click', () => _showModal(columnName, val));
  td.appendChild(btn);
}

function _showModal(title, content) {
  let overlay = document.getElementById('text-modal-overlay');
  if (!overlay) {
    overlay = document.createElement('div');
    overlay.id = 'text-modal-overlay';
    overlay.className = 'modal-overlay';
    overlay.innerHTML =
      '<div class="modal-card" id="text-modal-card">' +
        '<div class="modal-header">' +
          '<span class="modal-title" id="modal-title"></span>' +
          '<button class="modal-close" id="modal-close">×</button>' +
        '</div>' +
        '<pre class="modal-content" id="modal-content"></pre>' +
      '</div>';
    document.body.appendChild(overlay);
    document.getElementById('modal-close').addEventListener('click', _hideModal);
    overlay.addEventListener('click', e => { if (e.target === overlay) _hideModal(); });
  }
  document.getElementById('modal-title').textContent = title;
  document.getElementById('modal-content').textContent = content;
  overlay.style.display = 'flex';
}

function _hideModal() {
  const overlay = document.getElementById('text-modal-overlay');
  if (overlay) overlay.style.display = 'none';
}

function _createResultRow(r, fieldKeys) {
  const tr = document.createElement('tr');

  const tdFile = document.createElement('td');
  tdFile.textContent = r.filename;
  tr.appendChild(tdFile);

  for (const key of fieldKeys) {
    const td = document.createElement('td');
    const val = r.extracted_fields?.[key];

    if (val === null || val === undefined) {
      // RULE 7: gray dash for missing values
      const dash = document.createElement('span');
      dash.className = 'cell-empty';
      dash.textContent = '—';
      td.appendChild(dash);

    } else if (key === '_steps') {
      // RULE 2: step count badge + expandable panel
      _renderStepsCell(td, val);

    } else if (key === '_workflow_complete') {
      // RULE 3: workflow status pill
      td.innerHTML = val
        ? '<span class="pill pill-green">✓ Complete</span>'
        : '<span class="pill pill-amber">✗ Incomplete</span>';

    } else if (key === '_notes' || key === '_extraction_notes') {
      // RULE 4: truncated italic notes
      _renderNotesCell(td, val);

    } else if (typeof val === 'boolean') {
      // RULE 1: generic boolean pill
      td.innerHTML = val
        ? '<span class="pill pill-green">✓ Complete</span>'
        : '<span class="pill pill-amber">✗ Incomplete</span>';

    } else if (typeof val === 'number') {
      // RULE 1: plain number
      td.textContent = String(val);

    } else if (Array.isArray(val)) {
      td.textContent = `[${val.length} item${val.length !== 1 ? 's' : ''}]`;

    } else if (typeof val === 'string') {
      if (_looksLikeCsv(val)) {
        // RULE 5: CSV string fallback
        const note = document.createElement('span');
        note.className = 'cell-csv-note';
        note.textContent = 'CSV data — download for full content';
        td.appendChild(note);
      } else if (val.length > 80) {
        // RULE 1: long string — truncated preview + View button
        _renderLongText(td, val, toDisplayName(key));
      } else {
        // RULE 1: short string — plain text
        td.textContent = val;
      }

    } else {
      td.textContent = String(val);
    }

    tr.appendChild(td);
  }

  const tdFlag = document.createElement('td');
  tdFlag.textContent = r.review_flag;
  tdFlag.className = flagClass(r.review_flag);
  tr.appendChild(tdFlag);

  return tr;
}

// ── Google Sheets output ──────────────────────────────────────────────────

function initOutputSelector() {
  el.destCsvRadio.addEventListener('change', () => {
    state.outputDest = 'csv';
    el.sheetsOptions.hidden = true;
  });

  el.destSheetsRadio.addEventListener('change', () => {
    state.outputDest = 'sheets';
    el.sheetsOptions.hidden = false;
    _loadSheetsList();
  });

  el.destPdfRadio?.addEventListener('change', () => {
    state.outputDest = 'pdf';
    el.sheetsOptions.hidden = true;
  });

  el.sheetsSelect.addEventListener('change', () => {
    const id = el.sheetsSelect.value;
    if (id) {
      el.sheetsOpenLink.href = `https://docs.google.com/spreadsheets/d/${id}`;
      el.sheetsOpenLink.hidden = false;
    } else {
      el.sheetsOpenLink.hidden = true;
    }
  });

  el.sheetsConnectBtn.addEventListener('click', _connectGoogleSheets);
}

async function _loadSheetsList() {
  el.sheetsSelect.innerHTML = '<option value="">Loading…</option>';
  el.sheetsOpenLink.hidden = true;
  el.sheetsConnectArea.hidden = true;

  try {
    const resp = await fetch(`${API}/sheets/list`);
    if (resp.status === 503) {
      el.sheetsSelect.innerHTML = '<option value="">Not connected</option>';
      el.sheetsConnectMsg.textContent = 'Google Sheets is not connected.';
      el.sheetsConnectArea.hidden = false;
      return;
    }
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const sheets = await resp.json();
    if (sheets.length === 0) {
      el.sheetsSelect.innerHTML = '<option value="">No sheets found in your Drive</option>';
    } else {
      el.sheetsSelect.innerHTML =
        '<option value="">Select a sheet…</option>' +
        sheets.map(s => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)}</option>`).join('');
    }
  } catch (err) {
    el.sheetsSelect.innerHTML = '<option value="">Error loading sheets</option>';
    el.sheetsConnectMsg.textContent = `Could not reach sheets API: ${err.message}`;
    el.sheetsConnectArea.hidden = false;
  }
}

function _connectGoogleSheets() {
  const btn = el.sheetsConnectBtn;
  btn.disabled = true;
  btn.textContent = 'Opening Google sign-in…';

  const popup = window.open(
    '/api/v1/sheets/auth',
    'sheets_auth',
    'width=520,height=640,left=200,top=100'
  );

  if (!popup) {
    btn.disabled = false;
    btn.textContent = 'Connect Google Sheets';
    el.sheetsConnectMsg.textContent = '⚠ Popup was blocked — allow popups for this site and try again.';
    return;
  }

  let attempts = 0;
  const MAX_ATTEMPTS = 120; // 120 × 1500ms = 3 minutes

  const _poll = setInterval(async () => {
    attempts++;

    // User manually closed the popup before completing auth
    if (popup.closed && btn.textContent !== 'Connected!') {
      clearInterval(_poll);
      btn.disabled = false;
      btn.textContent = 'Connect Google Sheets';
      el.sheetsConnectMsg.textContent = 'Sign-in was cancelled. Try again.';
      return;
    }

    // Timeout
    if (attempts >= MAX_ATTEMPTS) {
      clearInterval(_poll);
      try { popup.close(); } catch (_) {}
      btn.disabled = false;
      btn.textContent = 'Connect Google Sheets';
      el.sheetsConnectMsg.textContent = '⚠ Timed out waiting for authorisation. Try again.';
      return;
    }

    try {
      const resp = await fetch(`${API}/sheets/status`);
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.connected) {
        clearInterval(_poll);
        try { popup.close(); } catch (_) {}
        btn.textContent = 'Connected!';
        el.sheetsConnectArea.hidden = true;
        _loadSheetsList();
      }
    } catch (_) {
      // Network hiccup — keep polling
    }
  }, 1500);
}

async function runAgentToSheets() {
  const spreadsheetId = el.sheetsSelect.value;
  if (!spreadsheetId) {
    el.runStatusMsg.textContent = '⚠ Select a Google Sheet first.';
    return;
  }
  const sheetName = el.sheetTabInput.value.trim() || 'Sheet1';
  const alsoCsv = el.alsoCsvCb.checked;

  el.runBtn.disabled = true;
  el.runStatusMsg.textContent = 'Writing to Google Sheets…';
  el.runResults.hidden = false;
  el.runSummary.textContent = '';
  el.downloadCsvBtn.hidden = true;
  el.runTableHead.innerHTML = '';
  el.runTableBody.innerHTML = '';
  document.getElementById('sheets-result')?.remove();

  const form = new FormData();
  for (const file of state.runFiles) form.append('files', file);
  form.append('spreadsheet_id', spreadsheetId);
  form.append('sheet_name', sheetName);
  form.append('also_download_csv', alsoCsv ? 'true' : 'false');

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/run/sheets`, {
      method: 'POST',
      body: form,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }
    const data = await resp.json();

    const selectedOpt = el.sheetsSelect.options[el.sheetsSelect.selectedIndex];
    const displayName = selectedOpt ? selectedOpt.text : 'Google Sheet';

    const resultDiv = document.createElement('div');
    resultDiv.id = 'sheets-result';
    resultDiv.className = 'sheets-result';
    resultDiv.innerHTML = `
      <div class="sheets-result-summary">
        <span class="sheets-result-count">${data.rows_written} row${data.rows_written !== 1 ? 's' : ''} written</span>
        <span class="sheets-result-detail">${data.ok_count} OK · ${data.review_count} review · ${data.error_count} error</span>
      </div>
      <a class="sheets-result-link" href="${escapeHtml(data.spreadsheet_url)}" target="_blank" rel="noopener">
        Open Google Sheet ↗
      </a>`;
    el.runResults.prepend(resultDiv);

    el.runSummary.textContent =
      `Written to ${escapeHtml(displayName)} / ${escapeHtml(data.sheet_name)}`;
    el.runStatusMsg.textContent = '';

    if (alsoCsv) await downloadCsv();
    loadPastRuns();
  } catch (err) {
    el.runStatusMsg.textContent = `⚠ ${err.message}`;
  } finally {
    el.runBtn.disabled = false;
  }
}

// ── Run agent (streaming) ─────────────────────────────────────────────────

let _runController = null;

async function runAgent() {
  if (state.runFiles.length === 0) return;

  const total = state.runFiles.length;
  _runController = new AbortController();

  // Prepare UI
  el.runBtn.disabled = true;
  el.runStatusMsg.textContent = '';
  el.runResults.hidden = false;
  el.runTableHead.innerHTML = '';
  el.runTableBody.innerHTML = '';
  el.runSummary.textContent = '';
  el.downloadCsvBtn.hidden = true;

  _showProgressBar(total);

  // Create cancel button (once) and show it
  let cancelBtn = document.getElementById('cancel-run-btn');
  if (!cancelBtn) {
    cancelBtn = document.createElement('button');
    cancelBtn.id = 'cancel-run-btn';
    cancelBtn.className = 'cancel-run-btn';
    cancelBtn.textContent = 'Cancel';
    el.runBtn.insertAdjacentElement('afterend', cancelBtn);
  }
  cancelBtn.hidden = false;
  cancelBtn.disabled = false;
  cancelBtn.onclick = () => {
    _runController?.abort();
    el.runStatusMsg.textContent = 'Cancelling…';
    cancelBtn.disabled = true;
  };

  const form = new FormData();
  for (const file of state.runFiles) form.append('files', file);

  // Track columns and accumulated results for dynamic schema expansion
  const fieldKeys = [];
  const seenKeys = new Set();
  const allResults = [];
  let processed = 0;

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/run/stream`, {
      method: 'POST',
      body: form,
      signal: _runController.signal,
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop(); // keep the last incomplete fragment

      for (const part of parts) {
        const trimmed = part.trim();
        if (!trimmed.startsWith('data: ')) continue;
        let data;
        try { data = JSON.parse(trimmed.slice(6)); } catch { continue; }

        if (data.event === 'done') {
          _updateProgressBar(total, total);
          el.runSummary.textContent =
            `${data.total} file${data.total !== 1 ? 's' : ''} — ` +
            `${data.ok} OK, ${data.review} review, ${data.error} error`;
          el.downloadCsvBtn.hidden = false;
          el.runStatusMsg.textContent = '';

        } else if (data.event === 'error') {
          el.runStatusMsg.textContent = `⚠ ${data.message}`;

        } else {
          // FileResult event
          processed++;
          _updateProgressBar(processed, total);
          el.runStatusMsg.textContent = `${processed} / ${total} processed`;
          allResults.push(data);

          // Discover new field keys from this result
          let newKeys = false;
          for (const k of Object.keys(data.extracted_fields || {})) {
            if (k !== '_extraction_notes' && k.toLowerCase() !== 'filename' && !seenKeys.has(k)) {
              fieldKeys.push(k);
              seenKeys.add(k);
              newKeys = true;
            }
          }

          if (newKeys) {
            // Re-render header and rebuild all rows with the expanded column set
            _renderTableHeader(fieldKeys);
            el.runTableBody.innerHTML = '';
            for (const r of allResults) {
              el.runTableBody.appendChild(_createResultRow(r, fieldKeys));
            }
          } else {
            el.runTableBody.appendChild(_createResultRow(data, fieldKeys));
          }
        }
      }
    }

    state.lastRunResults = allResults;
  } catch (err) {
    if (err.name === 'AbortError') {
      el.runStatusMsg.textContent = 'Run cancelled.';
    } else {
      el.runStatusMsg.textContent = `⚠ ${err.message}`;
    }
  } finally {
    el.runBtn.disabled = false;
    if (cancelBtn) { cancelBtn.hidden = true; cancelBtn.disabled = false; }
    _runController = null;
    _hideProgressBar();
    loadPastRuns();
  }
}

function toDisplayName(key) {
  const stripped = key.replace(/^_+/, '');
  return (stripped
    .replace(/_/g, ' ')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/\b\w/g, c => c.toUpperCase())
    .trim()) || key;
}

function flagClass(flag) {
  if (flag === 'OK') return 'flag-ok';
  if (flag.startsWith('REVIEW')) return 'flag-review';
  return 'flag-error';
}

async function downloadCsv() {
  const form = new FormData();
  for (const file of state.runFiles) form.append('files', file);

  el.downloadCsvBtn.disabled = true;
  el.downloadCsvBtn.innerHTML = '<span class="btn-spinner"></span>Generating CSV…';

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/run/csv`, {
      method: 'POST',
      body: form,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'klever_results.csv';
    a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    const span = document.createElement('span');
    span.className = 'csv-error-msg';
    span.textContent = '⚠ CSV generation failed — try again';
    el.downloadCsvBtn.insertAdjacentElement('afterend', span);
    setTimeout(() => span.remove(), 4000);
  } finally {
    el.downloadCsvBtn.disabled = false;
    el.downloadCsvBtn.textContent = 'Download CSV';
  }
}

async function runAgentPdf() {
  if (state.runFiles.length === 0) return;

  el.runBtn.disabled = true;
  el.runStatusMsg.textContent = 'Generating PDF report…';
  el.downloadCsvBtn.hidden = true;

  const form = new FormData();
  for (const file of state.runFiles) form.append('files', file);

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/run/pdf`, {
      method: 'POST',
      body: form,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'klever_results.pdf';
    a.click();
    URL.revokeObjectURL(url);
    el.runStatusMsg.textContent = '';
    loadPastRuns();
  } catch (err) {
    el.runStatusMsg.textContent = `⚠ ${err.message}`;
  } finally {
    el.runBtn.disabled = false;
  }
}

// ── Past runs ─────────────────────────────────────────────────────────────

async function loadPastRuns() {
  if (!state.projectId) return;
  const section = document.getElementById('past-runs-section');
  const list = document.getElementById('past-runs-list');
  if (!section || !list) return;

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/runs`);
    if (!resp.ok) return;
    const runs = await resp.json();
    _renderPastRuns(runs, list);
    section.hidden = false;
  } catch {
    // Non-fatal; past runs section stays hidden
  }
}

function _renderPastRuns(runs, list) {
  list.innerHTML = '';

  if (runs.length === 0) {
    const p = document.createElement('p');
    p.className = 'past-runs-empty';
    p.textContent = 'No previous runs yet.';
    list.appendChild(p);
    return;
  }

  for (const run of runs) {
    const item = document.createElement('div');
    item.className = 'past-run-item';

    const meta = document.createElement('div');
    meta.className = 'past-run-meta';

    const timeEl = document.createElement('span');
    timeEl.className = 'past-run-time';
    timeEl.textContent = new Date(run.created_at).toLocaleString();

    const summary = document.createElement('span');
    summary.className = 'past-run-summary';
    summary.textContent =
      `${run.file_count} file${run.file_count !== 1 ? 's' : ''} — ` +
      `${run.ok_count} OK, ${run.review_count} review, ${run.error_count} error`;

    const duration = document.createElement('span');
    duration.className = 'past-run-duration';
    duration.textContent = `took ${run.duration_seconds}s`;

    meta.appendChild(timeEl);
    meta.appendChild(summary);
    meta.appendChild(duration);

    const csvBtn = document.createElement('button');
    csvBtn.className = 'download-csv-btn';
    csvBtn.textContent = 'Download CSV';
    csvBtn.addEventListener('click', () => _downloadPastRunCsv(run.id, csvBtn));

    const pdfBtn = document.createElement('button');
    pdfBtn.className = 'download-csv-btn';
    pdfBtn.textContent = 'PDF';
    pdfBtn.addEventListener('click', () => _downloadPastRunPdf(run.id, pdfBtn));

    item.appendChild(meta);
    item.appendChild(csvBtn);
    item.appendChild(pdfBtn);
    list.appendChild(item);
  }
}

async function _downloadPastRunCsv(runId, btn) {
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-spinner"></span>Generating…';

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/runs/${runId}/csv`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `klever_run_${runId.slice(0, 8)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  } catch {
    const span = document.createElement('span');
    span.className = 'csv-error-msg';
    span.textContent = '⚠ Failed — try again';
    btn.insertAdjacentElement('afterend', span);
    setTimeout(() => span.remove(), 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Download CSV';
  }
}

async function _downloadPastRunPdf(runId, btn) {
  btn.disabled = true;
  btn.innerHTML = '<span class="btn-spinner"></span>Generating…';

  try {
    const resp = await fetch(`${API}/projects/${state.projectId}/runs/${runId}/pdf`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `klever_run_${runId.slice(0, 8)}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  } catch {
    const span = document.createElement('span');
    span.className = 'csv-error-msg';
    span.textContent = '⚠ Failed — try again';
    btn.insertAdjacentElement('afterend', span);
    setTimeout(() => span.remove(), 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = 'PDF';
  }
}

// ── Left sidebar ──────────────────────────────────────────────────────────

async function fetchProjects() {
  const resp = await fetch(`${API}/projects`);
  if (!resp.ok) return [];
  return resp.json();
}

function badgeClass(status) {
  if (status === 'Agent built') return 'badge-agent';
  if (status === 'Spec ready') return 'badge-spec';
  return 'badge-discovery';
}

function createProjectItem(project) {
  const item = document.createElement('div');
  item.className = 'project-item' + (project.id === state.projectId ? ' active' : '');
  item.dataset.projectId = project.id;

  // Name row (name + pencil edit button + delete button)
  const nameRow = document.createElement('div');
  nameRow.className = 'project-item-name-row';

  const nameSpan = document.createElement('span');
  nameSpan.className = 'project-item-name';
  nameSpan.textContent = project.name;

  const editBtn = document.createElement('button');
  editBtn.className = 'project-edit-btn';
  editBtn.title = 'Rename project';
  editBtn.textContent = '✏';
  editBtn.addEventListener('click', e => {
    e.stopPropagation();
    startInlineEdit(nameRow, nameSpan, editBtn, project.id);
  });

  const deleteBtn = document.createElement('button');
  deleteBtn.className = 'project-delete-btn';
  deleteBtn.title = 'Delete project';
  deleteBtn.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/></svg>';
  deleteBtn.addEventListener('click', e => {
    e.stopPropagation();
    startInlineDelete(item, project.id);
  });

  nameRow.appendChild(nameSpan);
  nameRow.appendChild(editBtn);
  nameRow.appendChild(deleteBtn);

  // Status badge
  const badge = document.createElement('span');
  badge.className = `status-badge ${badgeClass(project.status)}`;
  badge.textContent = project.status;

  item.appendChild(nameRow);
  item.appendChild(badge);
  item.addEventListener('click', () => switchToProject(project.id));

  return item;
}

function startInlineDelete(item, projectId) {
  // Save original contents so we can restore on cancel
  const original = item.innerHTML;
  const wasActive = item.classList.contains('active');

  item.innerHTML = '';

  const row = document.createElement('div');
  row.className = 'project-delete-confirm-row';

  const label = document.createElement('span');
  label.className = 'project-delete-confirm-label';
  label.textContent = 'Delete this project?';

  const confirmBtn = document.createElement('button');
  confirmBtn.className = 'project-delete-confirm-btn';
  confirmBtn.textContent = 'Yes, delete';

  const cancelBtn = document.createElement('button');
  cancelBtn.className = 'project-delete-cancel-btn';
  cancelBtn.textContent = 'Cancel';

  row.appendChild(label);
  row.appendChild(confirmBtn);
  row.appendChild(cancelBtn);
  item.appendChild(row);

  cancelBtn.addEventListener('click', e => {
    e.stopPropagation();
    item.innerHTML = original;
    // Re-attach click listener lost when innerHTML was replaced
    item.addEventListener('click', () => switchToProject(projectId));
  });

  confirmBtn.addEventListener('click', async e => {
    e.stopPropagation();
    try {
      const resp = await fetch(`${API}/projects/${projectId}`, { method: 'DELETE' });
      if (!resp.ok) { throw new Error('Delete failed'); }
    } catch {
      item.innerHTML = original;
      item.addEventListener('click', () => switchToProject(projectId));
      return;
    }

    item.remove();

    // If the deleted project was active, switch to the next available one or show welcome
    if (wasActive) {
      const remaining = el.projectList.querySelectorAll('.project-item');
      if (remaining.length > 0) {
        const nextId = remaining[0].dataset.projectId;
        switchToProject(nextId);
      } else {
        state.projectId = null;
        localStorage.removeItem('lastProjectId');
        resetUI();
        el.projectList.innerHTML = '<p class="sidebar-hint">No projects yet.</p>';
      }
    }
  });
}

function renderSidebar(projects) {
  el.projectList.innerHTML = '';
  if (projects.length === 0) {
    el.projectList.innerHTML = '<p class="sidebar-hint">No projects yet.</p>';
    return;
  }
  for (const p of projects) {
    el.projectList.appendChild(createProjectItem(p));
  }
}

async function refreshSidebar() {
  try {
    const projects = await fetchProjects();
    renderSidebar(projects);
  } catch {
    // Sidebar refresh failing is non-fatal
  }
}

function startInlineEdit(nameRow, nameSpan, editBtn, projectId) {
  const currentName = nameSpan.textContent;

  const input = document.createElement('input');
  input.type = 'text';
  input.value = currentName;
  input.className = 'project-name-input';

  nameSpan.replaceWith(input);
  editBtn.style.display = 'none';
  input.focus();
  input.select();

  let saved = false;

  async function save() {
    if (saved) return;
    saved = true;
    const newName = input.value.trim() || currentName;
    try {
      await apiPatch(`/projects/${projectId}`, { name: newName });
    } catch {
      // Silently fall back; sidebar refresh will restore state
    }
    await refreshSidebar();
  }

  input.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); save(); }
    if (e.key === 'Escape') { saved = true; refreshSidebar(); }
  });
  input.addEventListener('blur', save);
}

// ── Project switching ─────────────────────────────────────────────────────

function resetUI() {
  state.pendingFile = null;
  state.sending = false;
  state.runFiles = [];
  state.lastRunResults = null;

  showWelcomeScreen();
  el.fileChips.innerHTML = '';
  el.completionBanner.hidden = true;
  el.generateSpecBtn.disabled = false;
  el.generateSpecBtn.textContent = 'Generate spec →';
  el.statusContent.innerHTML = '<p class="status-hint">Send your first message to begin.</p>';
  el.agentViewContent.innerHTML = '<p class="status-hint">Build the agent first.</p>';
  el.runResults.hidden = true;
  el.runFileChips.innerHTML = '';
  el.runStatusMsg.textContent = '';
  el.tabAgent.hidden = true;
  el.tabRun.hidden = true;
  // Reset output destination to CSV
  state.outputDest = 'csv';
  el.destCsvRadio.checked = true;
  el.sheetsOptions.hidden = true;
  document.getElementById('sheets-result')?.remove();

  const pastSection = document.getElementById('past-runs-section');
  if (pastSection) pastSection.hidden = true;
  const pastList = document.getElementById('past-runs-list');
  if (pastList) pastList.innerHTML = '';

  switchTab('discovery');
}

async function loadAndRenderProject(projectId) {
  const data = await loadProjectState(projectId);
  if (data) {
    renderLoadedState(data);
  }
  // Check whether an agent has been built for this project
  try {
    const agentResp = await fetch(`${API}/projects/${projectId}/agent`);
    if (agentResp.ok) {
      const agentData = await agentResp.json();
      renderAgentConfig(agentData);
      updateAgentPanel(agentData);
      unlockAgentTabs();
    }
  } catch {
    // No agent yet — that's fine
  }
  loadPastRuns();
}

async function switchToProject(projectId) {
  if (projectId === state.projectId) return;

  localStorage.setItem('klever_project_id', projectId);
  localStorage.removeItem('klever_agent_built');

  resetUI();
  state.projectId = projectId;

  try {
    await loadAndRenderProject(projectId);
  } catch (err) {
    showError('Failed to load project: ' + err.message);
  }

  refreshSidebar(); // Update active highlight
}

// ── Project management ────────────────────────────────────────────────────

async function loadProjectState(projectId) {
  const resp = await fetch(`${API}/projects/${projectId}/state`);
  if (resp.status === 404) return null;
  if (!resp.ok) throw new Error(`Failed to load session: HTTP ${resp.status}`);
  return resp.json();
}

function renderLoadedState(data) {
  if (data.messages.length === 0) return;
  for (const msg of data.messages) {
    appendMessage(msg.role === 'user' ? 'user' : 'assistant', msg.content);
  }
  updateStatus(data.missing_fields, data.ready_for_spec, []);
}

async function initProject() {
  const saved = localStorage.getItem('klever_project_id');
  if (saved) {
    const data = await loadProjectState(saved);
    if (data !== null) {
      state.projectId = saved;
      renderLoadedState(data);
      restoreAgentTabsIfBuilt();
      return;
    }
    console.log('[Klever] Saved project not found on server; creating a new one.');
    localStorage.removeItem('klever_project_id');
    localStorage.removeItem('klever_agent_built');
  }
  console.log('[Klever] Creating new project.');
  const proj = await createProject();
  state.projectId = proj.id;
  localStorage.setItem('klever_project_id', proj.id);
}

async function startNewProject() {
  const confirmed = confirm('Start a new project? The current conversation will be cleared from this view (it stays in the database).');
  if (!confirmed) return;

  localStorage.removeItem('klever_project_id');
  localStorage.removeItem('klever_agent_built');

  resetUI();

  try {
    const proj = await createProject();
    state.projectId = proj.id;
    localStorage.setItem('klever_project_id', proj.id);
    el.input.focus();
    refreshSidebar();
  } catch (err) {
    showError('Failed to create project: ' + err.message);
  }
}

// ── Drag-and-drop for run panel ───────────────────────────────────────────

function initRunDropZone() {
  const zone = el.runDropZone;

  zone.addEventListener('dragover', e => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) setRunFiles(e.dataTransfer.files);
  });

  el.runBrowseBtn.addEventListener('click', () => el.runFileInput.click());
  el.runFileInput.addEventListener('change', () => {
    if (el.runFileInput.files.length) setRunFiles(el.runFileInput.files);
  });
}

// ── Textarea auto-resize ──────────────────────────────────────────────────

function resizeInput() {
  el.input.style.height = 'auto';
  el.input.style.height = Math.min(el.input.scrollHeight, 160) + 'px';
}

// ── Bootstrap ─────────────────────────────────────────────────────────────

async function main() {
  showWelcomeScreen();

  el.sendBtn.addEventListener('click', handleSend);
  el.input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });
  el.input.addEventListener('input', resizeInput);

  el.attachBtn.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', () => {
    const file = el.fileInput.files[0];
    if (file) setPendingFile(file);
  });

  el.generateSpecBtn.addEventListener('click', generateSpec);

  el.headerTabs.addEventListener('click', e => {
    const btn = e.target.closest('.header-tab');
    if (btn && btn.dataset.tab) switchTab(btn.dataset.tab);
  });

  el.newProjectBtn.addEventListener('click', startNewProject);

  initRunDropZone();
  initOutputSelector();
  el.runBtn.addEventListener('click', () => {
    if (state.outputDest === 'sheets') {
      runAgentToSheets();
    } else if (state.outputDest === 'pdf') {
      runAgentPdf();
    } else {
      runAgent();
    }
  });
  el.downloadCsvBtn.addEventListener('click', downloadCsv);

  // Load sidebar first, then init the active project
  try {
    const [, projects] = await Promise.all([
      initProject(),
      fetchProjects(),
    ]);
    renderSidebar(projects);
  } catch (err) {
    showError('Could not connect to server: ' + err.message);
    refreshSidebar(); // Try sidebar separately even if initProject failed
  }
}

main();
