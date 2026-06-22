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

// ── Chat UI ───────────────────────────────────────────────────────────────

function appendMessage(role, content) {
  const welcome = el.messages.querySelector('.welcome-msg');
  if (welcome) welcome.remove();

  const wrap = document.createElement('div');
  wrap.className = `message message-${role}`;

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = content;
  wrap.appendChild(bubble);

  el.messages.appendChild(wrap);
  el.messages.scrollTop = el.messages.scrollHeight;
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

function updateStatus(missingFields, readyForSpec) {
  if (readyForSpec) {
    el.completionBanner.hidden = false;
    el.statusContent.innerHTML =
      '<p class="status-all-done">✓ All required fields gathered</p>';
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

function updateAgentPanel(result) {
  const toolsHtml = result.tools.length > 0
    ? `<p class="agent-section-label">Tools (${result.tools.length})</p>` +
      `<pre class="spec-pre">${escapeHtml(JSON.stringify(result.tools, null, 2))}</pre>`
    : `<p class="agent-section-label">Tools — none</p>`;

  const examplesHtml = result.few_shot_examples.length > 0
    ? `<p class="agent-section-label">Few-shot examples (${result.few_shot_examples.length})</p>` +
      `<pre class="spec-pre">${escapeHtml(JSON.stringify(result.few_shot_examples, null, 2))}</pre>`
    : `<p class="agent-section-label">Few-shot examples — none</p>`;

  el.agentViewContent.innerHTML =
    `<p class="agent-section-label">Template</p>` +
    `<p style="font-size:13px;margin-bottom:12px">${escapeHtml(result.template_id)}</p>` +
    `<p class="agent-section-label">System prompt</p>` +
    `<pre class="spec-pre">${escapeHtml(result.system_prompt)}</pre>` +
    toolsHtml +
    examplesHtml;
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

    appendMessage('assistant', result.reply);
    updateStatus(result.missing_fields ?? [], result.ready_for_spec);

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
  for (const col of ['Filename', ...fieldKeys.map(toDisplayName), 'Review Flag']) {
    const th = document.createElement('th');
    th.textContent = col;
    headRow.appendChild(th);
  }
  el.runTableHead.innerHTML = '';
  el.runTableHead.appendChild(headRow);
}

function _createResultRow(r, fieldKeys) {
  const tr = document.createElement('tr');

  const tdFile = document.createElement('td');
  tdFile.textContent = r.filename;
  tr.appendChild(tdFile);

  for (const key of fieldKeys) {
    const td = document.createElement('td');
    const val = r.extracted_fields?.[key];
    td.textContent = (val !== null && val !== undefined) ? String(val) : '';
    if (val === null || val === undefined) td.classList.add('null-cell');
    tr.appendChild(td);
  }

  const tdFlag = document.createElement('td');
  tdFlag.textContent = r.review_flag;
  tdFlag.className = flagClass(r.review_flag);
  tr.appendChild(tdFlag);

  return tr;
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
  }
}

function toDisplayName(key) {
  return key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function flagClass(flag) {
  if (flag === 'OK') return 'flag-ok';
  if (flag.startsWith('REVIEW')) return 'flag-review';
  return 'flag-error';
}

async function downloadCsv() {
  const form = new FormData();
  for (const file of state.runFiles) {
    form.append('files', file);
  }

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
    alert('CSV download failed: ' + err.message);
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

  // Name row (name + pencil edit button)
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

  nameRow.appendChild(nameSpan);
  nameRow.appendChild(editBtn);

  // Status badge
  const badge = document.createElement('span');
  badge.className = `status-badge ${badgeClass(project.status)}`;
  badge.textContent = project.status;

  item.appendChild(nameRow);
  item.appendChild(badge);
  item.addEventListener('click', () => switchToProject(project.id));

  return item;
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

  el.messages.innerHTML = '<div class="welcome-msg"><p>Describe the task you want to automate. Klever will ask clarifying questions to build a complete specification.</p></div>';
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
  updateStatus(data.missing_fields, data.ready_for_spec);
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
  el.runBtn.addEventListener('click', runAgent);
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
