/* jsxst frontend (vanilla JS, no build step) */

const state = {
  view: 'collections',
  collections: [],
  currentCollection: null,
  tasks: [],
  paperDetail: null,
  parseDetail: null,
  parseTaskId: null,
  parseMode: 'task',
  parseCollectionId: null,
  parseCollectionName: '',
  parseCollectionTasks: [],
  parseStrategies: [],
  selectedStrategy: null,
  parsing: false,
  parsingTaskId: null,
  parsingCollectionId: null,
  parseStartedAt: null,
  parseTimer: null,
  activeRunId: null,
  activeRun: null,
  resultDetail: null,
  resultHistory: [],
  selectedQuestionId: null,
  questionSearch: '',
  showAllBoxes: false,
  pageGallery: null,
  evaluation: null,
  uploadFiles: [],
  batchFiles: [],
  pendingDeleteTaskId: null,
  pendingDeleteCollectionId: null,
  pendingConfirmAction: null,
  pricingRows: null,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;').replaceAll("'", '&#039;');
}
function fmtBytes(n) {
  if (n == null) return '—';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}
function fmtMs(ms) {
  if (ms == null) return '—';
  if (ms < 1000) return `${ms} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  const m = Math.floor(ms / 60000);
  const s = ((ms % 60000) / 1000).toFixed(1);
  return `${m}m ${s}s`;
}
function fmtCost(cny) {
  if (cny == null) return '—';
  return `¥${Number(cny).toFixed(4)}`;
}
function fmtLiveMs(ms) {
  const sec = Math.max(0, Number(ms || 0) / 1000);
  return sec < 60 ? `${sec.toFixed(1)} s` : `${Math.floor(sec / 60)}m ${(sec % 60).toFixed(1)}s`;
}
function fmtNum(n) {
  return Number(n || 0).toLocaleString('zh-CN');
}
function fmtTime(iso) {
  if (!iso) return '—';
  try {
    const d = new Date(iso);
    return d.toLocaleString('zh-CN', { hour12: false });
  } catch { return iso; }
}
function statusLabel(status) {
  return status === 'success' ? '成功' : status === 'failed' ? '失败' : status === 'running' ? '运行中' : status === 'queued' ? '排队中' : (status || '—');
}
function statusPill(status) {
  return `<span class="status-pill status-${escapeHtml(status || '')}">${escapeHtml(statusLabel(status))}</span>`;
}

let toastTimer = null;
function toast(message, isError = false) {
  const el = $('#toast');
  el.textContent = message;
  el.className = `toast${isError ? ' error' : ''}`;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), isError ? 5000 : 3200);
}

async function api(url, options = {}) {
  const res = await fetch(url, options);
  let data = null;
  const text = await res.text();
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!res.ok) {
    const detail = data && data.detail ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)) : `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return data;
}

/* ---------- navigation & views ---------- */
function showView(viewId) {
  $$('.view').forEach(v => v.classList.toggle('hidden', v.id !== viewId));
  const main = $('#main');
  if (main) main.scrollTop = 0;
}

function setActiveNav(nav) {
  $$('.nav-item').forEach(btn => btn.classList.toggle('active', btn.dataset.nav === nav));
}

function setRoute(hash) {
  const next = hash || '#/collections';
  if (location.hash !== next) {
    history.replaceState(null, '', location.pathname + location.search + next);
  }
}

async function navigate(view) {
  state.view = view;
  if (view === 'collections') {
    state.currentCollection = null;
    setRoute('#/collections');
    setActiveNav('collections');
    showView('collectionsView');
    await loadCollections();
  } else if (view === 'tasks') {
    if (!state.currentCollection) {
      state.view = 'collections';
      setRoute('#/collections');
      setActiveNav('collections');
      showView('collectionsView');
      await loadCollections();
      return;
    }
    setRoute(`#/collections/${state.currentCollection.id}`);
    setActiveNav('collections');
    showView('tasksView');
    renderTasksHeader();
    await loadTasks();
  } else if (view === 'strategies') {
    setRoute('#/strategies');
    setActiveNav('strategies');
    showView('strategiesView');
    await loadStrategiesPage();
  }
}

async function restoreRoute() {
  const hash = location.hash || '#/collections';
  const match = hash.match(/^#\/collections\/(\d+)$/);
  if (match) {
    const collectionId = Number(match[1]);
    await loadCollections();
    if (state.collections.some(c => c.id === collectionId)) {
      await enterCollection(collectionId);
      return;
    }
  } else if (hash === '#/strategies') {
    await navigate('strategies');
    return;
  }
  await navigate('collections');
}

function openModal(selector) {
  const el = $(selector);
  if (el) el.classList.remove('hidden');
}
function closeModal(selector) {
  const el = $(selector);
  if (el) el.classList.add('hidden');
}

/* ---------- pricing modal ---------- */
async function openPricingModal() {
  openModal('#pricingModal');
  const wrap = $('#pricingTableWrap');
  if (!state.pricingRows) {
    wrap.innerHTML = '<div class="list-loading muted">加载中…</div>';
    try {
      const data = await api('/api/pricing');
      state.pricingRows = data.rows || [];
    } catch (e) {
      wrap.innerHTML = `<div class="empty-tip">加载计价说明失败：${escapeHtml(e.message)}</div>`;
      return;
    }
  }
  renderPricingTable();
}

function renderPricingTable() {
  const rows = state.pricingRows || [];
  const wrap = $('#pricingTableWrap');
  if (!rows.length) {
    wrap.innerHTML = '<div class="empty-tip">暂无计价信息</div>';
    return;
  }
  wrap.innerHTML = `
    <table class="usage-table pricing-table">
      <thead><tr><th>模型</th><th>计费方式</th><th>定价</th><th>说明</th></tr></thead>
      <tbody>
        ${rows.map(r => `
          <tr>
            <td>${escapeHtml(r.model || '')}</td>
            <td>${escapeHtml(r.billing || '')}</td>
            <td>${escapeHtml(r.price || '')}</td>
            <td>${escapeHtml(r.note || '')}</td>
          </tr>`).join('')}
      </tbody>
    </table>`;
}

/* ---------- health & tasks list ---------- */
async function loadHealth() {
  try {
    await api('/api/health');
    $('#healthDot').className = 'dot dot-green';
    $('#healthText').textContent = '服务正常';
  } catch (e) {
    $('#healthDot').className = 'dot dot-red';
    $('#healthText').textContent = '服务异常';
  }
}

/* ---------- collections & tasks list ---------- */
async function loadCollections() {
  try {
    state.collections = await api('/api/collections');
    renderCollectionList();
  } catch (e) {
    toast(`加载任务集合失败: ${e.message}`, true);
  }
}

function collectionRowHtml(c) {
  const submitting = state.parsing && state.parsingCollectionId === c.id;
  const allParsed = c.task_count > 0 && c.parsed_count >= c.task_count;
  let status = '<span class="task-status-unparsed">未解析</span>';
  if (submitting) {
    status = `<div class="task-status"><span class="status-pill status-running">正在提交…</span><div class="task-last-meta">正在写入后台队列</div></div>`;
  } else if (allParsed) {
    status = `<div class="task-status"><span class="status-pill status-success">全部已解析</span><div class="task-last-meta">${c.parsed_count} / ${c.task_count} 个任务成功</div></div>`;
  } else if (c.parsed_count > 0) {
    status = `<div class="task-status"><span class="status-pill status-running">部分已解析</span><div class="task-last-meta">${c.parsed_count} / ${c.task_count} 个任务成功</div></div>`;
  }
  return `
    <div class="task-row collection-row" onclick="enterCollection(${c.id})" title="点击进入任务集合">
      <div class="task-row-icon collection-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 012-2h5l2 2h7a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7z"/></svg>
      </div>
      <div class="task-row-main">
        <div class="task-row-name">${escapeHtml(c.name)}</div>
        <div class="task-row-desc">${escapeHtml(c.description || '暂无备注')} · 创建于 ${escapeHtml(fmtTime(c.created_at))}</div>
      </div>
      <div class="task-row-stats">
        <span>${c.task_count} 个任务</span>
        <span>${c.page_count} 页</span>
      </div>
      <div class="task-row-status">${status}</div>
      <div class="task-row-actions" onclick="event.stopPropagation()">
        <button class="btn btn-ghost-blue btn-sm" onclick="enterCollection(${c.id})">进入集合</button>
        <button class="btn btn-primary btn-sm" onclick="openCollectionParseModal(${c.id})" ${!c.task_count ? 'disabled' : ''}>一键切题</button>
        <button class="btn btn-danger-ghost btn-sm" onclick="askDeleteCollection(${c.id})" ${submitting ? 'disabled' : ''}>一键删除</button>
      </div>
    </div>`;
}

function renderCollectionList() {
  const el = $('#collectionList');
  const count = state.collections.length;
  const navCount = $('#navCollectionCount');
  if (navCount) navCount.textContent = count ? String(count) : '';
  const sub = $('#collectionsSubtitle');
  if (sub) sub.textContent = count
    ? `共 ${count} 个任务集合 · 按创建时间倒序`
    : '按创建时间倒序，点进集合查看和管理任务';

  if (!count) {
    el.innerHTML = `
      <div class="empty-list-card">
        <h3>还没有任务集合</h3>
        <p>先创建一个任务集合，再在集合里上传试卷或批量上传 PDF。</p>
        <div class="empty-actions">
          <button class="btn btn-primary" onclick="openCollectionModal()">＋ 新建任务集合</button>
        </div>
      </div>`;
    return;
  }
  el.innerHTML = state.collections.map(collectionRowHtml).join('');
}

function openCollectionModal() {
  $('#collectionForm').reset();
  $('#collectionStatus').textContent = '';
  openModal('#collectionModal');
  setTimeout(() => $('#collectionName').focus(), 30);
}

async function handleCollectionSubmit(ev) {
  ev.preventDefault();
  const name = $('#collectionName').value.trim();
  const description = $('#collectionDesc').value.trim();
  if (!name) { toast('请填写集合名称', true); return; }
  const btn = $('#collectionSubmitBtn');
  btn.disabled = true;
  try {
    const created = await api('/api/collections', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description }),
    });
    closeModal('#collectionModal');
    await loadCollections();
    toast(`任务集合「${created.name}」已创建`);
  } catch (e) {
    toast(`创建失败: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function enterCollection(collectionId) {
  const c = state.collections.find(x => x.id === collectionId);
  if (!c) {
    await loadCollections();
    await navigate('collections');
    return;
  }
  state.currentCollection = c;
  state.view = 'tasks';
  setRoute(`#/collections/${collectionId}`);
  setActiveNav('collections');
  showView('tasksView');
  renderTasksHeader();
  await loadTasks();
}

function backToCollections() {
  navigate('collections');
}

function renderTasksHeader() {
  const c = state.currentCollection;
  const title = $('#tasksTitle');
  if (title) title.textContent = c ? c.name : '任务';
}

async function loadTasks() {
  if (!state.currentCollection) return;
  try {
    state.tasks = await api(`/api/tasks?collection_id=${state.currentCollection.id}`);
    renderTaskList();
    scheduleTaskPoll();
  } catch (e) {
    toast(`加载任务列表失败: ${e.message}`, true);
  }
}

let taskPollTimer = null;
function scheduleTaskPoll() {
  if (taskPollTimer) clearTimeout(taskPollTimer);
  taskPollTimer = null;
  if (state.view !== 'tasks' || !state.currentCollection) return;
  const hasActive = (state.tasks || []).some(t =>
    t.last_run && (t.last_run.status === 'queued' || t.last_run.status === 'running')
  );
  if (!hasActive) return;
  taskPollTimer = setTimeout(async () => {
    taskPollTimer = null;
    if (state.view === 'tasks' && state.currentCollection) await loadTasks();
  }, 1500);
}

function taskStatusHtml(t) {
  const last = t.last_run;
  if (!last) {
    return `<div class="task-status"><span class="task-status-unparsed">未解析</span></div>`;
  }
  if (last.status === 'queued' || last.status === 'running') {
    return `<div class="task-status">
      ${statusPill(last.status)}
      <div class="task-last-meta">${escapeHtml(last.strategy_label || last.strategy)} · 运行 #${last.id} · 后台处理中</div>
    </div>`;
  }
  return `<div class="task-status">
    <button class="task-result-btn" onclick="openResultModal(${t.id})" title="查看各解析方案的最新结果">
      ${statusPill(last.status)}
      <span class="task-result-label">查看解析结果</span>
    </button>
  </div>`;
}

function taskRowHtml(t) {
  const active = t.last_run && (t.last_run.status === 'queued' || t.last_run.status === 'running');
  const parseDisabled = active ? 'disabled' : '';
  return `
    <div class="task-row">
      <div class="task-row-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4M10 12h6M10 16h6"/></svg>
      </div>
      <div class="task-row-main">
        <div class="task-row-name">${escapeHtml(t.name)}</div>
        <div class="task-row-desc">${escapeHtml(t.description || '暂无备注')}</div>
      </div>
      <div class="task-row-stats">
        <span>${t.file_count} 个文件</span>
        <span>${t.page_count} 页</span>
      </div>
      <div class="task-row-status">${taskStatusHtml(t)}</div>
      <div class="task-row-actions">
        <button class="btn btn-ghost btn-sm" onclick="openPaperModal(${t.id})">试卷</button>
        <button class="btn btn-ghost-blue btn-sm" onclick="openParseModal(${t.id})" ${parseDisabled}>解析</button>
        <button class="btn btn-danger-ghost btn-sm" onclick="askDeleteTask(${t.id})">删除</button>
      </div>
    </div>`;
}

function renderTaskList() {
  const el = $('#taskList');
  const count = state.tasks.length;
  renderTasksHeader();
  const sub = $('#tasksSubtitle');
  if (sub) sub.textContent = count
    ? `集合内共 ${count} 个任务 · 按上传时间倒序，最新上传的任务排在最上面`
    : '按上传时间倒序，最新上传的任务排在最上面';

  if (!count) {
    el.innerHTML = `
      <div class="empty-list-card">
        <h3>当前集合还没有任务</h3>
        <p>普通上传：多个 PDF / 图片混合都会归属同一个任务，文件顺序即页面顺序；批量上传：每个 PDF 会创建独立任务。</p>
        <div class="empty-actions">
          <button class="btn btn-ghost-blue" onclick="openBatchUpload()">＋ 批量上传 PDF</button>
          <button class="btn btn-primary" onclick="openUpload()">＋ 上传任务</button>
        </div>
      </div>`;
    return;
  }
  el.innerHTML = state.tasks.map(taskRowHtml).join('');
}

/* ---------- strategies info view ---------- */
async function loadStrategiesPage() {
  const el = $('#strategyInfoCards');
  el.innerHTML = '<div class="list-loading muted">加载中…</div>';
  try {
    const list = await api('/api/strategies');
    el.innerHTML = list.map(s => `
      <div class="strategy-info-card">
        <h3>${escapeHtml(s.name)} ${s.available ? '<span class="status-pill status-success">可用</span>' : '<span class="status-pill status-failed">缺少配置</span>'}</h3>
        ${s.available ? '' : `<div class="unavailable">缺少环境变量：${escapeHtml((s.missing_env || []).join(', '))}</div>`}
      </div>`).join('');
  } catch (e) {
    el.innerHTML = `<div class="empty-tip">加载解析策略失败：${escapeHtml(e.message)}</div>`;
  }
}

/* ---------- paper modal: files order + page order ---------- */
async function openPaperModal(taskId) {
  state.paperDetail = null;
  openModal('#paperModal');
  $('#paperModalTitle').textContent = '加载中…';
  $('#paperModalMeta').innerHTML = '';
  $('#paperFilesList').innerHTML = '<div class="list-loading muted">加载中…</div>';
  $('#fileList').innerHTML = '';
  try {
    const detail = await api(`/api/tasks/${taskId}`);
    state.paperDetail = detail;
    renderPaperModal();
  } catch (e) {
    closeModal('#paperModal');
    toast(`加载试卷失败: ${e.message}`, true);
  }
}

function renderPaperModal() {
  const d = state.paperDetail;
  if (!d) return;
  $('#paperModalTitle').textContent = d.task.name;
  $('#paperModalMeta').innerHTML = `
    <span>${d.files.length} 个文件</span>
    <span>${d.pages.length} 页</span>`;
  renderPaperFiles();
  renderPaperPages();
}

function renderPaperFiles() {
  const d = state.paperDetail;
  const el = $('#paperFilesList');
  if (!d.files.length) {
    el.innerHTML = '<div class="empty-tip">还没有文件</div>';
    return;
  }
  el.innerHTML = d.files.map((f, idx) => {
    const kind = f.kind === 'pdf' ? 'PDF' : '图片';
    const range = f.page_start != null
      ? `全局页 ${f.page_start}${f.page_end && f.page_end !== f.page_start ? '–' + f.page_end : ''}`
      : '无页面';
    return `
      <div class="paper-file-row">
        <div class="paper-file-seq">${idx + 1}</div>
        <div class="paper-file-main">
          <a href="${escapeHtml(f.download_url)}" target="_blank" rel="noopener">${escapeHtml(f.filename)}</a>
          <span class="muted small">${kind} · ${f.page_count} 页 · ${range} · ${fmtBytes(f.size_bytes)}</span>
        </div>
        <div class="paper-file-actions">
          <button class="btn btn-ghost btn-sm" ${idx === 0 ? 'disabled' : ''} onclick="moveFile(${idx}, -1)" title="上移文件">↑</button>
          <button class="btn btn-ghost btn-sm" ${idx === d.files.length - 1 ? 'disabled' : ''} onclick="moveFile(${idx}, 1)" title="下移文件">↓</button>
        </div>
      </div>`;
  }).join('');
}

function renderPaperPages() {
  const d = state.paperDetail;
  const el = $('#fileList');
  $('#paperPageCountBadge').textContent = d.pages.length;
  if (!d.pages.length) {
    el.innerHTML = '<div class="empty-tip">还没有试卷页面</div>';
    return;
  }
  el.innerHTML = d.pages.map(p => `
    <div class="paper-page-card">
      <div class="paper-page-thumb" onclick="openLightbox('${escapeHtml(p.preview_url)}')" title="查看第 ${p.page_order} 页">
        <img src="${escapeHtml(p.preview_url)}" loading="lazy" />
        <span class="pg-label">P${p.page_order}</span>
      </div>
    </div>`).join('');
}

async function moveFile(index, delta) {
  const d = state.paperDetail;
  if (!d) return;
  const newIndex = index + delta;
  if (newIndex < 0 || newIndex >= d.files.length) return;
  const ids = d.files.map(f => f.id);
  [ids[index], ids[newIndex]] = [ids[newIndex], ids[index]];
  try {
    const detail = await api(`/api/tasks/${d.task.id}/files/order`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ file_ids: ids }),
    });
    state.paperDetail = detail;
    renderPaperModal();
    toast('文件顺序已更新，页面顺序已重新计算');
  } catch (e) {
    toast(`调整顺序失败: ${e.message}`, true);
  }
}

/* ---------- parse modal ---------- */
async function openParseModal(taskId) {
  state.parseMode = 'task';
  state.parseDetail = null;
  state.parseTaskId = taskId;
  state.parseCollectionId = null;
  state.parseCollectionName = '';
  state.parseCollectionTasks = [];
  state.parseStrategies = [];
  state.selectedStrategy = null;
  state.collectionProgressText = '';
  openModal('#parseModal');
  $('#parseModalTitlePrefix').textContent = '解析任务';
  $('#parseTaskName').textContent = '加载中…';
  $('#strategyCards').innerHTML = '<div class="list-loading muted">加载中…</div>';
  $('#parseHint').textContent = '';
  try {
    const detail = await api(`/api/tasks/${taskId}`);
    state.parseDetail = detail;
    $('#parseTaskName').textContent = detail.task.name;
    state.parseStrategies = detail.strategies || [];
    const firstAvailable = state.parseStrategies.find(s => s.available);
    state.selectedStrategy = firstAvailable ? firstAvailable.id : null;
    renderStrategies();
  } catch (e) {
    closeModal('#parseModal');
    toast(`加载解析策略失败: ${e.message}`, true);
  }
}

async function openCollectionParseModal(collectionId) {
  const coll = state.collections.find(c => c.id === collectionId);
  if (!coll) return;
  state.parseMode = 'collection';
  state.parseTaskId = null;
  state.parseCollectionId = collectionId;
  state.parseCollectionName = coll.name;
  state.parseCollectionTasks = [];
  state.parseStrategies = [];
  state.selectedStrategy = null;
  state.collectionProgressText = '';
  openModal('#parseModal');
  $('#parseModalTitlePrefix').textContent = '一键切题';
  $('#parseTaskName').textContent = coll.name;
  $('#strategyCards').innerHTML = '<div class="list-loading muted">加载中…</div>';
  $('#parseHint').textContent = '';
  try {
    const [tasks, list] = await Promise.all([
      api(`/api/tasks?collection_id=${collectionId}`),
      api('/api/strategies'),
    ]);
    state.parseStrategies = list || [];
    const pending = (tasks || []).filter(t =>
      !(t.last_run && ['success', 'queued', 'running'].includes(t.last_run.status))
    );
    state.parseCollectionTasks = pending;
    const firstAvailable = state.parseStrategies.find(s => s.available);
    state.selectedStrategy = firstAvailable ? firstAvailable.id : null;
    renderStrategies();
  } catch (e) {
    closeModal('#parseModal');
    toast(`加载集合任务失败: ${e.message}`, true);
  }
}

function renderStrategies() {
  const cards = $('#strategyCards');
  if (!cards) return;
  cards.innerHTML = state.parseStrategies.map(s => {
    const selected = s.id === state.selectedStrategy;
    const disabled = !s.available;
    const missing = disabled ? `<div class="strategy-card-missing">缺少环境变量：${escapeHtml((s.missing_env || []).join(', '))}</div>` : '';
    return `
      <div class="strategy-card ${selected ? 'selected' : ''} ${disabled ? 'disabled' : ''}"
           onclick="${disabled ? '' : `chooseStrategy('${s.id}')`}">
        <div class="strategy-card-title">
          <span>${escapeHtml(s.name)}</span>
          ${selected ? '<span class="badge">已选择</span>' : ''}
        </div>
        ${missing}
      </div>`;
  }).join('');
  updateParseControls();
}

function chooseStrategy(id) {
  state.selectedStrategy = id;
  renderStrategies();
}

function updateParseTimer() {
  if (!state.parsing || !state.parseStartedAt) return;
  const elapsed = fmtLiveMs(Date.now() - state.parseStartedAt);
  const hint = $('#parseHint');
  if (hint) {
    hint.textContent = state.parseMode === 'collection'
      ? (state.collectionProgressText || '任务已提交后台队列，正在等待 Worker 处理…')
      : '任务已提交后台队列，正在等待 Worker 处理…';
  }
  const timerEl = $('#parseElapsed');
  if (timerEl) {
    timerEl.textContent = `已用时 ${elapsed}`;
    timerEl.classList.remove('hidden');
  }
  const taskEl = $('#taskParseElapsed');
  if (taskEl) taskEl.textContent = `请求已发送 · 已用时 ${elapsed}`;
}

function startParseTimer() {
  state.parseStartedAt = Date.now();
  if (state.parseTimer) clearInterval(state.parseTimer);
  updateParseTimer();
  state.parseTimer = setInterval(updateParseTimer, 100);
}

function stopParseTimer() {
  if (state.parseTimer) clearInterval(state.parseTimer);
  state.parseTimer = null;
  state.parseStartedAt = null;
  const timerEl = $('#parseElapsed');
  if (timerEl) {
    timerEl.classList.add('hidden');
    timerEl.textContent = '';
  }
}

function updateParseControls() {
  const btn = $('#runParseBtn');
  const hint = $('#parseHint');
  if (!btn) return;
  const s = state.selectedStrategy;
  const isCollection = state.parseMode === 'collection';
  const pendingCount = (state.parseCollectionTasks || []).length;
  const noPending = isCollection && pendingCount === 0;
  btn.disabled = state.parsing || !s || noPending;
  btn.textContent = state.parsing
    ? (isCollection ? '一键切题中…' : '解析中…')
    : (isCollection ? `开始一键切题（${pendingCount}）` : '开始解析');
  if (state.parsing) {
    updateParseTimer();
  } else if (noPending) {
    hint.textContent = '集合内没有待提交的任务（已成功或正在解析中）；如需重跑请在集合内对单个任务操作';
  } else if (s) {
    const name = (state.parseStrategies || []).find(x => x.id === s)?.name || s;
    hint.textContent = isCollection
      ? `当前选择：${name}；将依次解析 ${pendingCount} 个未成功解析的任务（已成功解析的自动跳过）`
      : `当前选择：${name}`;
  } else {
    hint.textContent = '没有可用的解析策略，请先配置 API 环境变量';
  }
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function waitForRun(runId, onUpdate) {
  while (true) {
    const run = await api(`/api/runs/${runId}`);
    if (onUpdate) onUpdate(run);
    if (run.status === 'success' || run.status === 'failed') return run;
    await sleep(1000);
  }
}

async function startParse() {
  if (state.parsing || !state.selectedStrategy) return;
  if (state.parseMode === 'collection') {
    askConfirmCollectionParse();
    return;
  }
  if (!state.parseTaskId) return;
  const taskId = state.parseTaskId;
  const strategy = state.selectedStrategy;
  const strategyName = (state.parseStrategies || []).find(x => x.id === strategy)?.name || strategy;
  state.parsing = true;
  state.parsingTaskId = taskId;
  updateParseControls();
  closeModal('#parseModal');
  try {
    const queued = await api(`/api/tasks/${taskId}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy, config: {} }),
    });
    toast(`解析任务已提交成功：运行 #${queued.id}（${strategyName}），后台处理中…`);
    if (state.view === 'tasks') await loadTasks();
  } catch (e) {
    toast(`解析请求失败: ${e.message}`, true);
  } finally {
    state.parsing = false;
    state.parsingTaskId = null;
    updateParseControls();
  }
}

function askConfirmCollectionParse() {
  const tasks = state.parseCollectionTasks || [];
  const strategyId = state.selectedStrategy;
  if (!tasks.length || !strategyId || !state.parseCollectionId) return;
  const s = (state.parseStrategies || []).find(x => x.id === strategyId);
  const strategyName = s ? s.name : strategyId;
  state.pendingConfirmAction = 'parse-collection';
  state.pendingDeleteTaskId = null;
  state.pendingDeleteCollectionId = null;
  $('#confirmTitle').textContent = '确认一键切题';
  $('#confirmMessage').textContent = `确定使用「${strategyName}」依次解析集合「${state.parseCollectionName}」内 ${tasks.length} 个未成功解析的任务吗？解析会调用外部 API/模型并产生费用。`;
  const btn = $('#confirmOkBtn');
  btn.textContent = '确认切题';
  btn.className = 'btn btn-primary';
  openModal('#confirmModal');
}

async function startCollectionParse() {
  const tasks = (state.parseCollectionTasks || []).slice();
  const strategy = state.selectedStrategy;
  const cid = state.parseCollectionId;
  const cname = state.parseCollectionName;
  if (!tasks.length || !cid || !strategy) return;
  state.parsing = true;
  state.parsingCollectionId = cid;
  state.collectionProgressText = '';
  renderCollectionList();
  updateParseControls();
  closeModal('#parseModal');
  let queuedCount = 0;
  let fail = 0;
  let lastErr = '';
  try {
    // Submit all runs quickly; execution is performed asynchronously by workers.
    for (let i = 0; i < tasks.length; i++) {
      const t = tasks[i];
      state.collectionProgressText = `正在提交后台任务 ${i + 1}/${tasks.length}：${t.name}`;
      const nameEl = $('#parseTaskName');
      if (nameEl) nameEl.textContent = `${cname}（${i + 1}/${tasks.length}）`;
      try {
        await api(`/api/tasks/${t.id}/runs`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ strategy, config: {} }),
        });
        queuedCount++;
      } catch (e) {
        fail++;
        lastErr = e.message;
      }
    }
  } finally {
    state.parsing = false;
    state.parsingTaskId = null;
    state.parsingCollectionId = null;
    state.collectionProgressText = '';
    updateParseControls();
    await loadCollections();
    if (state.currentCollection && state.currentCollection.id === cid) await loadTasks();
  }
  if (queuedCount > 0) {
    toast(`已提交 ${queuedCount} 个后台任务${fail ? `，失败 ${fail}（${lastErr}）` : ''}，可继续提交其他任务`);
  } else {
    toast(`提交失败：${lastErr || '未知错误'}`, true);
  }
}

/* ---------- result modal: latest run per strategy ---------- */
async function openResultModal(taskId) {
  state.activeRunId = null;
  state.activeRun = null;
  state.resultDetail = null;
  state.resultHistory = [];
  state.selectedQuestionId = null;
  state.questionSearch = '';
  openModal('#resultModal');
  $('#resultTaskName').textContent = '加载中…';
  $('#detailRunBadge').textContent = '';
  const currentText = $('#resultCurrentText');
  if (currentText) currentText.textContent = '加载中…';
  $('#resultRunHint').textContent = '';
  $('#runDetailPanel').classList.add('hidden');
  $('#runErrorBox').classList.add('hidden');
  const fold = $('#runDetailsFold');
  if (fold) fold.open = false;
  const search = $('#questionSearch');
  if (search) search.value = '';
  try {
    const detail = await api(`/api/tasks/${taskId}`);
    state.resultDetail = detail;
    $('#resultTaskName').textContent = detail.task.name;
    const runs = detail.runs || [];
    if (!runs.length) {
      closeModal('#resultModal');
      toast('该任务还没有解析结果', true);
      return;
    }
    state.activeRunId = runs[0].id;
    await loadResultRun(runs[0].id);
  } catch (e) {
    closeModal('#resultModal');
    toast(`加载解析结果失败: ${e.message}`, true);
  }
}

function currentRunSummary(run) {
  return `${run.strategy_label || run.strategy} · #${run.id} · ${fmtTime(run.started_at || run.queued_at)} · ${statusLabel(run.status)}`;
}

function historyItemHtml(r) {
  const active = Number(r.id) === Number(state.activeRunId);
  return `<button type="button" class="history-run-item ${active ? 'active' : ''}" onclick="selectHistoryRun(${r.id})">
    <div class="history-run-main">
      ${statusPill(r.status)}
      <span class="history-run-id">#${r.id}</span>
      <span class="history-run-time">${escapeHtml(fmtTime(r.started_at || r.queued_at))}</span>
      ${active ? '<span class="history-current-tag">当前查看</span>' : ''}
    </div>
    <div class="history-run-meta">${r.question_count} 题 · ${fmtMs(r.duration_ms)} · ${fmtCost(r.cost_cny)}</div>
  </button>`;
}

function renderHistoryList(runs) {
  const wrap = $('#historyList');
  if (!runs.length) {
    wrap.innerHTML = '<div class="muted">暂无历史记录</div>';
    return;
  }
  const groups = new Map();
  for (const r of runs) {
    const key = r.strategy || 'unknown';
    if (!groups.has(key)) groups.set(key, { label: r.strategy_label || r.strategy || key, runs: [] });
    groups.get(key).runs.push(r);
  }
  const strategyOrder = new Map([
    ['workflow_7bad', 0],
    ['tencent_async', 1],
  ]);
  const orderedGroups = [...groups.entries()].sort(([ka], [kb]) => {
    const oa = strategyOrder.has(ka) ? strategyOrder.get(ka) : Number.MAX_SAFE_INTEGER;
    const ob = strategyOrder.has(kb) ? strategyOrder.get(kb) : Number.MAX_SAFE_INTEGER;
    return oa - ob;
  }).map(([, g]) => g);
  wrap.innerHTML = orderedGroups.map(g => `
    <section class="history-group">
      <div class="history-group-head">
        <h3>${escapeHtml(g.label)}</h3>
        <span class="badge">${g.runs.length} 次</span>
      </div>
      <div class="history-group-list">${g.runs.map(historyItemHtml).join('')}</div>
    </section>`).join('');
}

async function openResultHistory() {
  const detail = state.resultDetail;
  if (!detail || !detail.task) return;
  openModal('#historyModal');
  $('#historyTaskName').textContent = detail.task.name || '';
  const wrap = $('#historyList');
  wrap.innerHTML = '<div class="list-loading muted">加载中…</div>';
  try {
    const runs = await api(`/api/tasks/${detail.task.id}/runs/history`);
    state.resultHistory = runs || [];
    renderHistoryList(state.resultHistory);
  } catch (e) {
    wrap.innerHTML = `<div class="error-box">加载历史记录失败：${escapeHtml(e.message)}</div>`;
  }
}

function selectHistoryRun(runId) {
  closeModal('#historyModal');
  loadResultRun(runId);
}

async function loadResultRun(runId) {
  try {
    const run = await api(`/api/runs/${runId}`);
    state.activeRunId = run.id;
    state.activeRun = run;
    state.selectedQuestionId = (run.questions && run.questions.length) ? run.questions[0].id : null;
    state.questionSearch = '';
    const search = $('#questionSearch');
    if (search) search.value = '';
    const currentText = $('#resultCurrentText');
    if (currentText) currentText.textContent = currentRunSummary(run);
    const isLatest = (state.resultDetail?.runs || []).some(r => Number(r.id) === Number(run.id));
    const hint = $('#resultRunHint');
    if (hint) hint.textContent = `${isLatest ? '最新' : '历史记录'} · ${run.total_pages} 页 · ${run.question_count ?? (run.questions || []).length} 题`;
    renderRunDetail();
  } catch (e) {
    toast(`加载解析结果失败: ${e.message}`, true);
  }
}

function usageNotes(u) {
  const detail = u.detail || {};
  const parts = [];
  if (u.billable_units && u.billable_units.pages != null) {
    parts.push(`计费页数：${u.billable_units.pages} 页`);
  }
  if (detail.job_id) parts.push(`JobId：${detail.job_id}`);
  if (detail.poll_count != null) parts.push(`轮询次数：${detail.poll_count}`);
  if (detail.submit_elapsed_ms != null) parts.push(`提交耗时：${detail.submit_elapsed_ms} ms`);
  if (detail.attempts != null) parts.push(`尝试次数：${detail.attempts}`);
  if (detail.reported_models && detail.reported_models.length) parts.push(`上报模型：${detail.reported_models.join(', ')}`);
  if (detail.ocr_lines != null) parts.push(`OCR 行数：${detail.ocr_lines}`);
  if (detail.min_call_seconds != null && detail.max_call_seconds != null) {
    parts.push(`单次耗时：最小 ${fmtMs(detail.min_call_seconds * 1000)} / 最大 ${fmtMs(detail.max_call_seconds * 1000)}`);
  }
  if (detail.errors && detail.errors.length) parts.push(`错误：${detail.errors.slice(0, 3).join('; ')}`);
  return parts.join('；');
}

function metaNotes(meta) {
  const parts = [];
  if (!meta) return '';
  if (meta.strategy_note) parts.push(meta.strategy_note);
  if (meta.snapshot_note) parts.push(meta.snapshot_note);
  if (meta.job_id) parts.push(`JobId：${meta.job_id}`);
  if (meta.poll_count != null) parts.push(`轮询次数：${meta.poll_count}`);
  if (meta.raw_result_items != null) parts.push(`ResultList 条数：${meta.raw_result_items}`);
  if (meta.candidate_blocks != null) parts.push(`候选块：${meta.candidate_blocks}`);
  if (meta.group_attempts != null) parts.push(`分组调用：${meta.group_attempts}`);
  if (meta.ocr_lines != null) parts.push(`OCR 行数：${meta.ocr_lines}`);
  if (meta.stages_ms) {
    parts.push('阶段耗时：' + Object.entries(meta.stages_ms).map(([k, v]) => `${k} ${fmtMs(v)}`).join('，'));
  }
  return parts.join('；');
}

function renderRunDetail() {
  const run = state.activeRun;
  const panel = $('#runDetailPanel');
  if (!run) { panel.classList.add('hidden'); return; }
  panel.classList.remove('hidden');
  const qs = run.questions || [];
  $('#detailRunBadge').textContent = `#${run.id} · ${run.strategy_label || run.strategy}`;

  const metrics = [
    ['状态', statusPill(run.status), 'metric-status', true],
    ['题目', `${run.question_count ?? qs.length} 题`],
    ['总耗时', fmtMs(run.duration_ms)],
    ['预估成本', fmtCost(run.cost_cny), 'metric-cost'],
    ['外部调用', `${run.api_calls ?? 0} 次`],
    ['Token', fmtNum(run.total_tokens)],
  ];
  $('#runSummaryCards').innerHTML = metrics.map(([label, value, cls, isHtml]) => `
    <div class="metric-card ${cls || ''}">
      <div class="metric-label">${label}</div>
      <div class="metric-value">${isHtml ? value : escapeHtml(value)}</div>
    </div>`).join('');

  const errBox = $('#runErrorBox');
  if (run.error) {
    errBox.textContent = `错误：${run.error}`;
    errBox.classList.remove('hidden');
  } else {
    errBox.classList.add('hidden');
  }

  const usage = run.usage || [];
  const detailsSummary = $('#runDetailsSummary');
  if (detailsSummary) {
    detailsSummary.textContent = `${usage.length} 类调用 · LLM ${run.llm_calls ?? 0} 次 · 总 Token ${fmtNum(run.total_tokens)}`;
  }
  const usageHtml = usage.length ? `
    <div class="usage-box">
      <div class="usage-box-head">
        <h4>外部调用与成本明细</h4>
        <button class="btn btn-ghost-blue btn-sm" onclick="openPricingModal()">计价说明</button>
      </div>
      <div class="usage-table-scroll">
        <table class="usage-table">
          <thead><tr><th>Provider</th><th>模型/接口</th><th>操作</th><th>调用次数</th><th title="并行阶段展示单个并行调用的最大耗时；串行重试按单个并行任务累计">耗时（并行取最大）</th><th>输入/输出 Token</th><th>成本</th><th>说明</th></tr></thead>
          <tbody>
            ${usage.map(u => `
              <tr>
                <td>${escapeHtml(u.provider || '')}</td>
                <td>${escapeHtml(u.model || '')}</td>
                <td>${escapeHtml(u.operation || '')}</td>
                <td>${u.calls ?? 0}</td>
                <td>${fmtMs(u.duration_ms)}</td>
                <td>${fmtNum(u.prompt_tokens)} / ${fmtNum(u.completion_tokens)}</td>
                <td>${fmtCost(u.cost_cny)}</td>
                <td>${escapeHtml(usageNotes(u))}</td>
              </tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>` : '';
  const metaText = metaNotes(run.meta);
  $('#usageTableWrap').innerHTML = usageHtml + (metaText ? `<div class="usage-box"><h4>本次运行信息</h4><div class="usage-note">${escapeHtml(metaText)}</div></div>` : '');

  const qSection = $('#questionSection');
  if (!qs.length) {
    qSection.classList.add('hidden');
    return;
  }
  qSection.classList.remove('hidden');
  $('#showAllBoxes').checked = state.showAllBoxes;
  const search = $('#questionSearch');
  if (search) search.value = state.questionSearch || '';
  renderQuestionList();
  renderViewer();
}

function visibleQuestions() {
  const run = state.activeRun;
  const qs = (run && run.questions) || [];
  const kw = (state.questionSearch || '').trim().toLowerCase();
  if (!kw) return qs;
  return qs.filter(q => {
    const no = q.question_no || q.sort_order;
    const pages = (q.fragments || []).map(f => `第${f.page}页`).join(' ');
    return `q${no} 第${no}题 ${pages} ${q.text || ''}`.toLowerCase().includes(kw);
  });
}

function filterQuestions(value) {
  state.questionSearch = value || '';
  const qs = visibleQuestions();
  if (qs.length && !qs.some(q => q.id === state.selectedQuestionId)) {
    state.selectedQuestionId = qs[0].id;
  }
  renderQuestionList();
  renderViewer();
}

function stepQuestion(delta) {
  const qs = visibleQuestions();
  const idx = qs.findIndex(q => q.id === state.selectedQuestionId);
  const next = qs[idx + delta];
  if (next) selectQuestion(next.id);
}

function renderQuestionList() {
  const run = state.activeRun;
  const el = $('#questionList');
  const all = (run && run.questions) || [];
  const qs = visibleQuestions();
  const badge = $('#questionCountBadge');
  if (badge) badge.textContent = `${qs.length} / ${all.length} 题`;
  if (!qs.length) {
    el.innerHTML = '<div class="question-empty">没有匹配的题目</div>';
    return;
  }
  el.innerHTML = qs.map(q => {
    const selected = q.id === state.selectedQuestionId;
    const pageLabels = [...new Set((q.fragments || []).map(f => f.page))].join(', ');
    const multi = (q.fragments || []).length > 1;
    const crop = q.crop_url
      ? `<img class="question-crop" src="${escapeHtml(q.crop_url)}" loading="lazy" alt="Q${escapeHtml(q.question_no || q.sort_order)} 裁剪图" onclick="event.stopPropagation(); openLightbox('${escapeHtml(q.crop_url)}')" />`
      : `<div class="question-crop-placeholder">无裁剪</div>`;
    const snippet = (q.text || '').replace(/\s+/g, ' ').slice(0, 140);
    return `
      <div class="question-card ${selected ? 'selected' : ''}" onclick="selectQuestion(${q.id})">
        ${crop}
        <div class="question-info">
          <div class="question-title">
            <span class="q-no">Q${escapeHtml(q.question_no || q.sort_order)}</span>
            <span class="q-tags">第 ${escapeHtml(pageLabels)} 页${multi ? ` · ${(q.fragments || []).length} 片段` : ''}</span>
          </div>
          <div class="question-text">${escapeHtml(snippet || '（无文字文本）')}</div>
        </div>
      </div>`;
  }).join('');
}

function selectQuestion(qid) {
  state.selectedQuestionId = qid;
  renderQuestionList();
  renderViewer();
}

function boxHtml(frag, selected, label) {
  const b = frag.bbox_norm || [];
  if (b.length !== 4) return '';
  const x0 = Math.max(0, Math.min(1, Number(b[0])));
  const y0 = Math.max(0, Math.min(1, Number(b[1])));
  const x1 = Math.max(0, Math.min(1, Number(b[2])));
  const y1 = Math.max(0, Math.min(1, Number(b[3])));
  if (x1 <= x0 || y1 <= y0) return '';
  const left = x0 * 100, top = y0 * 100, width = (x1 - x0) * 100, height = (y1 - y0) * 100;
  return `<div class="box-overlay ${selected ? 'selected' : ''}" style="left:${left}%;top:${top}%;width:${width}%;height:${height}%">
    <span class="box-label">${escapeHtml(label)}</span>
  </div>`;
}

function renderViewer() {
  const run = state.activeRun;
  const detail = state.resultDetail;
  const viewer = $('#viewer');
  const qsVisible = visibleQuestions();
  const q = qsVisible.find(x => x.id === state.selectedQuestionId) || qsVisible[0];
  if (!q || !detail) {
    viewer.innerHTML = '<div class="viewer-empty muted">选择左侧题目查看定位与裁剪图</div>';
    return;
  }
  const qIndex = qsVisible.findIndex(x => x.id === q.id);
  const pagesMeta = new Map((detail.pages || []).map(p => [Number(p.page_order), p]));
  const fragPages = [...new Set((q.fragments || []).map(f => Number(f.page)))].sort((a, b) => a - b);
  const allQs = run.questions || [];
  const pageBlocks = fragPages.map(pageNo => {
    const pm = pagesMeta.get(pageNo);
    if (!pm) return `<div class="viewer-page-block"><div class="viewer-page-label">第 ${pageNo} 页（当前任务中无对应页面）</div></div>`;
    let boxes = '';
    if (state.showAllBoxes) {
      for (const other of allQs) {
        for (const frag of (other.fragments || [])) {
          if (Number(frag.page) === pageNo && other.id !== q.id) {
            boxes += boxHtml(frag, false, `题${other.question_no || other.sort_order}`);
          }
        }
      }
    }
    for (const frag of (q.fragments || [])) {
      if (Number(frag.page) === pageNo) {
        boxes += boxHtml(frag, true, `Q${q.question_no || q.sort_order}`);
      }
    }
    return `
      <div class="viewer-page-block">
        <div class="viewer-page-label">第 ${pageNo} 页（全局页序）${fragPages.length > 1 ? ' · 多片段定位' : ''}</div>
        <div class="page-overlay-wrap">
          <img src="${escapeHtml(pm.preview_url)}" alt="第 ${pageNo} 页原图" />
          ${boxes}
        </div>
      </div>`;
  }).join('');

  const cropBox = q.crop_url ? `
    <div class="viewer-card viewer-crop-card">
      <div class="viewer-card-head">
        <h4>题目裁剪图 · Q${escapeHtml(q.question_no || q.sort_order)}</h4>
        <button class="btn btn-ghost btn-sm" onclick="openLightbox('${escapeHtml(q.crop_url)}')">查看大图</button>
      </div>
      <img class="viewer-crop" src="${escapeHtml(q.crop_url)}" alt="Q${escapeHtml(q.question_no || q.sort_order)} 裁剪图" onclick="openLightbox('${escapeHtml(q.crop_url)}')" />
    </div>` : '';

  const pagesBox = `
    <div class="viewer-card">
      <div class="viewer-card-head">
        <h4>原页定位</h4>
        <span class="muted small">第 ${escapeHtml(fragPages.join(', '))} 页 · ${(q.fragments || []).length} 个片段</span>
      </div>
      ${pageBlocks || '<div class="muted">无坐标片段</div>'}
    </div>`;

  viewer.innerHTML = `
    <div class="viewer-toolbar">
      <div class="viewer-current">
        <span class="viewer-q-no">Q${escapeHtml(q.question_no || q.sort_order)}</span>
        <span class="muted small">第 ${escapeHtml(fragPages.join(', '))} 页</span>
      </div>
      <div class="viewer-nav">
        <button class="btn btn-ghost btn-sm" onclick="stepQuestion(-1)" ${qIndex <= 0 ? 'disabled' : ''}>← 上一题</button>
        <span class="viewer-index">${qIndex + 1} / ${qsVisible.length}</span>
        <button class="btn btn-ghost btn-sm" onclick="stepQuestion(1)" ${qIndex >= qsVisible.length - 1 ? 'disabled' : ''}>下一题 →</button>
      </div>
    </div>
    <div class="viewer-body">
      ${cropBox}
      ${pagesBox}
    </div>`;
}

/* ---------- full-page gallery: original pages / annotated pages ---------- */
function galleryBoxHtml(frag, label) {
  const b = frag.bbox_norm || [];
  if (b.length !== 4) return '';
  const x0 = Math.max(0, Math.min(1, Number(b[0])));
  const y0 = Math.max(0, Math.min(1, Number(b[1])));
  const x1 = Math.max(0, Math.min(1, Number(b[2])));
  const y1 = Math.max(0, Math.min(1, Number(b[3])));
  if (x1 <= x0 || y1 <= y0) return '';
  return `<div class="gallery-box" style="left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100}%;height:${(y1 - y0) * 100}%">
    <span class="gallery-box-label">${escapeHtml(label)}</span>
  </div>`;
}

function openPageGallery(withBoxes) {
  const detail = state.resultDetail;
  const pages = ((detail && detail.pages) || []).slice()
    .sort((a, b) => Number(a.page_order) - Number(b.page_order));
  if (!pages.length) { toast('当前任务没有可查看的原页图片', true); return; }
  state.pageGallery = { pages, withBoxes: !!withBoxes, mode: withBoxes ? 'pred' : 'origin', index: 0 };
  renderPageGallery();
}

async function openReferenceGallery() {
  const detail = state.resultDetail;
  const task = detail && detail.task;
  if (!task) return;
  const pages = ((detail && detail.pages) || []).slice()
    .sort((a, b) => Number(a.page_order) - Number(b.page_order));
  if (!pages.length) { toast('当前任务没有可查看的原页图片', true); return; }
  try {
    const ref = await api(`/api/tasks/${task.id}/reference`);
    if (!ref || !ref.available) {
      toast((ref && ref.message) || '该任务没有标准标注', true);
      return;
    }
    state.pageGallery = { pages, reference: ref, mode: 'reference', withBoxes: true, index: 0, selectedKey: null };
    renderPageGallery();
  } catch (e) {
    toast(`加载标准标注失败: ${e.message}`, true);
  }
}

function referenceQuestionKeys(refQuestions) {
  const cnt = {};
  return (refQuestions || []).map(q => {
    const n = String(q.number);
    const occ = cnt[n] || 0;
    cnt[n] = occ + 1;
    return { key: `${n}-${occ}`, number: n, occurrence: occ, question: q };
  });
}

function referenceBoxHtml(frag, page, label, active = false, key = '') {
  const W = Number(page.width) || 0;
  const H = Number(page.height) || 0;
  if (!W || !H || !frag.bbox || frag.bbox.length !== 4) return '';
  const x0 = Math.max(0, Math.min(1, Number(frag.bbox[0]) / W));
  const y0 = Math.max(0, Math.min(1, Number(frag.bbox[1]) / H));
  const x1 = Math.max(0, Math.min(1, Number(frag.bbox[2]) / W));
  const y1 = Math.max(0, Math.min(1, Number(frag.bbox[3]) / H));
  if (x1 <= x0 || y1 <= y0) return '';
  return `<div class="gallery-box ref-box ${active ? 'selected' : ''}" data-qkey="${escapeHtml(key)}" style="left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100}%;height:${(y1 - y0) * 100}%">
    <span class="gallery-box-label">${escapeHtml(label)}</span>
  </div>`;
}

function selectReferenceQuestion(key) {
  const g = state.pageGallery;
  if (!g || g.mode !== 'reference') return;
  if (g.selectedKey === key) {
    g.selectedKey = null;
    renderPageGallery();
    return;
  }
  g.selectedKey = key;
  const refQs = (g.reference && g.reference.questions) || [];
  const item = referenceQuestionKeys(refQs).find(x => x.key === key);
  const firstFrag = item && (item.question.fragments || [])[0];
  if (firstFrag) {
    const idx = g.pages.findIndex(p => Number(p.page_order) === Number(firstFrag.page));
    if (idx >= 0) g.index = idx;
  }
  renderPageGallery();
}

function closePageGallery() {
  state.pageGallery = null;
  const el = $('#pageGallery');
  if (el) el.remove();
}

function stepPageGallery(delta) {
  const g = state.pageGallery;
  if (!g) return;
  const next = g.index + delta;
  if (next < 0 || next >= g.pages.length) return;
  g.index = next;
  renderPageGallery();
}

function renderPageGallery() {
  const g = state.pageGallery;
  if (!g) return;
  let root = $('#pageGallery');
  if (root) root.remove();
  const page = g.pages[g.index];
  const pageNo = Number(page.page_order);
  let boxes = '';
  const isRef = g.mode === 'reference';
  let refSide = '';
  let selectedItem = null;
  if (isRef) {
    const refQs = (g.reference && g.reference.questions) || [];
    const refItems = referenceQuestionKeys(refQs);
    let sideHtml = '';
    for (const item of refItems) {
      const q = item.question;
      const frags = q.fragments || [];
      const pagesText = [...new Set(frags.map(f => f.page))].join(', ');
      const active = g.selectedKey === item.key;
      if (active) selectedItem = { ...item, pagesText };
      sideHtml += `<button type="button" class="ref-question-item ${active ? 'active' : ''}" onclick="selectReferenceQuestion('${escapeHtml(item.key)}')">
        <span class="ref-question-no">Q${escapeHtml(item.number)}${item.occurrence ? ` <small>#${item.occurrence + 1}</small>` : ''}</span>
        <span class="ref-question-meta">${frags.length} 片 · 第 ${escapeHtml(pagesText)} 页</span>
      </button>`;
      for (const frag of frags) {
        if (Number(frag.page) !== pageNo) continue;
        boxes += referenceBoxHtml(frag, page, `Q${item.number}`, false, item.key);
      }
    }
    refSide = `<aside class="ref-question-side">
      <div class="ref-question-side-head">
        <span>逐题标准标注</span>
        <span class="ref-question-count">${refItems.length} 题</span>
      </div>
      ${g.selectedKey ? '<button type="button" class="ref-clear-selected" onclick="selectReferenceQuestion(\'' + escapeHtml(g.selectedKey) + '\')">返回整页</button>' : ''}
      <div class="ref-question-list">${sideHtml}</div>
    </aside>`;
  } else if (g.withBoxes) {
    for (const q of (state.activeRun && state.activeRun.questions) || []) {
      for (const frag of (q.fragments || [])) {
        if (Number(frag.page) !== pageNo) continue;
        boxes += galleryBoxHtml(frag, `Q${q.question_no || q.sort_order}`);
      }
    }
  }
  const boxCount = (boxes.match(/class="gallery-box/g) || []).length;
  const modeTitle = isRef ? '标准标注（绿框）' : (g.withBoxes ? '识别结果标注（红框）' : '原图');
  const boxLabel = isRef ? '标准标注框' : '识别框';
  const zoomMode = isRef && selectedItem;
  const zoomUrl = zoomMode
    ? `/api/tasks/${g.reference.task_id}/reference/crop?question_no=${encodeURIComponent(selectedItem.number)}&occurrence=${selectedItem.occurrence || 0}&v=20261225a`
    : '';
  root = document.createElement('div');
  root.id = 'pageGallery';
  root.className = 'page-gallery';
  root.innerHTML = `
    <div class="page-gallery-bar">
      <div class="page-gallery-title">
        ${zoomMode ? `Q${escapeHtml(selectedItem.number)} 标准标注放大图` : modeTitle}
        <span class="page-gallery-meta">${zoomMode
          ? `第 ${escapeHtml(selectedItem.pagesText)} 页 · ${selectedItem.question.fragments.length} 片${g.reference.raw_task ? ` · ${escapeHtml(g.reference.raw_task)}` : ''}`
          : `第 ${escapeHtml(pageNo)} 页 · ${g.index + 1} / ${g.pages.length}${g.withBoxes ? ` · 本页 ${boxCount} 个${boxLabel}` : ''}${isRef && g.reference.raw_task ? ` · ${escapeHtml(g.reference.raw_task)}` : ''}`}
        </span>
      </div>
      <button type="button" class="page-gallery-close" onclick="closePageGallery()" title="关闭">✕</button>
    </div>
    <div class="page-gallery-main">
      ${refSide}
      ${zoomMode ? `
      <div class="page-gallery-stage">
        <div class="page-gallery-canvas ref-zoom-canvas">
          <div class="ref-zoom-title">Q${escapeHtml(selectedItem.number)} <span>标准标注绿框 · 放大展示</span></div>
          <img class="ref-zoom-img" src="${escapeHtml(zoomUrl)}" alt="Q${escapeHtml(selectedItem.number)} 标准标注放大图" />
        </div>
      </div>` : `
      <div class="page-gallery-stage">
        <button type="button" class="page-gallery-nav" onclick="stepPageGallery(-1)" ${g.index <= 0 ? 'disabled' : ''} title="上一张">‹</button>
        <div class="page-gallery-canvas">
          <div class="page-gallery-overlay-wrap">
            <img src="${escapeHtml(page.preview_url)}" alt="第 ${escapeHtml(pageNo)} 页原图" />
            ${boxes}
          </div>
        </div>
        <button type="button" class="page-gallery-nav" onclick="stepPageGallery(1)" ${g.index >= g.pages.length - 1 ? 'disabled' : ''} title="下一张">›</button>
      </div>`}
    </div>
    <div class="page-gallery-hint">${zoomMode ? '点击左侧其他题目切换放大图 · 点击“返回整页”查看整页标注' : `← / → 切换图片 · Esc 关闭${isRef ? ' · 点击左侧题目放大查看该题标准标注' : ''}`}</div>`;
  root.onclick = (e) => { if (e.target === root) closePageGallery(); };
  document.body.appendChild(root);
  if (isRef) {
    const activeSide = root.querySelector('.ref-question-item.active');
    if (activeSide) activeSide.scrollIntoView({ block: 'nearest' });
  }
}

/* ---------- one-click strict evaluation (+ optional LLM judge) ---------- */
const EVAL_REASON_LABELS = {
  missing_pred_question: '预测缺失该题',
  extra_pred_question: '预测多出该题',
  fragment_count_mismatch: '片段数不一致',
  page_sequence_mismatch: '页序不一致',
  ink_diff: '墨迹差异',
};

function evalReasonText(reasons) {
  return (reasons || []).map(r => EVAL_REASON_LABELS[r] || r).join('、');
}

function evalVerdictPill(v) {
  if (v === 'pass') return '<span class="eval-pill pass">LLM pass</span>';
  if (v === 'fail') return '<span class="eval-pill fail">LLM fail</span>';
  return '<span class="eval-pill pending">未判定</span>';
}

function renderEvalFlagsHtml(res) {
  const flags = (res && res.flags) || [];
  if (!flags.length) return '<div class="eval-empty">严格评测全部通过，无未通过项</div>';
  const llmRows = (res.llm && res.llm.judged) || [];
  const llmMap = new Map();
  for (const r of llmRows) llmMap.set(`${r.question_no}-${r.occurrence || 0}`, r);
  return `<div class="eval-flag-list">${flags.map(fl => {
    const rr = llmMap.get(`${fl.question_no}-${fl.occurrence || 0}`);
    const fragRows = (fl.fragments || []).filter(f => f.miss_px != null).map(f =>
      `<li>第 ${escapeHtml(f.page)} 页 · miss ${fmtNum(f.miss_px)} px · extra ${fmtNum(f.extra_px)} px</li>`).join('');
    return `<div class="eval-flag-card">
      <div class="eval-flag-head">
        <span class="eval-qno">Q${escapeHtml(fl.question_no)}${fl.occurrence ? `（同号第 ${fl.occurrence + 1} 个）` : ''}</span>
        <span class="eval-reasons">${escapeHtml(evalReasonText(fl.reasons))}</span>
        ${rr ? evalVerdictPill(rr.verdict) : ''}
      </div>
      ${fragRows ? `<ul class="eval-frag-list">${fragRows}</ul>` : ''}
      ${rr ? `<div class="eval-llm-row">LLM：${escapeHtml(rr.category || '—')} · 置信度 ${escapeHtml(rr.confidence || '—')} · ${escapeHtml(rr.reason || rr.parse_error || '')}${rr.source === 'rule' ? '（规则直接判 fail，未调用 LLM）' : ''}</div>` : ''}
    </div>`;
  }).join('')}</div>`;
}

function evalComparePane(runId, q, side) {
  const occ = q.occurrence || 0;
  const isRef = side === 'ref';
  const label = isRef ? '标准标注' : '我们的结果';
  const tag = isRef ? '<span class="compare-tag ref">标准</span>' : '<span class="compare-tag pred">预测</span>';
  if (isRef && q.type === 'extra_pred') {
    return `<figure class="eval-compare-pane"><figcaption>${tag}${label}</figcaption><div class="eval-compare-placeholder">标准标注中无此题</div></figure>`;
  }
  if (!isRef && q.type === 'missing_pred') {
    return `<figure class="eval-compare-pane"><figcaption>${tag}${label}</figcaption><div class="eval-compare-placeholder">我们的结果中缺少该题</div></figure>`;
  }
  const url = `/api/runs/${runId}/compare?question_no=${encodeURIComponent(q.question_no)}&occurrence=${occ}&side=${side}&v=20261225a`;
  return `<figure class="eval-compare-pane">
    <figcaption>${tag}${label}</figcaption>
    <div class="eval-compare-body" data-src="${url}">
      <span class="compare-loading">展开后加载…</span>
    </div>
  </figure>`;
}

function renderEvalQuestionList(res) {
  const qs = (res && res.question_results) || [];
  if (!qs.length) return '';
  const llmRows = (res.llm && res.llm.judged) || [];
  const llmMap = new Map();
  for (const r of llmRows) llmMap.set(`${r.question_no}-${r.occurrence || 0}`, r);
  const runId = res.run_id;
  return `<div class="eval-question-list">${qs.map(q => {
    const occ = q.occurrence || 0;
    const rr = llmMap.get(`${q.question_no}-${occ}`);
    const statusText = q.passed ? '<span class="eval-pill pass">严格通过</span>'
      : `<span class="eval-pill fail">严格未通过</span><span class="eval-reasons">${escapeHtml(evalReasonText(q.reasons))}</span>`;
    const diff = q.passed ? '' : `<span class="eval-mini-diff">miss ${fmtNum(q.miss_px || 0)} px · extra ${fmtNum(q.extra_px || 0)} px</span>`;
    const llmLine = rr ? `<div class="eval-llm-row">LLM：${escapeHtml(rr.category || '—')} · ${escapeHtml(rr.confidence || '—')} · ${escapeHtml(rr.reason || rr.parse_error || '')}</div>` : '';
    return `<details class="eval-question-row ${q.passed ? '' : 'flagged'}" ontoggle="loadEvalCompare(this)">
      <summary class="eval-question-summary">
        <span class="eval-qno">Q${escapeHtml(q.question_no)}${occ ? `（同号第 ${occ + 1} 个）` : ''}</span>
        ${statusText}
        ${diff}
        ${rr ? evalVerdictPill(rr.verdict) : ''}
        <span class="eval-expand-hint">展开对比</span>
      </summary>
      <div class="eval-question-body">
        <div class="eval-compare-grid">
          ${evalComparePane(runId, q, 'ref')}
          ${evalComparePane(runId, q, 'pred')}
        </div>
        ${llmLine}
      </div>
    </details>`;
  }).join('')}</div>`;
}

function loadEvalCompare(details) {
  if (!details.open || details.dataset.loaded) return;
  details.dataset.loaded = '1';
  for (const body of details.querySelectorAll('.eval-compare-body[data-src]')) {
    const img = new Image();
    img.alt = '题目裁剪对比';
    img.onload = () => { body.innerHTML = ''; body.appendChild(img); };
    img.onerror = () => { body.innerHTML = '<div class="eval-compare-placeholder">没有可展示的裁剪图</div>'; };
    img.src = body.dataset.src;
  }
}

function renderEvalDetailHtml(res, meta) {
  if (!res) return '';
  if (res.available === false) {
    return `<div class="eval-empty">${escapeHtml(res.message || meta?.error || '评测不可用')}</div>`;
  }
  const s = res.summary || {};
  const llm = res.llm || {};
  const llmCard = llm.enabled ? `
    <div class="eval-card"><div class="eval-card-label">LLM 复核</div>
      <div class="eval-card-value">${llm.error ? escapeHtml(llm.error) : `${fmtNum(llm.pass)} pass / ${fmtNum(llm.fail)} fail${llm.errors ? ` / ${fmtNum(llm.errors)} 失败` : ''}`}</div>
      <div class="eval-card-sub">${llm.used != null ? `调用 ${fmtNum(llm.used)} 次 · ${escapeHtml(llm.model || 'deepseek-flash')}` : ''}</div>
    </div>` : '';
  return `
    <div class="eval-summary-strip">
      <div class="eval-card ${s.fully_passed ? 'pass' : 'flag'}"><div class="eval-card-label">严格通过</div>
        <div class="eval-card-value">${fmtNum(s.passed)} / ${fmtNum(s.total_ref_questions)}</div>
        <div class="eval-card-sub">题目完全匹配（0 容差）</div>
      </div>
      <div class="eval-card"><div class="eval-card-label">严格通过率</div>
        <div class="eval-card-value">${Number(s.pass_rate || 0).toFixed(2)}%</div>
        <div class="eval-card-sub">预测共 ${fmtNum(s.pred_questions)} 题</div>
      </div>
      <div class="eval-card ${s.flagged ? 'flag' : 'pass'}"><div class="eval-card-label">严格未通过</div>
        <div class="eval-card-value">${fmtNum(s.flagged)}</div>
        <div class="eval-card-sub">缺失 ${fmtNum(s.missing_pred_questions)} · 多出 ${fmtNum(s.extra_pred_questions)}</div>
      </div>
      ${llmCard}
    </div>
    <div class="eval-section-title">逐题结果 <span class="eval-section-sub">点击任意题目展开：左侧标准标注（绿框），右侧我们的结果（红框）</span></div>
    ${renderEvalQuestionList(res)}`;
}

function evalMetaLine(meta) {
  if (!meta) return '';
  const parts = [];
  if (meta.strategy_label || meta.strategy) parts.push(meta.strategy_label || meta.strategy);
  if (meta.run_id) parts.push(`#${meta.run_id}`);
  if (meta.status) parts.push(meta.status === 'completed' ? '完成' : meta.status);
  if (meta.duration_ms != null) parts.push(fmtMs(meta.duration_ms));
  return parts.join(' · ');
}

function updateEvalButtonState() {
  const ctx = state.evaluation;
  const btn = $('#evalStartBtn');
  const toggle = $('#evalLlmToggle');
  if (!ctx || !btn || !toggle) return;
  const llm = !!toggle.checked;
  if (ctx.running) {
    btn.disabled = true;
    btn.textContent = llm ? 'LLM 复核中…' : '评测中…';
    return;
  }
  if (ctx.mode === 'collection') {
    btn.disabled = false;
    btn.textContent = llm ? '开始评测（复用缓存 + LLM 复核）' : '开始评测（复用缓存）';
    return;
  }
  const res = ctx.cached && ctx.cached.result;
  if (!res) {
    btn.disabled = false;
    btn.textContent = llm ? '开始评测（含 LLM 复核）' : '开始严格评测';
    return;
  }
  if (res.available === false) {
    btn.disabled = true;
    btn.textContent = '无可评测的标准标注';
    return;
  }
  const s = res.summary || {};
  const llmRes = res.llm || {};
  if (!llm) {
    btn.disabled = true;
    btn.textContent = '严格评测已完成（复用缓存）';
    return;
  }
  if (llmRes.enabled && !llmRes.error) {
    btn.disabled = true;
    btn.textContent = 'LLM 复核已完成（复用缓存）';
    return;
  }
  if ((s.flag_count || 0) === 0 && (s.extra_pred_questions || 0) === 0) {
    btn.disabled = true;
    btn.textContent = '严格已全部通过，无需 LLM 复核';
    return;
  }
  btn.disabled = false;
  btn.textContent = '对严格未通过项执行 LLM 复核';
}

function showEvaluationRecord(ev) {
  const wrap = $('#evalResult');
  const progress = $('#evalProgress');
  if (!wrap || !ev) return;
  if (ev.status === 'pending' || ev.status === 'running') {
    progress.classList.remove('hidden');
    progress.textContent = ev.llm_enabled ? 'LLM 复核进行中（仅复核严格未通过项，可能需要数十秒）…' : '严格评测进行中…';
    if (ev.result) wrap.innerHTML = `<div class="eval-meta-line">${escapeHtml(evalMetaLine(ev))}</div>${renderEvalDetailHtml(ev.result, ev)}`;
    return;
  }
  progress.classList.add('hidden');
  wrap.innerHTML = `<div class="eval-meta-line">${escapeHtml(evalMetaLine(ev))} · ${escapeHtml(fmtTime(ev.finished_at || ev.created_at))}</div>`
    + (ev.status === 'failed' ? `<div class="error-box">${escapeHtml(ev.error || '评测失败')}</div>` : renderEvalDetailHtml(ev.result, ev));
}

async function openEvaluateModal(mode) {
  if (mode === 'collection') {
    const c = state.currentCollection;
    if (!c) { toast('请先进入任务集合', true); return; }
    state.evaluation = { mode: 'collection', collectionId: c.id, token: Date.now(), running: false };
    $('#evalModalTitle').textContent = `一键评测 · ${c.name}`;
    $('#evalTitleHint').textContent = '对集合内每个任务的最新一次成功解析结果进行评测（仅 Task1–Task99 有标准标注；已有严格评测会复用缓存）';
    $('#evalTargetHint').textContent = '评测支持任务集合级别：逐任务输出严格通过数；LLM 默认关闭，可勾选开启（仅对缓存中尚未复核的严格未通过题调用）。';
  } else {
    const run = state.activeRun;
    const detail = state.resultDetail;
    if (!run || !detail || !detail.task) { toast('请先打开一个解析结果', true); return; }
    if (run.status !== 'success') { toast('当前结果尚未解析成功，无法评测', true); return; }
    state.evaluation = { mode: 'run', runId: run.id, taskId: detail.task.id, token: Date.now(), running: false, cached: null };
    $('#evalModalTitle').textContent = `一键评测 · ${detail.task.name || ''}`;
    $('#evalTitleHint').textContent = '严格评测与 LLM 复核分为两个阶段：严格评测结果会缓存复用，需要时可在同一份结果上继续 LLM 复核';
    $('#evalTargetHint').textContent = `当前结果：${currentRunSummary(run)}`;
  }
  const toggle = $('#evalLlmToggle');
  toggle.checked = false;
  toggle.onchange = updateEvalButtonState;
  $('#evalProgress').classList.add('hidden');
  $('#evalProgress').textContent = '';
  $('#evalResult').innerHTML = '';
  updateEvalButtonState();
  openModal('#evalModal');
  if (mode !== 'run') return;
  const ctx = state.evaluation;
  try {
    const evs = await api(`/api/runs/${ctx.runId}/evaluations`);
    if (state.evaluation !== ctx) return;
    const cached = (evs || []).find(e => e.status === 'pending' || e.status === 'running')
      || (evs || []).find(e => e.status === 'completed' && e.result && e.result.available !== false)
      || (evs || []).find(e => e.result);
    if (cached) {
      ctx.cached = cached;
      showEvaluationRecord(cached);
      if (cached.status === 'pending' || cached.status === 'running') {
        ctx.running = true;
        updateEvalButtonState();
        pollEvaluation(cached.id, ctx, !!cached.llm_enabled);
      } else {
        updateEvalButtonState();
      }
    } else {
      updateEvalButtonState();
    }
  } catch (e) {
    updateEvalButtonState();
  }
}

async function startEvaluation() {
  const ctx = state.evaluation;
  if (!ctx) return;
  const llm = !!$('#evalLlmToggle').checked;
  const progress = $('#evalProgress');
  progress.classList.remove('hidden');
  progress.textContent = '正在提交评测任务…';
  ctx.running = true;
  updateEvalButtonState();
  try {
    if (ctx.mode === 'collection') {
      const batch = await api(`/api/collections/${ctx.collectionId}/evaluate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ llm }),
      });
      progress.textContent = `已提交 ${batch.count} 个任务的评测（复用缓存 ${batch.reused || 0} 个）…`;
      await pollEvaluationBatch(batch.batch_id, ctx, llm);
    } else {
      const ev = await api(`/api/runs/${ctx.runId}/evaluate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ llm }),
      });
      ctx.cached = ev;
      if (ev.status === 'pending' || ev.status === 'running') {
        await pollEvaluation(ev.id, ctx, llm);
      } else {
        ctx.running = false;
        showEvaluationRecord(ev);
        updateEvalButtonState();
      }
    }
  } catch (e) {
    ctx.running = false;
    progress.textContent = `评测失败：${e.message}`;
    updateEvalButtonState();
  }
}

async function pollEvaluation(evalId, ctx, llm) {
  while (state.evaluation === ctx) {
    const ev = await api(`/api/evaluations/${evalId}`);
    ctx.cached = ev;
    showEvaluationRecord(ev);
    if (ev.status === 'pending' || ev.status === 'running') {
      await sleep(800);
      continue;
    }
    ctx.running = false;
    updateEvalButtonState();
    return;
  }
}

function renderBatchEvalHtml(batch) {
  const rows = batch.items || [];
  return `<div class="eval-batch-list">${rows.map(it => {
    const s = it.result && it.result.summary || {};
    const llm = it.result && it.result.llm || {};
    const statusText = it.status === 'pending' ? '排队中' : it.status === 'running' ? '评测中…' : it.status === 'completed' ? '完成' : it.status === 'unavailable' ? '无标准标注' : '失败';
    const head = `<div class="eval-batch-row">
      <span class="eval-batch-task">${escapeHtml(it.task_name || `任务 #${it.task_id}`)}</span>
      <span class="eval-batch-method">${escapeHtml(it.strategy_label || it.strategy || `run #${it.run_id}`)}</span>
      <span class="eval-batch-status">${statusText}</span>
      <span class="eval-batch-score">${it.status === 'completed' ? `严格 ${fmtNum(s.passed)}/${fmtNum(s.total_ref_questions)} (${Number(s.pass_rate || 0).toFixed(1)}%)` : (it.error || '')}</span>
      <span class="eval-batch-llm">${llm.enabled && it.status === 'completed' && !llm.error ? `LLM ${fmtNum(llm.pass)} pass / ${fmtNum(llm.fail)} fail` : (llm.error || '')}</span>
    </div>`;
    if (it.status === 'completed' && it.result && (it.result.question_results || []).length) {
      return `<div class="eval-batch-item">${head}<details class="eval-batch-details"><summary>逐题结果（点击题目展开对比）</summary>${renderEvalQuestionList(it.result)}</details></div>`;
    }
    return `<div class="eval-batch-item">${head}</div>`;
  }).join('')}</div>`;
}

async function pollEvaluationBatch(batchId, ctx, llm) {
  const wrap = $('#evalResult');
  const progress = $('#evalProgress');
  while (state.evaluation === ctx) {
    const batch = await api(`/api/evaluation-batches/${batchId}`);
    wrap.innerHTML = renderBatchEvalHtml(batch);
    const doneItems = (batch.items || []).filter(it => it.status === 'completed');
    const sumPass = doneItems.reduce((a, it) => a + Number(it.result?.summary?.passed || 0), 0);
    const sumTotal = doneItems.reduce((a, it) => a + Number(it.result?.summary?.total_ref_questions || 0), 0);
    progress.textContent = batch.finished
      ? `评测完成：${batch.total} 个任务，已完成 ${doneItems.length} 个，合计严格通过 ${sumPass}/${sumTotal}`
      : `评测中 ${batch.done}/${batch.total}${llm ? '（LLM 复核进行中）' : ''}…`;
    if (batch.finished) {
      wrap.insertAdjacentHTML('afterbegin', `<div class="eval-batch-total">合计：${doneItems.length} 个任务可评测 · 严格通过 ${sumPass}/${sumTotal}（${sumTotal ? (sumPass / sumTotal * 100).toFixed(2) : '0.00'}%）</div>`);
      ctx.running = false;
      updateEvalButtonState();
      return;
    }
    await sleep(1000);
  }
}

/* ---------- upload (one task: multiple ordered files) ---------- */
const UPLOAD_PICKER_ID = 'jsxst-upload-files';
const UPLOAD_PICKER_TYPES = [
  {
    description: '试卷文件（图片 / PDF）',
    accept: {
      'application/pdf': ['.pdf'],
      'image/jpeg': ['.jpg', '.jpeg'],
      'image/png': ['.png'],
      'image/webp': ['.webp'],
      'image/bmp': ['.bmp'],
      'image/tiff': ['.tif', '.tiff'],
    },
  },
];

function uploadTimestampName(date = new Date()) {
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}_${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}

async function pickUploadFiles() {
  if (typeof window.showOpenFilePicker !== 'function') {
    $('#uploadFiles').click();
    return;
  }
  try {
    const handles = await window.showOpenFilePicker({
      id: UPLOAD_PICKER_ID,
      multiple: true,
      types: UPLOAD_PICKER_TYPES,
    });
    state.uploadFiles = await Promise.all(handles.map((h) => h.getFile()));
    renderUploadPreview();
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    toast(`选择文件失败: ${e.message}`, true);
  }
}

function openUpload() {
  state.uploadFiles = [];
  openModal('#uploadModal');
  $('#uploadForm').reset();
  $('#uploadName').value = uploadTimestampName();
  $('#uploadFilePreview').innerHTML = '';
  $('#uploadStatus').textContent = '';
  const hint = $('#uploadCollectionHint');
  if (hint) hint.textContent = state.currentCollection
    ? `上传目标集合：${state.currentCollection.name}` : '未选择任务集合';
  renderUploadPreview();
  $('#uploadName').focus();
}
function closeUpload() {
  closeModal('#uploadModal');
}
function renderUploadPreview() {
  const files = state.uploadFiles || [];
  $('#uploadFilePreview').innerHTML = files.map((f, i) => `
    <div class="uf-item">${i + 1}. ${escapeHtml(f.name)}（${fmtBytes(f.size)}）</div>`).join('');
  const hint = $('#uploadPickHint');
  if (hint) hint.textContent = files.length
    ? `已选择 ${files.length} 个文件；第 1 个文件的页面排在最前，依次拼接`
    : '可上传多个 PDF / 图片；文件按选择顺序排列，第 i 个文件的内容排在第 i+1 个之前';
}

async function handleUploadSubmit(ev) {
  ev.preventDefault();
  const name = $('#uploadName').value.trim();
  const desc = $('#uploadDesc').value.trim();
  const files = state.uploadFiles.length ? state.uploadFiles : Array.from($('#uploadFiles').files || []);
  if (!name) { toast('请填写任务名称', true); return; }
  if (!files.length) { toast('请选择试卷文件', true); return; }
  if (!state.currentCollection) { toast('请先进入一个任务集合', true); return; }
  const fd = new FormData();
  fd.append('name', name);
  fd.append('description', desc);
  fd.append('collection_id', String(state.currentCollection.id));
  for (const f of files) fd.append('files', f, f.name);
  const btn = $('#uploadSubmitBtn');
  const statusEl = $('#uploadStatus');
  btn.disabled = true;
  statusEl.textContent = '正在上传并解析页面（PDF 需要逐页渲染）…';
  try {
    const detail = await api('/api/tasks', { method: 'POST', body: fd });
    closeUpload();
    await loadTasks();
    toast(`新任务已创建并排在最上面：${detail.task.name}（${detail.files.length} 个文件 · ${detail.task.page_count} 页）`);
  } catch (e) {
    statusEl.textContent = '';
    toast(`上传失败: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- batch upload: one PDF -> one task ---------- */
const BATCH_PICKER_ID = 'jsxst-batch-upload-files';
const BATCH_PICKER_TYPES = [
  { description: 'PDF 文件', accept: { 'application/pdf': ['.pdf'] } },
];

function openBatchUpload() {
  state.batchFiles = [];
  openModal('#batchUploadModal');
  $('#batchUploadForm').reset();
  $('#batchFilePreview').innerHTML = '';
  $('#batchStatus').textContent = '';
  const hint = $('#batchCollectionHint');
  if (hint) hint.textContent = state.currentCollection
    ? `上传目标集合：${state.currentCollection.name}` : '未选择任务集合';
  renderBatchPreview();
}
function closeBatchUpload() {
  closeModal('#batchUploadModal');
}
function batchSelectionError(files) {
  if (!files || !files.length) return null;
  const bad = files.find(f => !/\.pdf$/i.test(f.name));
  if (bad) return `批量上传只支持 PDF 文件：${bad.name}`;
  return null;
}
function renderBatchPreview() {
  const files = state.batchFiles || [];
  $('#batchFilePreview').innerHTML = files.map((f, i) => `
    <div class="uf-item">${i + 1}. ${escapeHtml(f.name)} → 任务「${escapeHtml(f.name.replace(/\.pdf$/i, ''))}」</div>`).join('');
  const hint = $('#batchPickHint');
  if (hint) hint.textContent = files.length
    ? `已选择 ${files.length} 个 PDF，将创建 ${files.length} 个独立任务`
    : '支持多选；下次会记住上次选择的文件夹';
}
async function pickBatchFiles() {
  if (typeof window.showOpenFilePicker !== 'function') {
    $('#batchFiles').click();
    return;
  }
  try {
    const handles = await window.showOpenFilePicker({
      id: BATCH_PICKER_ID,
      multiple: true,
      types: BATCH_PICKER_TYPES,
    });
    const picked = await Promise.all(handles.map((h) => h.getFile()));
    const err = batchSelectionError(picked);
    if (err) {
      state.batchFiles = [];
      renderBatchPreview();
      toast(err, true);
      return;
    }
    state.batchFiles = picked;
    renderBatchPreview();
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    toast(`选择文件失败: ${e.message}`, true);
  }
}
async function handleBatchSubmit(ev) {
  ev.preventDefault();
  const files = state.batchFiles.length ? state.batchFiles : Array.from($('#batchFiles').files || []);
  if (!files.length) { toast('请选择至少一个 PDF 文件', true); return; }
  const err = batchSelectionError(files);
  if (err) { toast(err, true); return; }
  if (!state.currentCollection) { toast('请先进入一个任务集合', true); return; }
  const fd = new FormData();
  fd.append('collection_id', String(state.currentCollection.id));
  for (const f of files) fd.append('files', f, f.name);
  const btn = $('#batchSubmitBtn');
  const statusEl = $('#batchStatus');
  btn.disabled = true;
  statusEl.textContent = `正在上传并创建 ${files.length} 个任务（PDF 逐页渲染）…`;
  try {
    const res = await api('/api/tasks/batch', { method: 'POST', body: fd });
    closeBatchUpload();
    await loadTasks();
    toast(`已批量创建 ${res.count} 个独立任务`);
  } catch (e) {
    statusEl.textContent = '';
    toast(`批量上传失败: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- delete confirm ---------- */
function resetConfirmButton(text, cls) {
  const btn = $('#confirmOkBtn');
  if (!btn) return;
  btn.textContent = text;
  btn.className = cls;
  btn.disabled = false;
}

function askDeleteTask(taskId) {
  const t = state.tasks.find(x => x.id === taskId);
  if (!t) return;
  state.pendingConfirmAction = 'delete-task';
  state.pendingDeleteTaskId = taskId;
  state.pendingDeleteCollectionId = null;
  $('#confirmTitle').textContent = '确认删除任务';
  $('#confirmMessage').textContent = `确定删除任务「${t.name}」吗？其文件、解析记录和运行产物将一并删除。`;
  resetConfirmButton('确认删除', 'btn btn-danger');
  openModal('#confirmModal');
}

function askDeleteCollection(collectionId) {
  const c = state.collections.find(x => x.id === collectionId);
  if (!c) return;
  state.pendingConfirmAction = 'delete-collection';
  state.pendingDeleteCollectionId = collectionId;
  state.pendingDeleteTaskId = null;
  $('#confirmTitle').textContent = '确认删除任务集合';
  $('#confirmMessage').textContent = `确定删除任务集合「${c.name}」吗？集合内 ${c.task_count} 个任务及其上传文件、解析记录和运行产物将一并删除，不可恢复。`;
  resetConfirmButton('确认删除', 'btn btn-danger');
  openModal('#confirmModal');
}

async function handleConfirmAction() {
  if (state.pendingConfirmAction === 'parse-collection') {
    const btn = $('#confirmOkBtn');
    btn.disabled = true;
    state.pendingConfirmAction = null;
    closeModal('#confirmModal');
    try {
      await startCollectionParse();
    } finally {
      btn.disabled = false;
    }
    return;
  }
  await confirmDeleteTask();
}

async function confirmDeleteTask() {
  const taskId = state.pendingDeleteTaskId;
  const collectionId = state.pendingDeleteCollectionId;
  if (taskId == null && collectionId == null) return;
  const btn = $('#confirmOkBtn');
  btn.disabled = true;
  try {
    if (collectionId != null) {
      const res = await api(`/api/collections/${collectionId}`, { method: 'DELETE' });
      state.pendingDeleteCollectionId = null;
      state.pendingConfirmAction = null;
      closeModal('#confirmModal');
      await loadCollections();
      toast(`任务集合已删除（含 ${res.deleted_tasks || 0} 个任务）`);
      return;
    }
    await api(`/api/tasks/${taskId}`, { method: 'DELETE' });
    state.pendingDeleteTaskId = null;
    state.pendingConfirmAction = null;
    closeModal('#confirmModal');
    await loadTasks();
    toast('任务已删除');
  } catch (e) {
    toast(`删除失败: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- lightbox ---------- */
function openLightbox(url) {
  const div = document.createElement('div');
  div.className = 'image-lightbox';
  div.innerHTML = `<img src="${escapeHtml(url)}" />`;
  div.onclick = () => div.remove();
  document.body.appendChild(div);
}

/* ---------- init ---------- */
document.addEventListener('DOMContentLoaded', () => {
  const modalCloseOnBackdrop = (sel) => {
    const m = $(sel);
    if (m) m.addEventListener('click', (e) => { if (e.target === m) closeModal(sel); });
  };
  modalCloseOnBackdrop('#uploadModal');
  modalCloseOnBackdrop('#batchUploadModal');
  modalCloseOnBackdrop('#paperModal');
  modalCloseOnBackdrop('#parseModal');
  modalCloseOnBackdrop('#resultModal');
  modalCloseOnBackdrop('#confirmModal');
  modalCloseOnBackdrop('#pricingModal');
  modalCloseOnBackdrop('#collectionModal');

  $('#collectionForm').addEventListener('submit', handleCollectionSubmit);

  $('#uploadForm').addEventListener('submit', handleUploadSubmit);
  $('#uploadPickBtn').addEventListener('click', pickUploadFiles);
  $('#uploadFiles').addEventListener('change', () => {
    state.uploadFiles = Array.from($('#uploadFiles').files || []);
    renderUploadPreview();
  });

  $('#batchUploadForm').addEventListener('submit', handleBatchSubmit);
  $('#batchPickBtn').addEventListener('click', pickBatchFiles);
  $('#batchFiles').addEventListener('change', () => {
    const picked = Array.from($('#batchFiles').files || []);
    const err = batchSelectionError(picked);
    if (err) {
      $('#batchFiles').value = '';
      state.batchFiles = [];
      renderBatchPreview();
      toast(err, true);
      return;
    }
    state.batchFiles = picked;
    renderBatchPreview();
  });

  $('#runParseBtn').addEventListener('click', startParse);
  $('#confirmOkBtn').addEventListener('click', handleConfirmAction);
  $('#showAllBoxes').onchange = (e) => { state.showAllBoxes = e.target.checked; renderViewer(); };

  document.addEventListener('keydown', (e) => {
    if (state.pageGallery) {
      if (e.key === 'Escape') { e.preventDefault(); closePageGallery(); return; }
      if (e.key === 'ArrowLeft') { e.preventDefault(); stepPageGallery(-1); return; }
      if (e.key === 'ArrowRight') { e.preventDefault(); stepPageGallery(1); return; }
    }
    if (e.key === 'Escape') {
      ['#uploadModal', '#batchUploadModal', '#paperModal', '#parseModal', '#historyModal', '#resultModal', '#confirmModal', '#pricingModal', '#collectionModal']
        .forEach(closeModal);
      $$('.image-lightbox').forEach(el => el.remove());
    }
  });
  loadHealth();
  restoreRoute();
});