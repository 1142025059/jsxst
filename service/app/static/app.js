/* jsxst frontend (vanilla JS, no build step) */

const state = {
  view: 'collections',
  collections: [],
  currentCollection: null,
  tasks: [],
  selectedTaskIds: new Set(),
  taskSelectAnchorId: null,
  paperDetail: null,
  parseDetail: null,
  parseTaskId: null,
  parseMode: 'task',
  parseCollectionId: null,
  parseCollectionName: '',
  parseCollectionTasks: [],
  parseStrategies: [],
  selectedStrategy: null,
  strategyConfigValues: {},
  strategyDetail: null,
  strategyDetailId: null,
  strategyPromptActive: null,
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
  annotation: null,
  annotationDrag: null,
  annotationSpaceDown: false,
  batchAnnotationFiles: [],
  evaluation: null,
  uploadFiles: [],
  uploadNameAuto: true,
  batchFiles: [],
  pendingDeleteTaskId: null,
  pendingDeleteTaskIds: [],
  pendingDeleteCollectionId: null,
  pendingConfirmAction: null,
  pricingRows: null,
  monitorTimer: null,
  monitorData: null,
  monitorPage: 1,
  monitorPageSize: 20,
  monitorRequestId: 0,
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
function fmtElapsedClock(ms) {
  const total = Math.max(0, Math.floor(Number(ms || 0) / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, '0');
  const ss = String(s).padStart(2, '0');
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}
function runStartMs(last) {
  if (!last) return 0;
  const iso = last.status === 'queued'
    ? (last.queued_at || last.started_at)
    : (last.started_at || last.queued_at);
  const t = iso ? Date.parse(iso) : 0;
  return Number.isFinite(t) && t > 0 ? t : 0;
}
function tickTaskElapsed() {
  $$('.task-elapsed').forEach(el => {
    const startMs = Number(el.dataset.startMs || 0);
    if (!startMs) return;
    el.textContent = fmtElapsedClock(Date.now() - startMs);
  });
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
  return status === 'success' ? '成功' : status === 'failed' ? '失败' : status === 'running' ? '运行中' : status === 'queued' ? '排队中' : status === 'invalidated' ? '已失效' : (status || '—');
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
  if (view !== 'monitor') stopMonitorAutoRefresh();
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
  } else if (view === 'monitor') {
    setRoute('#/monitor');
    setActiveNav('monitor');
    showView('monitorView');
    state.monitorPage = 1;
    await loadMonitor();
    if (state.view === 'monitor') startMonitorAutoRefresh();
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
  } else if (hash === '#/monitor') {
    await navigate('monitor');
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
function openUsageModal() {
  openModal('#usageModal');
}

function hyperParamRows(run) {
  const cfg = (run && run.config) || {};
  const meta = (run && run.meta) || {};
  const usage = (run && run.usage) || [];
  const modelsByOp = {};
  usage.forEach(u => { if (u && u.operation && !modelsByOp[u.operation]) modelsByOp[u.operation] = u.model || ''; });
  const rows = [['切题策略', run.strategy_label || run.strategy || '—']];
  const isWorkflow = run.strategy === 'workflow_7bad'
    || modelsByOp.page_line_ocr || cfg.ocr_split_accel !== undefined || cfg.deepseek_disable_thinking !== undefined;
  if (run.strategy === 'workflow2') {
    rows.push(['OCR 模型', 'qwen3.5-ocr']);
    rows.push(['调用方式', '每页 2 次：题目框识别 + 行定位（规则后处理，无 DeepSeek 分组/清洗）']);
    const ruleModes = [];
    if (meta.anchor_ink_pages) ruleModes.push(`题号锚点+墨迹包围盒 ${meta.anchor_ink_pages} 页`);
    if (meta.fallback_pages) ruleModes.push(`原始题框规则回退 ${meta.fallback_pages} 页`);
    if (ruleModes.length) rows.push(['规则切分路径', ruleModes.join('；')]);
    if (meta.raw_regions != null) rows.push(['原始题目框', `${meta.raw_regions} 个`]);
    if (meta.headers_excluded != null || meta.headers_trimmed != null || meta.footers_excluded != null) {
      const headers = meta.headers_excluded != null ? meta.headers_excluded : (meta.headers_trimmed || 0);
      const footers = meta.footers_excluded != null ? meta.footers_excluded : 0;
      const ignored = meta.non_question_lines_excluded || 0;
      const dropped = meta.dropped_header_only_regions ? `；丢弃纯标题框 ${meta.dropped_header_only_regions} 个` : '';
      const ignoredPart = ignored ? ` / 注意事项等说明 ${ignored} 行` : '';
      rows.push(['排除非题目内容', `大题标题 ${headers} 处 / 页码 ${footers} 处${ignoredPart}${dropped}`]);
    }
    if (meta.anchor_questions != null) rows.push(['题号锚点', `${meta.anchor_questions} 个`]);
    if (meta.boxes_split) rows.push(['拆分合并题框', `${meta.boxes_split} 个（原始题框回退）`]);
    if (meta.fragment_count != null) rows.push(['题目片段', `${meta.fragment_count} 个 / ${meta.question_count ?? run.question_count ?? '—'} 题`]);
  } else if (isWorkflow) {
    rows.push(['OCR 模型', modelsByOp.page_line_ocr || 'qwen3.5-ocr']);
    rows.push(['语义分组模型', modelsByOp.semantic_grouping || 'deepseek-flash']);
    rows.push(['VLM 清洗模型', modelsByOp.vlm_cleanup || 'deepseek-flash']);
    const thinking = cfg.deepseek_disable_thinking !== undefined
      ? !cfg.deepseek_disable_thinking
      : (cfg.deepseek_thinking !== undefined ? cfg.deepseek_thinking : meta.deepseek_thinking);
    rows.push(['DeepSeek 思考模式', thinking === undefined ? '—' : (thinking ? '开启' : '关闭')]);
    const split = cfg.ocr_split_accel !== undefined ? cfg.ocr_split_accel : meta.ocr_split_accel;
    rows.push(['OCR 分块加速', split === undefined ? '—' : (split ? '开启' : '关闭')]);
    if (split || meta.ocr_split_pages !== undefined) {
      const pages = meta.ocr_split_pages != null ? `${meta.ocr_split_pages} / ${run.total_pages ?? '—'} 页` : '—';
      rows.push(['OCR 实际分块页数', pages]);
    }
  } else if (run.strategy === 'tencent_async') {
    rows.push(['OCR / 切题接口', '腾讯云试卷切题 QuestionSplitJob']);
  } else if (run.strategy === 'aliyun_cut') {
    rows.push(['OCR / 切题接口', '阿里云百炼 EduTutor CutQuestions（同步单页）']);
    if (meta.image_hosting) {
      rows.push(['图片托管', meta.image_hosting === 'oss' ? '阿里云 OSS 临时签名 URL' : 'JSXST_PUBLIC_BASE_URL /media']);
    }
    if (meta.input_tokens != null || meta.output_tokens != null) {
      rows.push(['接口 Token 用量', `输入 ${meta.input_tokens ?? 0} / 输出 ${meta.output_tokens ?? 0}`]);
    }
  }
  Object.entries(cfg).forEach(([k, v]) => {
    if (k === 'deepseek_thinking' || k === 'deepseek_disable_thinking' || k === 'ocr_split_accel') return;
    rows.push([`配置 ${k}`, typeof v === 'boolean' ? (v ? '开启' : '关闭') : String(v)]);
  });
  return rows;
}

function openParamsModal() {
  const run = state.activeRun;
  if (!run) return;
  const rows = hyperParamRows(run);
  $('#paramsModalSummary').textContent = `#${run.id} · ${run.strategy_label || run.strategy || ''}`;
  $('#paramsModalBody').innerHTML = `
    <div class="usage-box">
      <table class="usage-table">
        <thead><tr><th>配置项</th><th>当前值</th></tr></thead>
        <tbody>${rows.map(([k, v]) => `<tr><td>${escapeHtml(k)}</td><td>${escapeHtml(v)}</td></tr>`).join('')}</tbody>
      </table>
    </div>`;
  openModal('#paramsModal');
}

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
    toast(`加载评测集失败: ${e.message}`, true);
  }
}

function collectionRowHtml(c) {
  const submitting = state.parsing && state.parsingCollectionId === c.id;
  const allParsed = c.task_count > 0 && c.parsed_count >= c.task_count;
  let status = '<span class="task-status-unparsed">未切题</span>';
  if (submitting) {
    status = `<div class="task-status"><span class="status-pill status-running">正在提交…</span><div class="task-last-meta">正在写入后台队列</div></div>`;
  } else if (allParsed) {
    status = `<div class="task-status"><span class="status-pill status-success">全部已切题</span><div class="task-last-meta">${c.parsed_count} / ${c.task_count} 个任务成功</div></div>`;
  } else if (c.parsed_count > 0) {
    status = `<div class="task-status"><span class="status-pill status-running">部分已切题</span><div class="task-last-meta">${c.parsed_count} / ${c.task_count} 个任务成功</div></div>`;
  }
  return `
    <div class="task-row collection-row" onclick="enterCollection(${c.id})" title="点击进入评测集">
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
        <button class="btn btn-danger-ghost btn-sm" onclick="askDeleteCollection(${c.id})" ${submitting ? 'disabled' : ''} title="${c.task_count ? '评测集内仍有任务，清空后才可删除' : '删除空评测集'}">删除</button>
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
    ? `共 ${count} 个评测集 · 按创建时间倒序`
    : '按创建时间倒序，点进评测集查看和管理任务';

  if (!count) {
    el.innerHTML = `
      <div class="empty-list-card">
        <h3>还没有评测集</h3>
        <p>先创建一个评测集，再在评测集里上传试卷或批量上传 PDF。</p>
        <div class="empty-actions">
          <button class="btn btn-primary" onclick="openCollectionModal()">＋ 新建评测集</button>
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
  if (!name) { toast('请填写评测集名称', true); return; }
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
    toast(`评测集「${created.name}」已创建`);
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
  state.selectedTaskIds = new Set();
  state.taskSelectAnchorId = null;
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
    const ids = new Set(state.tasks.map(t => t.id));
    state.selectedTaskIds = new Set(Array.from(state.selectedTaskIds).filter(id => ids.has(id)));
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
    return `<div class="task-status"><span class="task-status-unparsed">未切题</span></div>`;
  }
  if (last.status === 'queued' || last.status === 'running') {
    const startMs = runStartMs(last);
    const elapsedLabel = last.status === 'running' ? '已运行' : '已等待';
    const elapsedHtml = startMs
      ? `<span class="task-last-elapsed">${elapsedLabel} <span class="task-elapsed" data-start-ms="${startMs}">${fmtElapsedClock(Date.now() - startMs)}</span></span>`
      : `<span class="task-last-elapsed">${last.status === 'running' ? '运行中' : '排队中'}</span>`;
    return `<div class="task-status">
      ${statusPill(last.status)}
      <div class="task-last-meta">
        <span class="task-last-strategy">${escapeHtml(last.strategy_label || last.strategy)} · 运行 #${last.id}</span>
        ${elapsedHtml}
      </div>
    </div>`;
  }
  return `<div class="task-status">
    <button class="task-result-btn" onclick="openResultModal(${t.id})" title="查看各切题方案的最新结果">
      ${statusPill(last.status)}
      <span class="task-result-label">查看切题结果</span>
    </button>
  </div>`;
}

function selectedTasks() {
  const ids = state.selectedTaskIds || new Set();
  return (state.tasks || []).filter(t => ids.has(t.id));
}

function updateTaskSelectionUi() {
  const tasks = state.tasks || [];
  const ids = state.selectedTaskIds || new Set();
  $$('.task-check').forEach(cb => {
    const row = cb.closest('.task-item-row');
    const checked = ids.has(Number(cb.dataset.taskId));
    cb.checked = checked;
    if (row) row.classList.toggle('selected', checked);
  });
  const allBox = $('#selectAllTasks');
  if (allBox) {
    allBox.checked = tasks.length > 0 && tasks.every(t => ids.has(t.id));
    allBox.indeterminate = ids.size > 0 && ids.size < tasks.length;
  }
  const countEl = $('#taskSelectionCount');
  if (countEl) countEl.textContent = `已选 ${ids.size} 个任务`;
  const none = ids.size === 0;
  ['#batchParseBtn', '#batchEvalBtn', '#batchDeleteBtn'].forEach(sel => {
    const btn = $(sel);
    if (btn) btn.disabled = none;
  });
}

function applyTaskRangeSelection(taskId, checked, anchorId) {
  const tasks = state.tasks || [];
  const anchorIdx = tasks.findIndex(t => t.id === Number(anchorId));
  const targetIdx = tasks.findIndex(t => t.id === Number(taskId));
  if (anchorIdx < 0 || targetIdx < 0) return false;
  const lo = Math.min(anchorIdx, targetIdx);
  const hi = Math.max(anchorIdx, targetIdx);
  for (let i = lo; i <= hi; i++) {
    const id = tasks[i].id;
    if (checked) state.selectedTaskIds.add(id);
    else state.selectedTaskIds.delete(id);
  }
  return true;
}

function toggleTaskSelection(event, taskId, checkbox) {
  const id = Number(taskId);
  const checked = checkbox.checked;
  if (event && event.shiftKey && state.taskSelectAnchorId != null &&
      applyTaskRangeSelection(id, checked, state.taskSelectAnchorId)) {
    updateTaskSelectionUi();
    return;
  }
  if (checked) state.selectedTaskIds.add(id);
  else state.selectedTaskIds.delete(id);
  state.taskSelectAnchorId = id;
  updateTaskSelectionUi();
}

function onTaskRowClick(event, taskId) {
  if (!event.shiftKey) return;
  if (event.target.closest('button, input, a, label, .task-row-actions')) return;
  event.preventDefault();
  const id = Number(taskId);
  const anchorId = state.taskSelectAnchorId;
  if (anchorId != null && applyTaskRangeSelection(id, true, anchorId)) {
    updateTaskSelectionUi();
    return;
  }
  state.selectedTaskIds.add(id);
  state.taskSelectAnchorId = id;
  updateTaskSelectionUi();
}

function toggleSelectAllTasks(checked) {
  state.selectedTaskIds = new Set(checked ? (state.tasks || []).map(t => t.id) : []);
  state.taskSelectAnchorId = null;
  updateTaskSelectionUi();
}

function clearTaskSelection() {
  state.selectedTaskIds = new Set();
  state.taskSelectAnchorId = null;
  updateTaskSelectionUi();
}

function taskRowHtml(t) {
  const active = t.last_run && (t.last_run.status === 'queued' || t.last_run.status === 'running');
  const parseDisabled = active ? 'disabled' : '';
  const selected = (state.selectedTaskIds || new Set()).has(t.id);
  const annotationTitle = t.annotated
    ? `已标注 ${t.annotation_question_count || 0} 题 · ${t.annotation_source_name || '标注'}（点击查看/修改）`
    : '未标注 · 点击手动框选或从标注文件导入';
  return `
    <div class="task-row task-item-row ${selected ? 'selected' : ''}" onclick="onTaskRowClick(event, ${t.id})">
      <input type="checkbox" class="task-check" data-task-id="${t.id}" onclick="toggleTaskSelection(event, ${t.id}, this)" ${selected ? 'checked' : ''} title="勾选任务（按住 Shift 可范围选择）" />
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
        <button class="btn btn-sm ${t.annotated ? 'btn-annotate-done' : 'btn-annotate-none'}" onclick="openAnnotation(${t.id})" title="${escapeHtml(annotationTitle)}">标注</button>
        <button class="btn btn-ghost-blue btn-sm" onclick="openParseModal(${t.id})" ${parseDisabled}>切题</button>
        <button class="btn btn-danger-ghost btn-sm" onclick="askDeleteTask(${t.id})">删除</button>
      </div>
    </div>`;
}

function renderTaskList() {
  const el = $('#taskList');
  const count = state.tasks.length;
  renderTasksHeader();
  const selectionBar = $('#taskSelectionBar');
  if (selectionBar) selectionBar.classList.toggle('hidden', !count);

  if (!count) {
    el.innerHTML = `
      <div class="empty-list-card">
        <h3>当前评测集还没有任务</h3>
        <p>普通上传：多个 PDF / 图片混合都会归属同一个任务，文件顺序即页面顺序；批量上传：每个 PDF 会创建独立任务。</p>
        <div class="empty-actions">
          <button class="btn btn-ghost-blue" onclick="openBatchUpload()">＋ 批量上传 PDF</button>
          <button class="btn btn-primary" onclick="openUpload()">＋ 上传任务</button>
        </div>
      </div>`;
    updateTaskSelectionUi();
    return;
  }
  el.innerHTML = state.tasks.map(taskRowHtml).join('');
  tickTaskElapsed();
  updateTaskSelectionUi();
}

/* ---------- strategies info view ---------- */
async function loadStrategiesPage() {
  const el = $('#strategyInfoCards');
  el.innerHTML = '<div class="list-loading muted">加载中…</div>';
  try {
    const list = await api('/api/strategies');
    el.innerHTML = list.map(s => `
      <button type="button" class="strategy-info-card" onclick="openStrategyDetail('${escapeHtml(s.id)}')">
        <div class="strategy-info-card-top">
          <h3>${escapeHtml(s.name)} ${s.available ? '<span class="status-pill status-success">可用</span>' : '<span class="status-pill status-failed">缺少配置</span>'}</h3>
          <span class="strategy-info-open">查看工作流程与提示词 →</span>
        </div>
        ${s.available ? '' : `<div class="unavailable">缺少环境变量：${escapeHtml((s.missing_env || []).join(', '))}</div>`}
      </button>`).join('');
  } catch (e) {
    el.innerHTML = `<div class="empty-tip">加载切题策略失败：${escapeHtml(e.message)}</div>`;
  }
}

function strategyKindMeta(kind) {
  const map = {
    model: ['模型', 'model'],
    vlm: ['VLM', 'vlm'],
    mixed: ['规则 + VLM', 'mixed'],
    rule: ['规则', 'rule'],
    external: ['外部 API', 'external'],
  };
  return map[kind] || [kind || '步骤', 'rule'];
}

async function openStrategyDetail(strategyId) {
  state.strategyDetail = null;
  state.strategyDetailId = strategyId;
  state.strategyPromptActive = null;
  const nameEl = $('#strategyDetailName');
  const statusEl = $('#strategyDetailStatus');
  const descEl = $('#strategyDetailDesc');
  const metaEl = $('#strategyDetailMeta');
  const bodyEl = $('#strategyDetailBody');
  if (nameEl) nameEl.textContent = '加载中…';
  if (statusEl) statusEl.innerHTML = '';
  if (descEl) descEl.textContent = '';
  if (metaEl) metaEl.innerHTML = '';
  if (bodyEl) bodyEl.innerHTML = '<div class="list-loading muted">加载策略详情…</div>';
  openModal('#strategyDetailModal');
  try {
    const detail = await api(`/api/strategies/${encodeURIComponent(strategyId)}`);
    if (state.strategyDetailId !== strategyId) return;
    state.strategyDetail = detail;
    if (detail.prompts && detail.prompts.length) state.strategyPromptActive = detail.prompts[0].id;
    renderStrategyDetail();
  } catch (e) {
    closeModal('#strategyDetailModal');
    toast(`加载策略详情失败: ${e.message}`, true);
  }
}

function renderStrategyDetail() {
  const d = state.strategyDetail;
  if (!d) return;
  const nameEl = $('#strategyDetailName');
  const statusEl = $('#strategyDetailStatus');
  const descEl = $('#strategyDetailDesc');
  const metaEl = $('#strategyDetailMeta');
  const bodyEl = $('#strategyDetailBody');
  if (nameEl) nameEl.textContent = d.name || d.id || '';
  if (statusEl) {
    statusEl.innerHTML = d.available
      ? '<span class="status-pill status-success">可用</span>'
      : '<span class="status-pill status-failed">缺少配置</span>';
  }
  if (descEl) descEl.textContent = d.description || '';
  const models = (d.workflow && d.workflow.models) || [];
  const prompts = d.prompts || [];
  if (metaEl) {
    const chips = [`<span class="strategy-detail-chip">${escapeHtml(d.id || '')}</span>`];
    models.forEach(m => {
      chips.push(`<span class="strategy-detail-chip"><b>${escapeHtml(m.role || '')}</b> ${escapeHtml(m.model || '')}</span>`);
    });
    if (prompts.length) chips.push(`<span class="strategy-detail-chip">提示词 ${prompts.length} 个</span>`);
    metaEl.innerHTML = chips.join('');
  }
  if (!bodyEl) return;
  const missing = d.available
    ? ''
    : `<div class="strategy-detail-missing">缺少环境变量：${escapeHtml((d.missing_env || []).join(', '))}</div>`;
  bodyEl.innerHTML = `${missing}${renderStrategyWorkflow(d)}${renderStrategyPrompts(d)}${renderStrategyDetailConfig(d)}`;
  if (prompts.length) {
    renderStrategyPromptTabs();
    renderStrategyPromptViewer();
  }
}

function renderStrategyWorkflow(d) {
  const stages = (d.workflow && d.workflow.stages) || [];
  if (!stages.length) return '';
  return `
    <section class="strategy-detail-section">
      <div class="strategy-section-head">
        <div>
          <h3>工作流程</h3>
          <p>按实际执行顺序展示 · 共 ${stages.length} 步 · 含模型 / 规则与输入输出</p>
        </div>
      </div>
      <div class="strategy-stage-list">
        ${stages.map((st, idx) => {
          const [kindLabel, kindClass] = strategyKindMeta(st.kind);
          const modelHtml = st.model ? `<span class="strategy-stage-model">${escapeHtml(st.model)}</span>` : '';
          const promptBtn = st.prompt_id
            ? `<button type="button" class="strategy-inline-link" onclick="switchStrategyPrompt('${escapeHtml(st.prompt_id)}', true)">查看此步提示词 →</button>`
            : '';
          return `
          <div class="strategy-stage-row">
            <div class="strategy-stage-rail">
              <span class="strategy-stage-index">${escapeHtml(st.index != null ? st.index : idx + 1)}</span>
              ${idx < stages.length - 1 ? '<span class="strategy-stage-connector" aria-hidden="true"></span>' : ''}
            </div>
            <div class="strategy-stage-card">
              <div class="strategy-stage-head">
                <div class="strategy-stage-title">
                  <b>${escapeHtml(st.name || '')}</b>
                  <span class="strategy-kind-badge kind-${escapeHtml(kindClass)}">${escapeHtml(kindLabel)}</span>
                  ${modelHtml}
                </div>
                ${promptBtn}
              </div>
              <p class="strategy-stage-desc">${escapeHtml(st.description || '')}</p>
              <div class="strategy-stage-io">
                <div><span class="strategy-io-label">输入</span>${escapeHtml(st.input || '—')}</div>
                <div><span class="strategy-io-label">输出</span>${escapeHtml(st.output || '—')}</div>
              </div>
              ${st.module ? `<div class="strategy-stage-module"><code>${escapeHtml(st.module)}</code></div>` : ''}
            </div>
          </div>`;
        }).join('')}
      </div>
    </section>`;
}

function renderStrategyPrompts(d) {
  const prompts = d.prompts || [];
  if (!prompts.length) {
    return `
      <section class="strategy-detail-section" id="strategyPromptSection">
        <div class="strategy-section-head">
          <div>
            <h3>提示词管理</h3>
            <p>该策略通过外部 API 完成切题，不调用本地提示词。</p>
          </div>
        </div>
        <div class="strategy-empty-box">此策略没有提示词配置。</div>
      </section>`;
  }
  return `
    <section class="strategy-detail-section" id="strategyPromptSection">
      <div class="strategy-section-head">
        <div>
          <h3>提示词管理</h3>
          <p>展示当前运行实际读取的提示词文件；点击工作流步骤中的“查看此步提示词”也会定位到这里。</p>
        </div>
      </div>
      <div id="strategyPromptTabs" class="strategy-prompt-tabs"></div>
      <div id="strategyPromptViewer" class="strategy-prompt-viewer"></div>
    </section>`;
}

function renderStrategyPromptTabs() {
  const tabsEl = $('#strategyPromptTabs');
  if (!tabsEl) return;
  const prompts = (state.strategyDetail && state.strategyDetail.prompts) || [];
  tabsEl.innerHTML = prompts.map(p => {
    const active = p.id === state.strategyPromptActive;
    return `
      <button type="button" class="strategy-prompt-tab ${active ? 'active' : ''}" onclick="switchStrategyPrompt('${escapeHtml(p.id)}')">
        <span class="strategy-prompt-tab-role">${escapeHtml(p.short_role || p.role || '')}</span>
        <span class="strategy-prompt-tab-title">${escapeHtml(p.title || '')}</span>
        <span class="strategy-prompt-tab-meta">${escapeHtml(p.model || '')}${p.filename ? ` · ${escapeHtml(p.filename)}` : ''}</span>
      </button>`;
  }).join('');
}

function renderStrategyPromptViewer() {
  const viewer = $('#strategyPromptViewer');
  if (!viewer) return;
  const prompts = (state.strategyDetail && state.strategyDetail.prompts) || [];
  if (!prompts.length) {
    viewer.innerHTML = '';
    return;
  }
  const activeId = state.strategyPromptActive || prompts[0].id;
  const p = prompts.find(x => x.id === activeId) || prompts[0];
  const placeholders = (p.placeholders || []).map(x => `<code>${escapeHtml(x)}</code>`).join(' ');
  viewer.innerHTML = `
    <div class="strategy-prompt-viewer-head">
      <div>
        <div class="strategy-prompt-title">
          <b>${escapeHtml(p.title || '')}</b>
          <span class="strategy-kind-badge kind-vlm">${escapeHtml(p.role || '')}</span>
        </div>
        <div class="strategy-prompt-file"><code>${escapeHtml(p.path || '')}</code></div>
      </div>
      <button type="button" class="btn btn-ghost-blue btn-sm" onclick="copyStrategyPrompt()">复制全文</button>
    </div>
    <p class="strategy-prompt-desc">${escapeHtml(p.description || '')}</p>
    <div class="strategy-prompt-meta">
      <span>模型：<b>${escapeHtml(p.model || '—')}</b></span>
      <span>字数：${escapeHtml(p.chars != null ? p.chars : '—')}</span>
      <span>行数：${escapeHtml(p.lines != null ? p.lines : '—')}</span>
      <span>更新：${escapeHtml(p.updated_at || '—')}</span>
      <span>sha256：<code>${escapeHtml(p.sha256_short || '')}</code></span>
      <span>占位符：${placeholders || '无'}</span>
    </div>
    ${p.available === false ? '<div class="strategy-detail-missing">提示词文件不存在</div>' : ''}
    <pre class="strategy-prompt-pre">${escapeHtml(p.content || '')}</pre>`;
}

function switchStrategyPrompt(promptId, scrollToSection) {
  state.strategyPromptActive = promptId;
  renderStrategyPromptTabs();
  renderStrategyPromptViewer();
  if (scrollToSection) {
    const sec = $('#strategyPromptSection');
    if (sec) sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function copyStrategyPrompt() {
  const prompts = (state.strategyDetail && state.strategyDetail.prompts) || [];
  const p = prompts.find(x => x.id === state.strategyPromptActive) || prompts[0];
  if (!p) return;
  const text = p.content || '';
  const fallback = () => {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      toast('已复制提示词全文');
    } catch {
      toast('复制失败，请手动选择文本复制', true);
    }
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => toast('已复制提示词全文')).catch(fallback);
  } else {
    fallback();
  }
}

function renderStrategyDetailConfig(d) {
  const fields = d.config_fields || [];
  const configHtml = fields.length
    ? `<div class="strategy-detail-config">${fields.map(f => {
        const def = f.type === 'checkbox' ? (f.default ? '开启' : '关闭') : String(f.default != null ? f.default : '—');
        return `
          <div class="strategy-config-card">
            <div class="strategy-config-card-head">
              <b>${escapeHtml(f.label || f.key || '')}</b>
              <code>${escapeHtml(f.key || '')}</code>
              <span class="strategy-config-default">默认：${escapeHtml(def)}</span>
            </div>
            <p>${escapeHtml(f.hint || '')}</p>
          </div>`;
      }).join('')}</div>`
    : '<div class="strategy-empty-box">该策略没有可调运行配置。</div>';
  const costHtml = d.cost_hint
    ? `<div class="strategy-cost-box"><b>计费说明</b><span>${escapeHtml(d.cost_hint)}</span></div>`
    : '';
  return `
    <section class="strategy-detail-section">
      <div class="strategy-section-head">
        <div>
          <h3>运行配置与计费</h3>
          <p>提交切题任务时可调整的配置项与计费口径。</p>
        </div>
      </div>
      ${configHtml}
      ${costHtml}
    </section>`;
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
const PARSE_PREFS_KEY = 'jsxst.parsePrefs.v1';

function readLocalParsePrefs() {
  try {
    const raw = localStorage.getItem(PARSE_PREFS_KEY);
    const data = raw ? JSON.parse(raw) : null;
    if (data && typeof data === 'object') {
      return {
        strategy: typeof data.strategy === 'string' ? data.strategy : null,
        configs: (data.configs && typeof data.configs === 'object') ? data.configs : {},
      };
    }
  } catch { /* ignore */ }
  return { strategy: null, configs: {} };
}

function normalizeStrategyConfig(strategy, raw) {
  const out = {};
  const vals = (raw && typeof raw === 'object') ? raw : {};
  for (const f of (strategy.config_fields || [])) {
    let v = vals[f.key];
    if (v === undefined) {
      if (f.key === 'deepseek_disable_thinking' && vals.deepseek_thinking !== undefined) {
        v = !vals.deepseek_thinking;
      } else {
        v = f.default !== undefined ? f.default : (f.type === 'checkbox' ? false : '');
      }
    }
    if (f.type === 'checkbox') v = !!v;
    else if (v === null || v === undefined) v = '';
    out[f.key] = v;
  }
  return out;
}

function applyParsePrefs(serverPrefs, fallbackStrategyId) {
  const local = readLocalParsePrefs();
  const serverConfigs = (serverPrefs && serverPrefs.configs) || {};
  const mergedRaw = { ...serverConfigs };
  for (const [sid, cfg] of Object.entries(local.configs || {})) {
    mergedRaw[sid] = { ...(mergedRaw[sid] || {}), ...(cfg || {}) };
  }
  state.strategyConfigValues = {};
  for (const s of (state.parseStrategies || [])) {
    if (mergedRaw[s.id]) state.strategyConfigValues[s.id] = normalizeStrategyConfig(s, mergedRaw[s.id]);
  }
  const preferred = local.strategy || (serverPrefs && serverPrefs.strategy);
  if (preferred && (state.parseStrategies || []).some(s => s.id === preferred && s.available)) {
    return preferred;
  }
  return fallbackStrategyId;
}

function saveParsePrefs() {
  try {
    const cur = readLocalParsePrefs();
    const configs = { ...(cur.configs || {}) };
    for (const s of (state.parseStrategies || [])) {
      const vals = state.strategyConfigValues && state.strategyConfigValues[s.id];
      if (vals) configs[s.id] = { ...vals };
    }
    const payload = {
      strategy: state.selectedStrategy || cur.strategy || null,
      configs,
    };
    localStorage.setItem(PARSE_PREFS_KEY, JSON.stringify(payload));
  } catch { /* ignore */ }
}

async function openParseModal(taskId) {
  state.parseMode = 'task';
  state.parseDetail = null;
  state.parseTaskId = taskId;
  state.parseCollectionId = null;
  state.parseCollectionName = '';
  state.parseCollectionTasks = [];
  state.parseStrategies = [];
  state.selectedStrategy = null;
  state.strategyConfigValues = {};
  state.collectionProgressText = '';
  openModal('#parseModal');
  $('#parseModalTitlePrefix').textContent = '切题任务';
  $('#parseTaskName').textContent = '加载中…';
  $('#strategyCards').innerHTML = '<div class="list-loading muted">加载中…</div>';
  const cfgEl = $('#strategyConfig');
  if (cfgEl) { cfgEl.innerHTML = ''; cfgEl.classList.add('hidden'); }
  $('#parseHint').textContent = '';
  try {
    const [detail, prefs] = await Promise.all([
      api(`/api/tasks/${taskId}`),
      api('/api/parse-preferences').catch(() => ({ strategy: null, configs: {} })),
    ]);
    state.parseDetail = detail;
    $('#parseTaskName').textContent = detail.task.name;
    state.parseStrategies = detail.strategies || [];
    const firstAvailable = state.parseStrategies.find(s => s.available);
    state.selectedStrategy = applyParsePrefs(prefs, firstAvailable ? firstAvailable.id : null);
    renderStrategies();
  } catch (e) {
    closeModal('#parseModal');
    toast(`加载切题策略失败: ${e.message}`, true);
  }
}

async function openBatchParseModal() {
  const coll = state.currentCollection;
  if (!coll) { toast('请先进入评测集', true); return; }
  const selected = selectedTasks();
  if (!selected.length) { toast('请先勾选任务', true); return; }
  state.parseMode = 'collection';
  state.parseTaskId = null;
  state.parseCollectionId = coll.id;
  state.parseCollectionName = coll.name;
  state.parseCollectionTasks = [];
  state.parseCollectionSelectedTotal = selected.length;
  state.parseStrategies = [];
  state.selectedStrategy = null;
  state.strategyConfigValues = {};
  state.collectionProgressText = '';
  openModal('#parseModal');
  $('#parseModalTitlePrefix').textContent = '批量切题';
  $('#parseTaskName').textContent = `${coll.name}（已选 ${selected.length} 个任务）`;
  $('#strategyCards').innerHTML = '<div class="list-loading muted">加载中…</div>';
  const cfgEl = $('#strategyConfig');
  if (cfgEl) { cfgEl.innerHTML = ''; cfgEl.classList.add('hidden'); }
  $('#parseHint').textContent = '';
  try {
    const [list, prefs] = await Promise.all([
      api('/api/strategies'),
      api('/api/parse-preferences').catch(() => ({ strategy: null, configs: {} })),
    ]);
    state.parseStrategies = list || [];
    // 批量切题不做过滤：勾选多少个 Task 就提交多少个（已有切题记录的任务也重新切题）。
    state.parseCollectionTasks = selected.slice();
    const firstAvailable = state.parseStrategies.find(s => s.available);
    state.selectedStrategy = applyParsePrefs(prefs, firstAvailable ? firstAvailable.id : null);
    renderStrategies();
  } catch (e) {
    closeModal('#parseModal');
    toast(`加载评测集任务失败: ${e.message}`, true);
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
  renderStrategyConfig();
  updateParseControls();
}

function strategyById(id) {
  return (state.parseStrategies || []).find(s => s.id === id) || null;
}

function ensureStrategyConfigValues(strategy) {
  if (!strategy) return {};
  const sid = strategy.id;
  if (!state.strategyConfigValues[sid]) state.strategyConfigValues[sid] = {};
  const vals = state.strategyConfigValues[sid];
  for (const f of (strategy.config_fields || [])) {
    if (!Object.prototype.hasOwnProperty.call(vals, f.key)) {
      vals[f.key] = f.default !== undefined ? f.default : (f.type === 'checkbox' ? false : '');
    }
  }
  return vals;
}

function currentStrategyConfig() {
  const s = strategyById(state.selectedStrategy);
  if (!s) return {};
  const vals = ensureStrategyConfigValues(s);
  const cfg = {};
  (s.config_fields || []).forEach(f => { cfg[f.key] = vals[f.key]; });
  return cfg;
}

function updateStrategyConfig(key, value) {
  const s = strategyById(state.selectedStrategy);
  if (!s) return;
  ensureStrategyConfigValues(s)[key] = value;
  saveParsePrefs();
  updateParseControls();
}

function renderStrategyConfig() {
  const el = $('#strategyConfig');
  if (!el) return;
  const s = strategyById(state.selectedStrategy);
  const fields = (s && s.config_fields) || [];
  if (!fields.length) {
    el.innerHTML = '';
    el.classList.add('hidden');
    return;
  }
  const vals = ensureStrategyConfigValues(s);
  el.classList.remove('hidden');
  el.innerHTML = `
    <div class="strategy-config-title">工作流配置</div>
    ${fields.map(f => {
      const id = `strategyConfig_${escapeHtml(f.key)}`;
      if (f.type === 'checkbox') {
        return `
          <div class="strategy-config-field">
            <label class="checkbox-label">
              <input type="checkbox" id="${id}" ${vals[f.key] ? 'checked' : ''}
                     onchange="updateStrategyConfig('${escapeHtml(f.key)}', this.checked)" />
              <span class="strategy-config-label">${escapeHtml(f.label || f.key)}</span>
            </label>
            ${f.hint ? `<div class="strategy-config-hint">${escapeHtml(f.hint)}</div>` : ''}
          </div>`;
      }
      return `
        <div class="strategy-config-field">
          <label class="strategy-config-label" for="${id}">${escapeHtml(f.label || f.key)}</label>
          <input type="text" id="${id}" class="strategy-config-input" value="${escapeHtml(vals[f.key] ?? '')}"
                 oninput="updateStrategyConfig('${escapeHtml(f.key)}', this.value)" />
          ${f.hint ? `<div class="strategy-config-hint">${escapeHtml(f.hint)}</div>` : ''}
        </div>`;
    }).join('')}`;
}

function chooseStrategy(id) {
  state.selectedStrategy = id;
  const s = strategyById(id);
  if (s) ensureStrategyConfigValues(s);
  saveParsePrefs();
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
  const selectedCount = (state.parseCollectionTasks || []).length;
  const noPending = isCollection && selectedCount === 0;
  btn.disabled = state.parsing || !s || noPending;
  btn.textContent = state.parsing
    ? (isCollection ? '批量切题中…' : '切题中…')
    : (isCollection ? `开始批量切题（${selectedCount}）` : '开始切题');
  if (state.parsing) {
    updateParseTimer();
  } else if (noPending) {
    hint.textContent = '请先勾选要切题的任务';
  } else if (s) {
    const name = (state.parseStrategies || []).find(x => x.id === s)?.name || s;
    const cfg = currentStrategyConfig();
    const cfgBits = [];
    if (Object.prototype.hasOwnProperty.call(cfg, 'deepseek_disable_thinking')) {
      cfgBits.push(`DeepSeek 思考模式：${cfg.deepseek_disable_thinking ? '关闭' : '开启'}`);
    } else if (Object.prototype.hasOwnProperty.call(cfg, 'deepseek_thinking')) {
      cfgBits.push(`DeepSeek 思考模式：${cfg.deepseek_thinking ? '开启' : '关闭'}`);
    }
    if (Object.prototype.hasOwnProperty.call(cfg, 'ocr_split_accel')) {
      cfgBits.push(`OCR 分块加速：${cfg.ocr_split_accel ? '开启' : '关闭'}`);
    }
    const cfgText = cfgBits.length ? `；${cfgBits.join('；')}` : '';
    hint.textContent = (isCollection
      ? `当前选择：${name}；将对所选 ${selectedCount} 个任务依次切题（已有切题记录的任务也会重新切题）`
      : `当前选择：${name}`) + cfgText;
  } else {
    hint.textContent = '没有可用的切题策略，请先配置 API 环境变量';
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
  const config = currentStrategyConfig();
  saveParsePrefs();
  state.parsing = true;
  state.parsingTaskId = taskId;
  updateParseControls();
  closeModal('#parseModal');
  try {
    const queued = await api(`/api/tasks/${taskId}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy, config }),
    });
    toast(`切题任务已提交成功：运行 #${queued.id}（${strategyName}），后台处理中…`);
    if (state.view === 'tasks') await loadTasks();
  } catch (e) {
    toast(`切题请求失败: ${e.message}`, true);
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
  state.pendingDeleteTaskIds = [];
  state.pendingDeleteCollectionId = null;
  const cfg = currentStrategyConfig();
  const cfgText = Object.prototype.hasOwnProperty.call(cfg, 'deepseek_thinking')
    ? `，DeepSeek 思考模式：${cfg.deepseek_thinking ? '开启' : '关闭'}` : '';
  $('#confirmTitle').textContent = '确认批量切题';
  $('#confirmMessage').textContent = `确定使用「${strategyName}」依次切题评测集「${state.parseCollectionName}」中所选 ${tasks.length} 个任务吗${cfgText}？切题会调用外部 API/模型并产生费用。`;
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
  const config = currentStrategyConfig();
  saveParsePrefs();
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
          body: JSON.stringify({ strategy, config }),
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
    state.selectedTaskIds = new Set();
    state.taskSelectAnchorId = null;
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

/* ---------- result modal: persist manual history pick until a newer run appears ---------- */
const SELECTED_RUN_STORAGE_PREFIX = 'jsxst.selectedResultRun.';

function getSavedRunChoice(taskId) {
  try {
    const raw = localStorage.getItem(`${SELECTED_RUN_STORAGE_PREFIX}${taskId}`);
    if (!raw) return null;
    const obj = JSON.parse(raw);
    if (!obj || typeof obj !== 'object') {
      // Legacy plain-number value has no baseline latest id; drop it.
      localStorage.removeItem(`${SELECTED_RUN_STORAGE_PREFIX}${taskId}`);
      return null;
    }
    const runId = Number(obj.runId);
    const latestId = obj.latestId != null ? Number(obj.latestId) : null;
    if (!Number.isFinite(runId) || runId <= 0) {
      localStorage.removeItem(`${SELECTED_RUN_STORAGE_PREFIX}${taskId}`);
      return null;
    }
    return { runId, latestId: Number.isFinite(latestId) ? latestId : null };
  } catch {
    try { localStorage.removeItem(`${SELECTED_RUN_STORAGE_PREFIX}${taskId}`); } catch { /* ignore */ }
    return null;
  }
}

function saveRunChoice(taskId, runId, latestId) {
  try {
    localStorage.setItem(`${SELECTED_RUN_STORAGE_PREFIX}${taskId}`, JSON.stringify({ runId: Number(runId), latestId }));
  } catch { /* ignore */ }
}

function clearRunChoice(taskId) {
  try { localStorage.removeItem(`${SELECTED_RUN_STORAGE_PREFIX}${taskId}`); } catch { /* ignore */ }
}

function pickDefaultResultRun(runs) {
  const sorted = [...runs].sort((a, b) => Number(b.id) - Number(a.id));
  return sorted.find(r => r.status === 'success') || sorted[0];
}

// 从评测结果直接打开该次评测 run 的预测标注全页图（原页叠加红框，与结果弹窗「查看标注图」一致）
async function openRunAnnotatedGallery(taskId, runId) {
  try {
    const detail = await api(`/api/tasks/${taskId}`);
    const run = await api(`/api/runs/${runId}`);
    if (Number(run.task_id) !== Number(taskId)) throw new Error('运行记录不属于当前任务');
    const pages = ((detail && detail.pages) || []).slice()
      .sort((a, b) => Number(a.page_order) - Number(b.page_order));
    if (!pages.length) { toast('当前任务没有可查看的原页图片', true); return; }
    state.resultDetail = detail;
    state.activeRunId = run.id;
    state.activeRun = run;
    openPageGallery(true);
  } catch (e) {
    toast(`加载预测标注失败: ${e.message}`, true);
  }
}

// 从评测结果跳转到「切题结果」弹窗，并精准展示评测对应的那次 run（不写入用户手动历史版本偏好）
async function openRunResultModal(taskId, runId) {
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
  const search = $('#questionSearch');
  if (search) search.value = '';
  try {
    const detail = await api(`/api/tasks/${taskId}`);
    state.resultDetail = detail;
    $('#resultTaskName').textContent = detail.task.name;
    let target = null;
    try {
      const run = await api(`/api/runs/${runId}`);
      if (run && Number(run.task_id) === Number(taskId)) target = run;
    } catch { /* run not found */ }
    if (!target) {
      closeModal('#resultModal');
      toast('未找到该评测对应的切题结果', true);
      return;
    }
    state.activeRunId = target.id;
    await loadResultRun(target.id, target);
  } catch (e) {
    closeModal('#resultModal');
    toast(`加载切题结果失败: ${e.message}`, true);
  }
}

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
    const search = $('#questionSearch');
  if (search) search.value = '';
  try {
    const detail = await api(`/api/tasks/${taskId}`);
    state.resultDetail = detail;
    $('#resultTaskName').textContent = detail.task.name;
    const runs = detail.runs || [];
    if (!runs.length) {
      closeModal('#resultModal');
      toast('该任务还没有切题结果', true);
      return;
    }
    const currentLatestId = Math.max(...runs.map(r => Number(r.id)));
    const saved = getSavedRunChoice(taskId);
    // Manual choice persists only until a newer run was parsed after that choice.
    if (saved && saved.latestId != null && currentLatestId > saved.latestId) {
      clearRunChoice(taskId);
    }
    const effectiveSaved = (saved && !(saved.latestId != null && currentLatestId > saved.latestId)) ? saved : null;
    if (effectiveSaved) {
      try {
        const candidate = await api(`/api/runs/${effectiveSaved.runId}`);
        if (candidate && Number(candidate.task_id) === Number(taskId)) {
          state.activeRunId = candidate.id;
          await loadResultRun(candidate.id, candidate);
          return;
        }
      } catch { /* saved run no longer exists: fall back to latest */ }
    }
    const target = pickDefaultResultRun(runs);
    state.activeRunId = target.id;
    await loadResultRun(target.id, null);
  } catch (e) {
    closeModal('#resultModal');
    toast(`加载切题结果失败: ${e.message}`, true);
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
    ['workflow2', 0],
    ['workflow_7bad', 1],
    ['tencent_async', 2],
    ['aliyun_cut', 3],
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
  loadResultRun(runId, null, { manual: true });
}

async function loadResultRun(runId, preloadedRun = null, options = {}) {
  try {
    const run = preloadedRun || await api(`/api/runs/${runId}`);
    const currentTaskId = state.resultDetail?.task?.id;
    if (currentTaskId != null && Number(run.task_id) !== Number(currentTaskId)) {
      throw new Error('运行记录不属于当前任务');
    }
    state.activeRunId = run.id;
    state.activeRun = run;
    state.selectedQuestionId = (run.questions && run.questions.length) ? run.questions[0].id : null;
    state.questionSearch = '';
    const search = $('#questionSearch');
    if (search) search.value = '';
    const currentText = $('#resultCurrentText');
    if (currentText) currentText.textContent = currentRunSummary(run);
    const runs = state.resultDetail?.runs || [];
    const latestRunId = runs.length ? Math.max(...runs.map(r => Number(r.id))) : null;
    const isLatest = latestRunId != null && Number(run.id) === latestRunId;
    const newest = runs.slice().sort((a, b) => Number(b.id) - Number(a.id))[0];
    const runningNote = newest && Number(newest.id) !== Number(run.id) && (newest.status === 'running' || newest.status === 'queued') ? ' · 有更新切题正在运行' : '';
    const hint = $('#resultRunHint');
    if (hint) hint.textContent = `${isLatest ? '最新' : '历史记录'} · ${run.total_pages} 页 · ${run.question_count ?? (run.questions || []).length} 题${runningNote}`;
    if (options.manual && currentTaskId != null && latestRunId != null) {
      saveRunChoice(currentTaskId, run.id, latestRunId);
    }
    renderRunDetail();
  } catch (e) {
    toast(`加载切题结果失败: ${e.message}`, true);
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
  const usageSummary = $('#usageModalSummary');
  if (usageSummary) {
    usageSummary.textContent = `${usage.length} 类调用 · LLM ${run.llm_calls ?? 0} 次 · 总 Token ${fmtNum(run.total_tokens)}`;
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
    ? `/api/tasks/${g.reference.task_id}/reference/crop?question_no=${encodeURIComponent(selectedItem.number)}&occurrence=${selectedItem.occurrence || 0}&v=20261226a`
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

/* ---------- per-task annotation editor (manual boxes / import existing JSON) ---------- */
function annotationQuestionsFromRef(ref) {
  const out = [];
  for (const q of (ref && ref.questions) || []) {
    const frags = [];
    for (const fr of q.fragments || []) {
      if (!fr || !Array.isArray(fr.bbox) || fr.bbox.length !== 4) continue;
      frags.push({ page: Number(fr.page), bbox: fr.bbox.map(Number) });
    }
    if (frags.length) out.push({ number: String(q.number ?? (out.length + 1)), fragments: frags });
  }
  return out;
}

function applyAnnotationReference(ref, preferNew = false) {
  const a = state.annotation;
  if (!a) return;
  if (ref && ref.available) {
    a.reference = ref;
    a.questions = annotationQuestionsFromRef(ref);
  } else {
    a.reference = null;
    a.questions = [];
  }
  if (preferNew) {
    // 打开标注时默认停在“新题”，方便直接继续往后标注。
    const no = nextAnnotationNo();
    a.questions.push({ number: no, fragments: [] });
    a.activeIndex = a.questions.length - 1;
    a.currentNo = no;
  } else {
    a.activeIndex = a.questions.length ? 0 : -1;
    a.currentNo = a.questions.length ? String(a.questions[0].number) : '1';
  }
  a.selected = null;
  if (a.saveTimer) { clearTimeout(a.saveTimer); a.saveTimer = null; }
  a.rev = 0;
  a.saveAgain = false;
  a.saving = false;
  a.uiSeq = 0;
  a.advanceAfterSave = false;
  a.dirty = false;
  a.pageIndex = Math.max(0, Math.min(a.pageIndex || 0, a.pages.length - 1));
  renderAnnotation();
  if (preferNew) {
    const activeItem = document.querySelector('#annotationQuestionList .annotation-q-item.active');
    if (activeItem) activeItem.scrollIntoView({ block: 'nearest' });
  }
}

async function openAnnotation(taskId) {
  const task = (state.tasks || []).find(t => t.id === taskId);
  openModal('#annotationModal');
  $('#annotationTaskName').textContent = task ? task.name : `Task ${taskId}`;
  const badge = $('#annotationStatusBadge');
  if (badge) { badge.textContent = '加载中…'; badge.className = 'annotation-status-badge is-none'; }
  const srcMeta = $('#annotationSourceMeta');
  if (srcMeta) srcMeta.textContent = '';
  const qList = $('#annotationQuestionList');
  if (qList) qList.innerHTML = '<div class="annotation-empty">加载中…</div>';
  const canvas = $('#annotationCanvas');
  if (canvas) canvas.innerHTML = '<span class="muted">加载标注页面中…</span>';
  state.annotation = null;
  state.annotationDrag = null;
  try {
    const [detail, ref] = await Promise.all([
      api(`/api/tasks/${taskId}`),
      api(`/api/tasks/${taskId}/annotation`),
    ]);
    const pages = ((detail && detail.pages) || []).slice()
      .sort((x, y) => Number(x.page_order) - Number(y.page_order))
      .map(p => ({
        page: Number(p.page_order),
        width: Number(p.width || 0),
        height: Number(p.height || 0),
        preview_url: p.preview_url,
      }));
    if (!pages.length) {
      toast('当前任务没有可标注的页面', true);
      closeAnnotation(true);
      return;
    }
    state.annotation = {
      taskId: Number(taskId),
      taskName: task ? task.name : `Task ${taskId}`,
      pages,
      questions: [],
      activeIndex: -1,
      currentNo: '1',
      pageIndex: 0,
      selected: null,
      reference: null,
      dirty: false,
      zoom: 1,
      rev: 0,
      savedRev: 0,
      saveTimer: null,
      saving: false,
      savingPromise: null,
      saveAgain: false,
      uiSeq: 0,
      advanceAfterSave: false,
    };
    applyAnnotationReference(ref && ref.available ? ref : null, true);
  } catch (e) {
    toast(`加载标注失败: ${e.message}`, true);
    closeAnnotation(true);
  }
}

function closeAnnotation(force = false) {
  const a = state.annotation;
  // 自动同步模式下关闭时立即把待同步修改刷到服务端，不弹保存确认。
  if (a && (a.dirty || a.saving || a.saveTimer)) {
    if (a.saveTimer) { clearTimeout(a.saveTimer); a.saveTimer = null; }
    runAnnotationSave(a, true);
  }
  if (state.annotationDrag && state.annotationDrag.temp) state.annotationDrag.temp.remove();
  state.annotationDrag = null;
  state.annotationSpaceDown = false;
  state.annotation = null;
  closeModal('#annotationModal');
  const canvas = $('#annotationCanvas');
  if (canvas) canvas.innerHTML = '';
}

function openBatchAnnotateModal() {
  if (!state.currentCollection) { toast('请先进入评测集', true); return; }
  state.batchAnnotationFiles = [];
  const folderInput = $('#annotationFolderInput');
  const filesInput = $('#annotationFilesInput');
  if (folderInput) folderInput.value = '';
  if (filesInput) filesInput.value = '';
  const result = $('#batchAnnotationResult');
  if (result) { result.classList.add('hidden'); result.innerHTML = ''; }
  const hint = $('#batchAnnotationFootHint');
  if (hint) hint.textContent = `当前评测集共 ${(state.tasks || []).length} 个任务`;
  renderBatchAnnotationSelection();
  openModal('#batchAnnotateModal');
}

function pickAnnotationFolder() {
  const input = $('#annotationFolderInput');
  if (input) input.click();
}

function pickAnnotationFiles() {
  const input = $('#annotationFilesInput');
  if (input) input.click();
}

function onBatchAnnotationInputChange(input, mode) {
  const all = Array.from(input.files || []);
  const jsons = all.filter(f => (f.name || '').toLowerCase().endsWith('.json'));
  state.batchAnnotationFiles = jsons;
  const result = $('#batchAnnotationResult');
  if (result) { result.classList.add('hidden'); result.innerHTML = ''; }
  renderBatchAnnotationSelection(all.length, mode);
  if (input) input.value = '';
}

function renderBatchAnnotationSelection(totalPicked = null, mode = '') {
  const files = state.batchAnnotationFiles || [];
  const sel = $('#batchAnnotationSelection');
  const btn = $('#runBatchAnnotateBtn');
  if (btn) btn.disabled = !files.length;
  if (!sel) return;
  if (!files.length) {
    sel.className = 'batch-annotate-selection muted';
    sel.textContent = totalPicked ? `所选${mode === 'folder' ? '文件夹' : '文件中'}没有找到 .json 标注文件` : '尚未选择标注文件';
    return;
  }
  const names = files.slice(0, 8).map(f => escapeHtml(f.webkitRelativePath || f.name));
  const more = files.length > 8 ? ` 等 ${files.length} 个文件` : '';
  sel.className = 'batch-annotate-selection';
  sel.innerHTML = `<div class="batch-annotate-selected-title">已选择 <b>${files.length}</b> 个标注文件${totalPicked && totalPicked > files.length ? `（已自动忽略 ${totalPicked - files.length} 个非 JSON 文件）` : ''}</div><div class="batch-annotate-file-list">${names.join('、')}${more}</div>`;
}

function renderBatchAnnotationResult(res) {
  const el = $('#batchAnnotationResult');
  if (!el) return;
  el.classList.remove('hidden');
  const unmatched = res.unmatched_files || [];
  const errors = res.errors || [];
  const details = res.details || [];
  const parts = [];
  parts.push(`<div class="batch-annotate-summary"><span class="batch-annotate-ok">匹配成功 ${res.matched_files || 0} 个标注文件，导入 ${res.imported_tasks || 0} 个任务</span><span class="muted">当前评测集已标注 ${res.annotated_tasks || 0} / ${res.total_tasks || 0} 个任务</span></div>`);
  if (unmatched.length) {
    const shown = unmatched.slice(0, 20).map(escapeHtml).join('、');
    parts.push(`<div class="batch-annotate-warn"><b>未匹配到 PDF 的标注文件（${unmatched.length}）：</b>${shown}${unmatched.length > 20 ? ' …' : ''}</div>`);
  }
  if (errors.length) {
    const shown = errors.slice(0, 8).map(e => `${escapeHtml(e.file)}${e.task ? ` → ${escapeHtml(e.task)}` : ''}：${escapeHtml(e.error)}`).join('<br>');
    parts.push(`<div class="batch-annotate-error"><b>导入失败（${errors.length}）：</b><br>${shown}${errors.length > 8 ? '<br>…' : ''}</div>`);
  }
  if (details.length) {
    const shown = details.slice(0, 12).map(d => `${escapeHtml(d.file)} → ${escapeHtml(d.task_name)}（${d.question_count || 0} 题）`).join('；');
    parts.push(`<div class="batch-annotate-detail muted small">已导入：${shown}${details.length > 12 ? ' …' : ''}</div>`);
  }
  el.innerHTML = parts.join('');
}

async function runBatchAnnotate() {
  const cid = state.currentCollection && state.currentCollection.id;
  if (!cid) { toast('请先进入评测集', true); return; }
  const files = state.batchAnnotationFiles || [];
  if (!files.length) { toast('请先选择标注文件夹或标注 JSON 文件', true); return; }
  const btn = $('#runBatchAnnotateBtn');
  if (btn) { btn.disabled = true; btn.textContent = '标注中…'; }
  try {
    const fd = new FormData();
    files.forEach(f => fd.append('files', f, f.webkitRelativePath || f.name));
    const res = await api(`/api/collections/${cid}/annotations/batch-import`, { method: 'POST', body: fd });
    renderBatchAnnotationResult(res);
    await loadTasks();
    toast(`批量标注完成：匹配 ${res.matched_files || 0} 个文件，导入 ${res.imported_tasks || 0} 个任务${(res.unmatched_files || []).length ? `，${res.unmatched_files.length} 个未匹配` : ''}`, (res.errors || []).length > 0);
  } catch (e) {
    toast(`批量标注失败：${e.message}`, true);
  } finally {
    if (btn) { btn.disabled = !(state.batchAnnotationFiles || []).length; btn.textContent = '开始批量标注'; }
  }
}

function nextAnnotationBlockSameQuestion() {
  const a = state.annotation;
  if (!a) return;
  a.uiSeq = (a.uiSeq || 0) + 1;
  a.advanceAfterSave = false;
  // 保持当前题，取消当前框的选中状态，下一次拖拽继续给同一题追加片段。
  if (a.activeIndex < 0 || !a.questions[a.activeIndex]) {
    const no = String(a.currentNo || '').trim() || nextAnnotationNo();
    if (!a.questions.length) {
      a.questions.push({ number: no, fragments: [] });
      a.activeIndex = 0;
    } else {
      a.activeIndex = 0;
    }
    a.currentNo = String(a.questions[a.activeIndex].number);
  }
  a.selected = null;
  renderAnnotation();
}

function nextAnnotationQuestion() {
  const a = state.annotation;
  if (!a) return;
  a.uiSeq = (a.uiSeq || 0) + 1;
  a.advanceAfterSave = false;
  if (!a.questions.length) {
    const no = String(a.currentNo || '').trim() || '1';
    a.questions.push({ number: no, fragments: [] });
    a.activeIndex = 0;
    a.currentNo = no;
    a.selected = null;
    renderAnnotation();
    return;
  }
  let qi = a.activeIndex;
  if (qi < 0 || qi >= a.questions.length) qi = 0;
  const cur = a.questions[qi];
  // 已经是最后一个空的“待画”题时，不重复创建新题。
  if (cur && !(cur.fragments || []).length && qi === a.questions.length - 1) {
    a.selected = null;
    renderAnnotation();
    return;
  }
  let next = qi + 1;
  if (next >= a.questions.length) {
    const no = nextAnnotationNo();
    a.questions.push({ number: no, fragments: [] });
    next = a.questions.length - 1;
    a.currentNo = no;
  } else {
    a.currentNo = String(a.questions[next].number);
  }
  a.activeIndex = next;
  a.selected = null;
  const fr = (a.questions[next].fragments || [])[0];
  if (fr) {
    a.pageIndex = Math.max(0, Math.min(Number(fr.page) - 1, a.pages.length - 1));
  }
  renderAnnotation();
  if (fr) annotationScrollSelectedIntoView();
}

function nextAnnotationNo() {
  const a = state.annotation;
  let max = 0;
  for (const q of (a && a.questions) || []) {
    const m = String(q.number ?? '').match(/\d+/);
    if (m) max = Math.max(max, parseInt(m[0], 10));
  }
  return String(max + 1);
}

function addAnnotationQuestion() {
  const a = state.annotation;
  if (!a) return;
  a.uiSeq = (a.uiSeq || 0) + 1;
  a.advanceAfterSave = false;
  // 始终跳到末尾的空题；避免出现多个连续空题。
  ensureAnnotationNewQuestion(a);
}

function setAnnotationCurrentNo(value) {
  // 题号现在自动递增，不再支持手动选择题号。
}

function selectAnnotationQuestion(qi) {
  const a = state.annotation;
  if (!a || !a.questions[qi]) return;
  a.uiSeq = (a.uiSeq || 0) + 1;
  a.advanceAfterSave = false;
  a.activeIndex = qi;
  a.currentNo = String(a.questions[qi].number);
  a.selected = null;
  renderAnnotation();
}

function selectAnnotationFragment(qi, fi) {
  const a = state.annotation;
  const q = a && a.questions[qi];
  const fr = q && q.fragments[fi];
  if (!fr) return;
  a.uiSeq = (a.uiSeq || 0) + 1;
  a.advanceAfterSave = false;
  a.activeIndex = qi;
  a.currentNo = String(q.number);
  a.selected = { qi, fi };
  a.pageIndex = Math.max(0, Math.min(Number(fr.page) - 1, a.pages.length - 1));
  renderAnnotation();
  annotationScrollSelectedIntoView();
}

function annotationScrollSelectedIntoView() {
  const a = state.annotation;
  const stage = $('#annotationStage');
  if (!a || !a.selected || !stage) return;
  const el = document.querySelector(`.annotation-box[data-qi="${a.selected.qi}"][data-fi="${a.selected.fi}"]`);
  if (!el) return;
  const er = el.getBoundingClientRect();
  const sr = stage.getBoundingClientRect();
  if (er.left < sr.left || er.right > sr.right || er.top < sr.top || er.bottom > sr.bottom) {
    stage.scrollLeft += (er.left + er.width / 2) - (sr.left + sr.width / 2);
    stage.scrollTop += (er.top + er.height / 2) - (sr.top + sr.height / 2);
  }
}

function ensureAnnotationNewQuestion(a = state.annotation) {
  if (!a) return;
  let qi = a.questions.length - 1;
  const last = a.questions[qi];
  if (!last || (last.fragments || []).length > 0) {
    const no = nextAnnotationNo();
    a.questions.push({ number: no, fragments: [] });
    qi = a.questions.length - 1;
    a.currentNo = no;
  } else {
    a.currentNo = String(last.number);
  }
  a.activeIndex = qi;
  a.selected = null;
  renderAnnotation();
  const activeItem = document.querySelector('#annotationQuestionList .annotation-q-item.active');
  if (activeItem) activeItem.scrollIntoView({ block: 'nearest' });
}

function deleteAnnotationQuestion(qi) {
  const a = state.annotation;
  if (!a || !a.questions[qi]) return;
  a.questions.splice(qi, 1);
  a.selected = null;
  if (a.activeIndex >= a.questions.length) a.activeIndex = a.questions.length - 1;
  if (a.activeIndex < 0 && a.questions.length) a.activeIndex = 0;
  a.currentNo = a.activeIndex >= 0 ? String(a.questions[a.activeIndex].number) : '1';
  renderAnnotation();
  scheduleAnnotationSave();
}

function deleteSelectedAnnotationFragment() {
  const a = state.annotation;
  if (!a || !a.selected) return;
  const { qi, fi } = a.selected;
  const q = a.questions[qi];
  if (!q || !q.fragments[fi]) { a.selected = null; renderAnnotation(); return; }
  q.fragments.splice(fi, 1);
  if (!q.fragments.length) a.questions.splice(qi, 1);
  a.selected = null;
  if (a.activeIndex >= a.questions.length) a.activeIndex = a.questions.length - 1;
  if (a.activeIndex < 0 && a.questions.length) a.activeIndex = 0;
  a.currentNo = a.activeIndex >= 0 ? String(a.questions[a.activeIndex].number) : '1';
  renderAnnotation();
  scheduleAnnotationSave();
}

function stepAnnotationPage(delta) {
  const a = state.annotation;
  if (!a) return;
  const next = a.pageIndex + delta;
  if (next < 0 || next >= a.pages.length) return;
  if (state.annotationDrag && state.annotationDrag.temp) state.annotationDrag.temp.remove();
  state.annotationDrag = null;
  a.pageIndex = next;
  a.selected = null;
  renderAnnotation();
  const stage = $('#annotationStage');
  if (stage) { stage.scrollLeft = 0; stage.scrollTop = 0; }
}

function setAnnotationZoom(nextValue, anchorEvent = null) {
  const a = state.annotation;
  if (!a) return;
  const prev = Number(a.zoom) || 1;
  const next = Math.max(1, Math.min(5, Math.round(Number(nextValue) * 100) / 100));
  if (!Number.isFinite(next) || Math.abs(next - prev) < 0.001) return;
  const stage = $('#annotationStage');
  let ratioX = 0.5;
  let ratioY = 0.5;
  let offsetX = 0;
  let offsetY = 0;
  if (stage) {
    const rect = stage.getBoundingClientRect();
    const sw = Math.max(1, stage.scrollWidth);
    const sh = Math.max(1, stage.scrollHeight);
    if (anchorEvent && anchorEvent.clientX != null) {
      offsetX = anchorEvent.clientX - rect.left;
      offsetY = anchorEvent.clientY - rect.top;
    } else {
      offsetX = stage.clientWidth / 2;
      offsetY = stage.clientHeight / 2;
    }
    ratioX = (stage.scrollLeft + offsetX) / sw;
    ratioY = (stage.scrollTop + offsetY) / sh;
  }
  a.zoom = next;
  renderAnnotation();
  if (stage) {
    const sw = Math.max(1, stage.scrollWidth);
    const sh = Math.max(1, stage.scrollHeight);
    stage.scrollLeft = Math.max(0, ratioX * sw - offsetX);
    stage.scrollTop = Math.max(0, ratioY * sh - offsetY);
  }
}

function stepAnnotationZoom(delta) {
  const a = state.annotation;
  if (!a) return;
  setAnnotationZoom((Number(a.zoom) || 1) + delta);
}

function resetAnnotationZoom() {
  const a = state.annotation;
  if (!a) return;
  setAnnotationZoom(1);
}

function annotationStartPan(e) {
  const stage = $('#annotationStage');
  if (!stage) return;
  e.preventDefault();
  e.stopPropagation();
  stage.classList.add('is-panning');
  state.annotationDrag = {
    mode: 'pan', stage,
    startX: e.clientX, startY: e.clientY,
    scrollLeft: stage.scrollLeft, scrollTop: stage.scrollTop,
  };
  annotationBindDragEvents();
}

function annotationNormPoint(e, rect) {
  const x = rect.width ? (e.clientX - rect.left) / rect.width : 0;
  const y = rect.height ? (e.clientY - rect.top) / rect.height : 0;
  return { x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, y)) };
}

function annotationDragRect(drag) {
  const x0 = Math.max(0, Math.min(drag.start.x, drag.cur.x));
  const y0 = Math.max(0, Math.min(drag.start.y, drag.cur.y));
  const x1 = Math.min(1, Math.max(drag.start.x, drag.cur.x));
  const y1 = Math.min(1, Math.max(drag.start.y, drag.cur.y));
  return { x0, y0, x1, y1 };
}

function annotationBindDragEvents() {
  window.addEventListener('pointermove', annotationDragMove, { passive: false });
  window.addEventListener('pointerup', annotationDragEnd);
  window.addEventListener('pointercancel', annotationDragCancel);
}

function annotationUnbindDragEvents() {
  window.removeEventListener('pointermove', annotationDragMove);
  window.removeEventListener('pointerup', annotationDragEnd);
  window.removeEventListener('pointercancel', annotationDragCancel);
}

function annotationUpdateTempBox(drag) {
  const r = annotationDragRect(drag);
  drag.temp.style.left = `${r.x0 * 100}%`;
  drag.temp.style.top = `${r.y0 * 100}%`;
  drag.temp.style.width = `${(r.x1 - r.x0) * 100}%`;
  drag.temp.style.height = `${(r.y1 - r.y0) * 100}%`;
  const a = state.annotation;
  const page = a && a.pages[drag.pageIndex];
  const sizeEl = drag.temp.querySelector('.annotation-drag-size');
  if (sizeEl && page) {
    const w = Math.round((r.x1 - r.x0) * Number(page.width || 0));
    const h = Math.round((r.y1 - r.y0) * Number(page.height || 0));
    sizeEl.textContent = `${w} × ${h}`;
  }
}

function annotationStartDraw(e) {
  const a = state.annotation;
  if (!a) return;
  if (e.button === 1 || state.annotationSpaceDown) { annotationStartPan(e); return; }
  if (e.button !== undefined && e.button !== 0) return;
  if (e.target && e.target.closest && e.target.closest('.annotation-box')) return;
  const overlay = e.currentTarget;
  const rect = overlay.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const temp = document.createElement('div');
  temp.className = 'annotation-box annotation-box-temp';
  temp.innerHTML = '<span class="annotation-drag-size"></span>';
  overlay.appendChild(temp);
  const p = annotationNormPoint(e, rect);
  state.annotationDrag = {
    mode: 'draw', overlay, rect, pointerId: e.pointerId,
    start: p, cur: p, temp, pageIndex: a.pageIndex,
  };
  overlay.classList.add('is-drawing');
  annotationBindDragEvents();
  annotationUpdateTempBox(state.annotationDrag);
  e.preventDefault();
}

function annotationStartBoxDrag(e, qi, fi, handle) {
  const a = state.annotation;
  if (!a) return;
  if (e.button === 1 || state.annotationSpaceDown) { annotationStartPan(e); return; }
  if (e.button !== undefined && e.button !== 0) return;
  const q = a.questions[qi];
  const fr = q && q.fragments && q.fragments[fi];
  if (!fr) return;
  a.uiSeq = (a.uiSeq || 0) + 1;
  a.advanceAfterSave = false;
  e.stopPropagation();
  e.preventDefault();
  a.activeIndex = qi;
  a.currentNo = String(q.number);
  a.selected = { qi, fi };
  // Re-render first so the selected box shows resize handles immediately.
  renderAnnotation();
  const overlay = $('#annotationOverlay');
  if (!overlay) return;
  const rect = overlay.getBoundingClientRect();
  const page = a.pages[a.pageIndex];
  const W = Number(page && page.width) || 0;
  const H = Number(page && page.height) || 0;
  if (!W || !H) return;
  const p = annotationNormPoint(e, rect);
  state.annotationDrag = {
    mode: handle === 'move' ? 'move' : 'resize',
    handle,
    overlay,
    rect,
    pointerId: e.pointerId,
    start: p,
    cur: p,
    startPx: [p.x * W, p.y * H],
    startBbox: fr.bbox.map(Number),
    bbox: fr.bbox.map(Number),
    pageIndex: a.pageIndex,
    qi,
    fi,
    moved: false,
  };
  annotationBindDragEvents();
}

function annotationUpdateBoxElement(el, bbox, W, H) {
  if (!el || !W || !H) return;
  const x0 = Math.max(0, Math.min(1, bbox[0] / W));
  const y0 = Math.max(0, Math.min(1, bbox[1] / H));
  const x1 = Math.max(0, Math.min(1, bbox[2] / W));
  const y1 = Math.max(0, Math.min(1, bbox[3] / H));
  el.style.left = `${x0 * 100}%`;
  el.style.top = `${y0 * 100}%`;
  el.style.width = `${(x1 - x0) * 100}%`;
  el.style.height = `${(y1 - y0) * 100}%`;
}

function annotationDragMove(e) {
  const drag = state.annotationDrag;
  if (!drag) return;
  if (drag.mode === 'pan') {
    drag.stage.scrollLeft = drag.scrollLeft - (e.clientX - drag.startX);
    drag.stage.scrollTop = drag.scrollTop - (e.clientY - drag.startY);
    e.preventDefault();
    return;
  }
  const a = state.annotation;
  const page = a && a.pages[drag.pageIndex];
  const W = Number(page && page.width) || 0;
  const H = Number(page && page.height) || 0;
  if (!W || !H) return;
  drag.cur = annotationNormPoint(e, drag.rect);
  if (drag.mode === 'draw') {
    annotationUpdateTempBox(drag);
    e.preventDefault();
    return;
  }
  const px = drag.cur.x * W;
  const py = drag.cur.y * H;
  const dx = px - drag.startPx[0];
  const dy = py - drag.startPx[1];
  if (Math.abs(dx) > 0.4 || Math.abs(dy) > 0.4) drag.moved = true;
  if (drag.mode === 'move') {
    const b = drag.startBbox;
    const w = b[2] - b[0];
    const h = b[3] - b[1];
    const x1 = Math.max(0, Math.min(W - w, b[0] + dx));
    const y1 = Math.max(0, Math.min(H - h, b[1] + dy));
    drag.bbox = [x1, y1, x1 + w, y1 + h];
  } else {
    let [x1, y1, x2, y2] = drag.startBbox;
    const handle = drag.handle || '';
    const minSize = 4;
    if (handle.includes('w')) x1 = Math.max(0, Math.min(x2 - minSize, x1 + dx));
    if (handle.includes('e')) x2 = Math.min(W, Math.max(x1 + minSize, x2 + dx));
    if (handle.includes('n')) y1 = Math.max(0, Math.min(y2 - minSize, y1 + dy));
    if (handle.includes('s')) y2 = Math.min(H, Math.max(y1 + minSize, y2 + dy));
    drag.bbox = [x1, y1, x2, y2];
  }
  const q = a.questions[drag.qi];
  const fr = q && q.fragments && q.fragments[drag.fi];
  if (!fr) return;
  fr.bbox = drag.bbox.map(v => Math.round(v));
  const boxEl = drag.overlay.querySelector(`.annotation-box[data-qi="${drag.qi}"][data-fi="${drag.fi}"]`);
  annotationUpdateBoxElement(boxEl, fr.bbox, W, H);
  e.preventDefault();
}

function annotationFinishDrawDrag(drag) {
  state.annotationDrag = null;
  drag.overlay.classList.remove('is-drawing');
  const r = annotationDragRect(drag);
  drag.temp.remove();
  const a = state.annotation;
  if (!a) return;
  if (r.x1 - r.x0 < 0.004 || r.y1 - r.y0 < 0.004) return;
  const page = a.pages[a.pageIndex];
  if (!page) return;
  const W = Number(page.width) || 0;
  const H = Number(page.height) || 0;
  if (!W || !H) return;
  const bbox = [
    Math.max(0, Math.min(W, Math.round(r.x0 * W))),
    Math.max(0, Math.min(H, Math.round(r.y0 * H))),
    Math.max(0, Math.min(W, Math.round(r.x1 * W))),
    Math.max(0, Math.min(H, Math.round(r.y1 * H))),
  ];
  if (bbox[2] - bbox[0] < 2 || bbox[3] - bbox[1] < 2) return;
  let qi = a.activeIndex;
  if (qi < 0 || !a.questions[qi]) {
    const no = String(a.currentNo || '').trim() || String(a.questions.length + 1);
    a.questions.push({ number: no, fragments: [] });
    qi = a.questions.length - 1;
    a.activeIndex = qi;
    a.currentNo = no;
  }
  a.questions[qi].fragments.push({ page: Number(page.page), bbox });
  a.selected = { qi, fi: a.questions[qi].fragments.length - 1 };
  a.advanceAfterSave = true;
  renderAnnotation();
  scheduleAnnotationSave();
}

function annotationDragEnd(e) {
  const drag = state.annotationDrag;
  if (!drag) return;
  if (drag.mode === 'pan') {
    annotationUnbindDragEvents();
    drag.stage.classList.remove('is-panning');
    state.annotationDrag = null;
    return;
  }
  if (e && e.clientX != null) drag.cur = annotationNormPoint(e, drag.rect);
  annotationUnbindDragEvents();
  if (drag.mode === 'draw') {
    annotationFinishDrawDrag(drag);
    return;
  }
  state.annotationDrag = null;
  const a = state.annotation;
  if (a && drag.moved) scheduleAnnotationSave();
  renderAnnotation();
}

function annotationDragCancel() {
  const drag = state.annotationDrag;
  if (!drag) return;
  annotationUnbindDragEvents();
  state.annotationDrag = null;
  if (drag.mode === 'pan') {
    drag.stage.classList.remove('is-panning');
    return;
  }
  if (drag.mode === 'draw') {
    drag.overlay.classList.remove('is-drawing');
    drag.temp.remove();
    return;
  }
  const a = state.annotation;
  const q = a && a.questions[drag.qi];
  const fr = q && q.fragments && q.fragments[drag.fi];
  if (fr && drag.startBbox) fr.bbox = drag.startBbox.slice();
  renderAnnotation();
}

function renderAnnotation() {
  const a = state.annotation;
  if (!a) return;
  const page = a.pages[a.pageIndex] || a.pages[0];
  if (!page) return;
  const W = Number(page.width) || 1;
  const H = Number(page.height) || 1;
  const qLabel = $('#annotationCurrentNoLabel');
  if (qLabel) {
    qLabel.textContent = a.activeIndex >= 0 && a.questions[a.activeIndex]
      ? String(a.questions[a.activeIndex].number)
      : String(a.currentNo || '1');
  }
  refreshAnnotationMeta(a);
  const countEl = $('#annotationQuestionCount');
  const fragTotal = a.questions.reduce((n, q) => n + (q.fragments || []).length, 0);
  const doneQuestions = a.questions.filter(q => (q.fragments || []).length > 0).length;
  if (countEl) countEl.textContent = `${doneQuestions} 题 · ${fragTotal} 片`;
  const list = $('#annotationQuestionList');
  if (list) {
    if (!a.questions.length) {
      list.innerHTML = '<div class="annotation-empty">还没有题目。<br>在右侧页面拖拽框选即可创建当前题号。</div>';
    } else {
      list.innerHTML = a.questions.map((q, qi) => {
        const frags = (q.fragments || []).map((fr, fi) => {
          const selected = a.selected && a.selected.qi === qi && a.selected.fi === fi;
          return `<button type="button" class="annotation-frag-item ${selected ? 'active' : ''}" onclick="selectAnnotationFragment(${qi}, ${fi})">第 ${escapeHtml(fr.page)} 页 · 片段 ${fi + 1}</button>`;
        }).join('');
        return `<div class="annotation-q-item ${qi === a.activeIndex ? 'active' : ''}">
          <div class="annotation-q-head" onclick="selectAnnotationQuestion(${qi})">
            <span class="annotation-q-no">Q${escapeHtml(q.number)}</span>
            <span class="annotation-q-meta">${(q.fragments || []).length} 片</span>
            <button type="button" class="annotation-q-del" onclick="event.stopPropagation();deleteAnnotationQuestion(${qi})" title="删除题目">×</button>
          </div>
          <div class="annotation-q-frags">${frags || '<span class="annotation-q-empty">尚无片段，在页面上框选</span>'}</div>
        </div>`;
      }).join('');
    }
  }
  const prevBtn = $('#annotationPrevPageBtn');
  const nextBtn = $('#annotationNextPageBtn');
  if (prevBtn) prevBtn.disabled = a.pageIndex <= 0;
  if (nextBtn) nextBtn.disabled = a.pageIndex >= a.pages.length - 1;
  const delFragBtn = $('#annotationDeleteFragBtn');
  if (delFragBtn) delFragBtn.disabled = !a.selected;
  const pageMeta = $('#annotationPageMeta');
  if (pageMeta) pageMeta.textContent = `第 ${page.page} 页 · ${a.pageIndex + 1} / ${a.pages.length} · ${page.width}×${page.height}`;
  const canvas = $('#annotationCanvas');
  if (!canvas) return;
  const boxes = [];
  a.questions.forEach((q, qi) => {
    (q.fragments || []).forEach((fr, fi) => {
      if (Number(fr.page) !== Number(page.page)) return;
      const b = fr.bbox || [];
      if (b.length !== 4) return;
      const x0 = Math.max(0, Math.min(1, Number(b[0]) / W));
      const y0 = Math.max(0, Math.min(1, Number(b[1]) / H));
      const x1 = Math.max(0, Math.min(1, Number(b[2]) / W));
      const y1 = Math.max(0, Math.min(1, Number(b[3]) / H));
      if (x1 <= x0 || y1 <= y0) return;
      const active = qi === a.activeIndex;
      const selected = a.selected && a.selected.qi === qi && a.selected.fi === fi;
      const handles = selected
        ? ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'].map(h =>
            `<span class="annotation-resize-handle handle-${h}" onpointerdown="event.stopPropagation();annotationStartBoxDrag(event, ${qi}, ${fi}, '${h}')"></span>`
          ).join('')
        : '';
      boxes.push(`<div class="annotation-box ${active ? 'active' : ''} ${selected ? 'selected' : ''}" data-qi="${qi}" data-fi="${fi}" style="left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100}%;height:${(y1 - y0) * 100}%" onpointerdown="annotationStartBoxDrag(event, ${qi}, ${fi}, 'move')" title="Q${escapeHtml(q.number)} · 第 ${escapeHtml(fr.page)} 页">
        <span class="annotation-box-label">Q${escapeHtml(q.number)}</span>${handles}
      </div>`);
    });
  });
  const stage = $('#annotationStage');
  const availW = Math.max(240, ((stage && stage.clientWidth) || 900) - 40);
  const availH = Math.max(220, ((stage && stage.clientHeight) || 620) - 38);
  const aspect = W / H;
  const fitW = Math.max(120, Math.min(availW, availH * aspect));
  const renderW = Math.max(80, Math.round(fitW * (Number(a.zoom) || 1)));
  const renderH = Math.max(80, Math.round(renderW / aspect));
  const zoomLabel = $('#annotationZoomLabel');
  if (zoomLabel) zoomLabel.textContent = `${Math.round((Number(a.zoom) || 1) * 100)}%`;
  canvas.innerHTML = `<div class="annotation-overlay-wrap" style="width:${renderW}px;height:${renderH}px">
    <img id="annotationPageImg" src="${escapeHtml(page.preview_url)}" alt="第 ${escapeHtml(page.page)} 页" draggable="false" />
    <div id="annotationOverlay" class="annotation-overlay ${state.annotationSpaceDown ? 'is-pan' : ''}">${boxes.join('')}</div>
  </div>`;
  const overlay = $('#annotationOverlay');
  if (overlay) {
    overlay.addEventListener('pointerdown', annotationStartDraw);
  }
}

function triggerAnnotationImport() {
  const input = $('#annotationImportFile');
  if (input) input.click();
}

async function handleAnnotationImportFile(input) {
  const a = state.annotation;
  const file = input && input.files && input.files[0];
  if (input) input.value = '';
  if (!a || !file) return;
  if (a.dirty && !window.confirm('导入标注文件会覆盖当前未保存的修改，继续吗？')) return;
  const fd = new FormData();
  fd.append('file', file, file.name);
  try {
    toast('正在导入标注文件…');
    const ref = await api(`/api/tasks/${a.taskId}/annotation/import`, { method: 'POST', body: fd });
    applyAnnotationReference(ref);
    await loadTasks();
    toast(`标注已导入：${ref.question_count || 0} 题 / ${ref.fragment_count || 0} 片${ref.import_note ? ` · ${ref.import_note}` : ''}`);
  } catch (e) {
    toast(`导入失败：${e.message}`, true);
  }
}

function annotationPayloadQuestions(a) {
  return (a.questions || [])
    .map(q => ({
      number: String(q.number || '').trim(),
      fragments: (q.fragments || []).map(fr => ({ page: Number(fr.page), bbox: fr.bbox.map(Number) })),
    }))
    .filter(q => q.fragments.length);
}

function refreshAnnotationMeta(a = state.annotation) {
  if (!a) return;
  const badge = $('#annotationStatusBadge');
  const saved = !!(a.reference && a.reference.available && (a.reference.question_count || 0) > 0);
  if (badge) {
    const syncing = !!(a.saving || a.saveTimer);
    let text;
    if (saved) text = syncing ? '已标注 · 同步中…' : '已标注';
    else text = syncing ? '同步中…' : '未标注';
    badge.textContent = text;
    badge.className = `annotation-status-badge ${saved ? 'is-done' : 'is-none'}`;
  }
  const srcMeta = $('#annotationSourceMeta');
  if (srcMeta) {
    srcMeta.textContent = a.reference
      ? `来源：${a.reference.source_name || a.reference.source || '标注'}${a.reference.updated_at ? ` · ${fmtTime(a.reference.updated_at)}` : ''}`
      : '尚未标注';
  }
}

function scheduleAnnotationSave(delay = 220) {
  const a = state.annotation;
  if (!a) return;
  a.rev = (a.rev || 0) + 1;
  a.dirty = true;
  if (a.saveTimer) clearTimeout(a.saveTimer);
  a.saveTimer = setTimeout(() => {
    a.saveTimer = null;
    runAnnotationSave(a, true);
  }, delay);
  refreshAnnotationMeta(a);
}

function saveAnnotation(silent = false) {
  const a = state.annotation;
  if (!a) return Promise.resolve();
  if (!silent) a.advanceAfterSave = true;
  return runAnnotationSave(a, silent);
}

function runAnnotationSave(a, silent = true) {
  if (!a) return Promise.resolve();
  if (a.saveTimer) { clearTimeout(a.saveTimer); a.saveTimer = null; }
  if (a.saving) {
    return a.savingPromise || Promise.resolve();
  }
  const questions = annotationPayloadQuestions(a);
  const hadSaved = !!(a.reference && a.reference.available);
  if (!questions.length && !hadSaved) {
    a.dirty = false;
    refreshAnnotationMeta(a);
    return Promise.resolve();
  }
  const revAtStart = a.rev || 0;
  const uiSeqAtStart = a.uiSeq || 0;
  const taskId = a.taskId;
  a.saving = true;
  a.dirty = true;
  refreshAnnotationMeta(a);
  a.savingPromise = (async () => {
    try {
      let ref = null;
      if (questions.length) {
        ref = await api(`/api/tasks/${taskId}/annotation`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ questions }),
        });
      } else {
        await api(`/api/tasks/${taskId}/annotation`, { method: 'DELETE' });
      }
      if (state.annotation === a) {
        a.reference = ref && ref.available ? ref : null;
        if ((a.rev || 0) === revAtStart) {
          a.dirty = false;
          if (a.advanceAfterSave) {
            a.advanceAfterSave = false;
            if ((a.uiSeq || 0) === uiSeqAtStart) {
              // 新框同步完成后，默认落到末尾的空题，直接开始下一题。
              ensureAnnotationNewQuestion(a);
            } else {
              refreshAnnotationMeta(a);
            }
          } else {
            refreshAnnotationMeta(a);
          }
        } else {
          refreshAnnotationMeta(a);
        }
        if (!silent) {
          if (ref && ref.available) toast(`标注已同步：${ref.question_count || 0} 题 / ${ref.fragment_count || 0} 片`);
          else toast('标注已清空并同步');
        }
      }
      await loadTasks();
    } catch (e) {
      if (state.annotation === a) {
        a.dirty = true;
        refreshAnnotationMeta(a);
        toast(`自动同步失败：${e.message}`, true);
      }
    } finally {
      a.saving = false;
      a.savingPromise = null;
      if (state.annotation === a) refreshAnnotationMeta(a);
      const needMore = (a.rev || 0) !== revAtStart || a.saveAgain;
      a.saveAgain = false;
      if (needMore) {
        if (a.saveTimer) clearTimeout(a.saveTimer);
        a.saveTimer = setTimeout(() => {
          a.saveTimer = null;
          runAnnotationSave(a, true);
        }, 60);
      }
    }
  })();
  return a.savingPromise;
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

function evalHumanVerdictPill(v) {
  if (v === 'pass') return '<span class="eval-pill human-pass">Human pass</span>';
  if (v === 'fail') return '<span class="eval-pill human-fail">Human fail</span>';
  return '';
}

function evalHumanSummary(res) {
  const h = (res && res.human) || {};
  const totalRef = Number(h.total_ref ?? (res && res.summary && res.summary.total_ref_questions) ?? 0);
  const passed = Number(h.passed ?? 0);
  return {
    passed,
    totalRef,
    passRate: h.pass_rate != null ? Number(h.pass_rate) : (totalRef ? passed / totalRef * 100 : 0),
    explicitReviewed: Number(h.explicit_reviewed || 0),
    explicitPass: Number(h.explicit_pass || 0),
    explicitFail: Number(h.explicit_fail || 0),
  };
}

function evalFinalSummary(res) {
  const f = res && res.final;
  if (f) {
    return {
      passed: Number(f.passed || 0),
      totalRef: Number(f.total_ref || 0),
      passRate: Number(f.pass_rate || 0),
      fullyPassed: !!f.fully_passed,
    };
  }
  const s = (res && res.summary) || {};
  const llm = (res && res.llm) || {};
  const totalRef = Number(s.total_ref_questions || 0);
  const passed = Number(s.passed || 0) + (llm.enabled && !llm.error ? Number(llm.pass || 0) : 0);
  return {
    passed, totalRef,
    passRate: totalRef ? passed / totalRef * 100 : 0,
    fullyPassed: !!(totalRef > 0 && passed >= totalRef && Number(s.extra_pred_questions || 0) === 0),
  };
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
  const orderParam = q.order_idx != null ? `&order_idx=${Number(q.order_idx)}` : '';
  const url = `/api/runs/${runId}/compare?question_no=${encodeURIComponent(q.question_no)}&occurrence=${occ}&side=${side}${orderParam}&v=20261226a`;
  return `<figure class="eval-compare-pane">
    <figcaption>${tag}${label}</figcaption>
    <div class="eval-compare-body" data-src="${url}">
      <span class="compare-loading">展开后加载…</span>
    </div>
  </figure>`;
}

function renderHumanReviewBar(res, q, evalId) {
  if (!evalId || q.passed || q.type === 'extra_pred' || q.order_idx == null) return '';
  const runId = Number(res.run_id);
  const orderIdx = Number(q.order_idx);
  const v = q.human_verdict || null;
  const explicit = !!q.human_explicit;
  const sourceText = explicit ? '人工改判' : '默认跟随 LLM';
  const updated = q.human_updated_at ? `<span class="eval-human-time">${escapeHtml(fmtTime(q.human_updated_at))}</span>` : '';
  const note = q.human_note ? `<span class="eval-human-note">${escapeHtml(q.human_note)}</span>` : '';
  const currentText = v
    ? `<span class="eval-human-current ${v}">当前：Human ${v}（${sourceText}）</span>`
    : '<span class="eval-human-current pending">LLM 未判定 · 尚未人工复测</span>';
  return `<div class="eval-human-row">
    <span class="eval-human-label">人工复测</span>
    <button type="button" class="btn btn-sm ${v === 'pass' ? 'human-pass-active' : 'btn-ghost'}" onclick="setHumanVerdict(${Number(evalId)}, ${runId}, ${orderIdx}, 'pass')">Human pass</button>
    <button type="button" class="btn btn-sm ${v === 'fail' ? 'human-fail-active' : 'btn-ghost'}" onclick="setHumanVerdict(${Number(evalId)}, ${runId}, ${orderIdx}, 'fail')">Human fail</button>
    ${explicit ? `<button type="button" class="btn btn-sm btn-ghost" onclick="setHumanVerdict(${Number(evalId)}, ${runId}, ${orderIdx}, null)">恢复跟随 LLM</button>` : ''}
    ${currentText}
    ${updated}${note}
  </div>`;
}

function renderEvalQuestionList(res, evalId) {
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
    const key = `${runId}:${q.order_idx != null ? q.order_idx : `q_${q.question_no}_${occ}`}`;
    return `<details class="eval-question-row ${q.passed ? '' : 'flagged'}" data-order-key="${escapeHtml(key)}" ontoggle="loadEvalCompare(this)">
      <summary class="eval-question-summary">
        <span class="eval-qno">Q${escapeHtml(q.question_no)}${occ ? `（同号第 ${occ + 1} 个）` : ''}</span>
        ${statusText}
        ${diff}
        ${rr ? evalVerdictPill(rr.verdict) : ''}
        ${evalHumanVerdictPill(q.human_verdict)}
        <span class="eval-expand-hint">展开对比</span>
      </summary>
      <div class="eval-question-body">
        <div class="eval-compare-grid">
          ${evalComparePane(runId, q, 'ref')}
          ${evalComparePane(runId, q, 'pred')}
        </div>
        ${llmLine}
        ${renderHumanReviewBar(res, q, evalId)}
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

function collectOpenEvalQuestions(root) {
  const open = new Set();
  if (!root) return open;
  for (const d of root.querySelectorAll('details.eval-question-row[open]')) {
    if (d.dataset.orderKey) open.add(d.dataset.orderKey);
  }
  return open;
}

function restoreOpenEvalQuestions(root, openKeys) {
  if (!root || !openKeys || !openKeys.size) return;
  for (const d of root.querySelectorAll('details.eval-question-row')) {
    if (d.dataset.orderKey && openKeys.has(d.dataset.orderKey)) {
      d.open = true;
      loadEvalCompare(d);
    }
  }
}

async function setHumanVerdict(evalId, runId, orderIdx, verdict) {
  const ctx = state.evaluation;
  if (!ctx) return;
  try {
    const updated = await api(`/api/evaluations/${Number(evalId)}/human-reviews`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ order_idx: Number(orderIdx), verdict }),
    });
    if (state.evaluation !== ctx) return;
    if (ctx.mode === 'run') {
      const wrap = $('#evalResult');
      const openQs = collectOpenEvalQuestions(wrap);
      ctx.cached = updated;
      showEvaluationRecord(updated);
      restoreOpenEvalQuestions(wrap, openQs);
      updateEvalButtonState();
    } else if (ctx.lastBatch) {
      const item = (ctx.lastBatch.items || []).find(it => Number(it.id) === Number(evalId));
      if (item) Object.assign(item, updated);
      const wrap = $('#evalResult');
      if (wrap) {
        const openBatches = new Set(Array.from(wrap.querySelectorAll('details.eval-batch-details[open]')).map(d => d.dataset.evalId));
        const openQs = collectOpenEvalQuestions(wrap);
        wrap.innerHTML = renderBatchEvalHtml(ctx.lastBatch);
        for (const d of wrap.querySelectorAll('details.eval-batch-details')) {
          if (openBatches.has(d.dataset.evalId)) d.open = true;
        }
        restoreOpenEvalQuestions(wrap, openQs);
      }
    }
    toast(verdict === 'pass' ? '已标记 Human pass' : verdict === 'fail' ? '已标记 Human fail' : '已恢复跟随 LLM 结论');
  } catch (e) {
    toast(`保存人工复测失败: ${e.message}`, true);
  }
}

function renderEvalDetailHtml(res, meta) {
  if (!res) return '';
  if (res.available === false) {
    return `<div class="eval-empty">${escapeHtml(res.message || meta?.error || '评测不可用')}</div>`;
  }
  const s = res.summary || {};
  const llm = res.llm || {};
  const totalRef = Number(s.total_ref_questions || 0);
  const llmCombined = Number(s.passed || 0) + Number(llm.pass || 0);
  const llmAllPass = !llm.error && totalRef > 0 && llmCombined >= totalRef && Number(s.extra_pred_questions || 0) === 0;
  const hum = evalHumanSummary(res);
  const fin = evalFinalSummary(res);
  const extra = Number(s.extra_pred_questions || 0);
  const humanAllPass = !!(totalRef > 0 && hum.passed >= totalRef && extra === 0);
  const finalUnavailable = !!(llm.enabled && llm.error && !hum.explicitReviewed);
  const llmValue = !llm.enabled || llm.error ? '—' : `${fmtNum(llmCombined)} / ${fmtNum(totalRef)}`;
  const llmSub = !llm.enabled ? '未执行 LLM 复测'
    : llm.error ? escapeHtml(llm.error)
      : (llm.used != null ? `调用 ${fmtNum(llm.used)} 次 · ${escapeHtml(llm.model || 'deepseek-flash')}` : '');
  const humanSub = hum.explicitReviewed
    ? `默认跟随 LLM · 已人工改判 ${fmtNum(hum.explicitReviewed)} 题`
    : '默认跟随 LLM 复测结果';
  const llmCard = `
    <div class="eval-card ${llm.enabled && !llm.error && llmAllPass ? 'pass' : ''}"><div class="eval-card-label">LLM 复测</div>
      <div class="eval-card-value">${llmValue}</div>
      <div class="eval-card-sub">${llmSub}</div>
    </div>`;
  const finalCard = `
    <div class="eval-card ${!finalUnavailable && fin.fullyPassed ? 'pass' : ''}"><div class="eval-card-label">最终通过率</div>
      <div class="eval-card-value">${finalUnavailable ? '—' : `${fin.passRate.toFixed(2)}%`}</div>
      <div class="eval-card-sub">人工终裁优先 · 默认跟随 LLM</div>
    </div>`;
  return `
    <div class="eval-summary-strip">
      <div class="eval-card ${s.fully_passed ? 'pass' : 'flag'}"><div class="eval-card-label">严格通过</div>
        <div class="eval-card-value">${fmtNum(s.passed)} / ${fmtNum(totalRef)}</div>
        <div class="eval-card-sub">题目完全匹配（0 容差）</div>
      </div>
      ${llmCard}
      <div class="eval-card ${humanAllPass ? 'pass' : ''}"><div class="eval-card-label">人工复测</div>
        <div class="eval-card-value">${fmtNum(hum.passed)} / ${fmtNum(totalRef)}</div>
        <div class="eval-card-sub">${humanSub}</div>
      </div>
      ${finalCard}
    </div>
    <div class="eval-section-title" style="display:flex;justify-content:space-between;align-items:center">逐题结果
      ${res.task_id != null && res.run_id != null ? `<button type="button" class="btn btn-ghost btn-sm" onclick="openRunAnnotatedGallery(${Number(res.task_id)}, ${Number(res.run_id)})" title="查看本次评测的预测切题标注（原页红框）">查看标注</button>` : ''}
    </div>
    ${renderEvalQuestionList(res, meta && meta.id)}`;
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
  const llmBtn = $('#evalLlmBtn');
  const sel = $('#evalStrategySelect');
  if (!ctx || !btn || !llmBtn) return;
  btn.textContent = '评测';
  llmBtn.textContent = 'LLM 复测';
  if (ctx.mode === 'collection' && sel) sel.disabled = !!ctx.running;
  if (ctx.running) {
    btn.disabled = true;
    llmBtn.disabled = true;
    btn.textContent = ctx.runningAction === 'llm' ? '评测' : '评测中…';
    llmBtn.textContent = ctx.runningAction === 'llm' ? 'LLM 复测中…' : 'LLM 复测';
    return;
  }
  if (ctx.mode === 'collection') {
    const strictDone = !!ctx.strictCompleted;
    btn.disabled = false;
    const versionText = ctx.strategy ? `统一版本「${(ctx.options?.strategies || []).find(s => s.strategy === ctx.strategy)?.label || ctx.strategy}」` : '各任务最新一次成功切题结果';
    btn.title = `对已勾选任务的${versionText}执行评测（复用已有缓存）`;
    llmBtn.disabled = !strictDone;
    llmBtn.title = strictDone ? '仅对严格未通过项执行 LLM 复测（deepseek-flash，会产生调用费用）' : '请先完成评测';
    return;
  }
  const rec = ctx.cached;
  const res = rec && rec.result;
  const strictDone = !!(rec && rec.status === 'completed' && res && res.available !== false);
  btn.disabled = !!(res && res.available === false);
  btn.title = btn.disabled ? '该任务没有可评测的标准标注' : '执行严格评测（已有缓存会直接复用）';
  const s = (res && res.summary) || {};
  const llmRes = (res && res.llm) || {};
  const llmDone = !!(llmRes.enabled && !llmRes.error);
  const hasFlags = (s.flagged || 0) > 0 || (s.missing_pred_questions || 0) > 0 || (s.extra_pred_questions || 0) > 0;
  if (!strictDone) {
    llmBtn.disabled = true;
    llmBtn.title = '请先完成评测';
  } else if (!hasFlags) {
    llmBtn.disabled = true;
    llmBtn.title = '严格评测已全部通过，无需 LLM 复测';
  } else {
    llmBtn.disabled = false;
    llmBtn.title = llmDone ? 'LLM 复测已完成，点击复用缓存结果' : '仅对严格未通过项执行 LLM 复测（deepseek-flash，会产生调用费用）';
  }
}

function showEvaluationRecord(ev) {
  const wrap = $('#evalResult');
  const progress = $('#evalProgress');
  if (!wrap || !ev) return;
  if (ev.status === 'pending' || ev.status === 'running') {
    progress.classList.remove('hidden');
    progress.textContent = ev.llm_enabled ? 'LLM 复测进行中（仅复核严格未通过项，可能需要数十秒）…' : '评测进行中…';
    if (ev.result) wrap.innerHTML = `<div class="eval-meta-line">${escapeHtml(evalMetaLine(ev))}</div>${renderEvalDetailHtml(ev.result, ev)}`;
    return;
  }
  if (ev.status === 'invalidated') {
    progress.classList.add('hidden');
    wrap.innerHTML = '<div class="error-box">标准标注已修改，原评测缓存已失效。请点击上方「评测」重新评测（需要 LLM 复核时再点「LLM 复测」）。</div>';
    return;
  }
  progress.classList.add('hidden');
  wrap.innerHTML = `<div class="eval-meta-line">${escapeHtml(evalMetaLine(ev))} · ${escapeHtml(fmtTime(ev.finished_at || ev.created_at))}</div>`
    + (ev.status === 'failed' ? `<div class="error-box">${escapeHtml(ev.error || '评测失败')}</div>` : renderEvalDetailHtml(ev.result, ev));
}

async function openEvaluateModal(mode) {
  const strategyBox = $('#evalStrategyBox');
  if (mode === 'collection') {
    const c = state.currentCollection;
    if (!c) { toast('请先进入评测集', true); return; }
    const selected = selectedTasks();
    if (!selected.length) { toast('请先勾选任务', true); return; }
    const taskIds = selected.map(t => t.id);
    state.evaluation = {
      mode: 'collection', collectionId: c.id, taskIds, strategy: '', options: null,
      token: Date.now(), running: false, strictCompleted: false, llmCompleted: false,
    };
    $('#evalModalTitle').textContent = `批量评测 · ${c.name}`;
    $('#evalTargetHint').classList.remove('hidden');
    $('#evalTargetHint').textContent = `已选 ${selected.length} 个任务：${selected.map(t => t.name).join('、')}`;
    if (strategyBox) strategyBox.classList.remove('hidden');
  } else {
    const run = state.activeRun;
    const detail = state.resultDetail;
    if (!run || !detail || !detail.task) { toast('请先打开一个切题结果', true); return; }
    if (run.status !== 'success') { toast('当前结果尚未切题成功，无法评测', true); return; }
    state.evaluation = { mode: 'run', runId: run.id, taskId: detail.task.id, token: Date.now(), running: false, cached: null };
    $('#evalModalTitle').textContent = `评测 · ${detail.task.name || ''}`;
    $('#evalTargetHint').classList.remove('hidden');
    $('#evalTargetHint').textContent = `当前结果：${currentRunSummary(run)}`;
    if (strategyBox) strategyBox.classList.add('hidden');
  }
  $('#evalProgress').classList.add('hidden');
  $('#evalProgress').textContent = '';
  $('#evalResult').innerHTML = '';
  updateEvalButtonState();
  openModal('#evalModal');
  if (mode !== 'run') {
    await loadEvalStrategyOptions(state.evaluation);
    return;
  }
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
        ctx.runningAction = cached.llm_enabled ? 'llm' : 'strict';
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

function updateEvalStrategyHint() {
  const ctx = state.evaluation;
  const hint = $('#evalStrategyHint');
  const sel = $('#evalStrategySelect');
  if (!ctx || ctx.mode !== 'collection' || !hint) return;
  if (sel) sel.value = ctx.strategy || '';
  const opts = ctx.options || { task_count: (ctx.taskIds || []).length, strategies: [] };
  if (!ctx.strategy) {
    hint.textContent = '默认沿用各任务最新一次成功切题结果（不同任务可能混用不同策略/版本）；也可以在这里统一选择一个版本。';
    return;
  }
  const item = (opts.strategies || []).find(s => s.strategy === ctx.strategy);
  if (!item) {
    hint.textContent = '';
    return;
  }
  const missing = Number(item.missing_count || 0);
  hint.textContent = `已统一选择「${item.label}」：${item.task_count}/${opts.task_count || 0} 个任务有该版本结果`
    + (missing ? `；其余 ${missing} 个任务将跳过。` : '。');
}

function renderEvalStrategyOptions(ctx) {
  const sel = $('#evalStrategySelect');
  const box = $('#evalStrategyBox');
  if (!sel || !box) return;
  box.classList.remove('hidden');
  const opts = ctx.options || { task_count: (ctx.taskIds || []).length, strategies: [] };
  const parts = ['<option value="">各任务最新成功结果（不统一版本）</option>'];
  for (const s of (opts.strategies || [])) {
    const label = `${s.label || s.strategy}（${s.task_count}/${opts.task_count} 个任务可用）`;
    parts.push(`<option value="${escapeHtml(s.strategy)}">${escapeHtml(label)}</option>`);
  }
  sel.innerHTML = parts.join('');
  sel.value = ctx.strategy || '';
  sel.disabled = !!ctx.running;
  updateEvalStrategyHint();
}

function updateEvalStrategy(value) {
  const ctx = state.evaluation;
  if (!ctx || ctx.mode !== 'collection') return;
  const next = value || '';
  if ((ctx.strategy || '') === next) {
    updateEvalStrategyHint();
    return;
  }
  ctx.strategy = next;
  ctx.strictCompleted = false;
  ctx.llmCompleted = false;
  const wrap = $('#evalResult');
  if (wrap) wrap.innerHTML = '';
  const progress = $('#evalProgress');
  if (progress) {
    progress.classList.add('hidden');
    progress.textContent = '';
  }
  updateEvalStrategyHint();
  updateEvalButtonState();
}

async function loadEvalStrategyOptions(ctx) {
  const sel = $('#evalStrategySelect');
  const box = $('#evalStrategyBox');
  if (!box || !sel) return;
  box.classList.remove('hidden');
  sel.innerHTML = '<option value="">加载可选版本…</option>';
  sel.disabled = true;
  try {
    const opts = await api(`/api/collections/${ctx.collectionId}/evaluation-options?task_ids=${ctx.taskIds.join(',')}`);
    if (state.evaluation !== ctx) return;
    ctx.options = opts;
  } catch (e) {
    if (state.evaluation !== ctx) return;
    ctx.options = { task_count: ctx.taskIds.length, strategies: [] };
  }
  renderEvalStrategyOptions(ctx);
}

async function startEvaluation(action = 'strict') {
  const ctx = state.evaluation;
  if (!ctx) return;
  const llm = action === 'llm';
  if (llm) {
    const llmBtn = $('#evalLlmBtn');
    if (!llmBtn || llmBtn.disabled) return;
  }
  const progress = $('#evalProgress');
  progress.classList.remove('hidden');
  progress.textContent = llm ? '正在提交 LLM 复测任务…' : '正在提交评测任务…';
  ctx.running = true;
  ctx.runningAction = action;
  if (ctx.mode === 'collection' && !llm) {
    ctx.strictCompleted = false;
    ctx.llmCompleted = false;
  }
  updateEvalButtonState();
  try {
    if (ctx.mode === 'collection') {
      const payload = { llm, task_ids: ctx.taskIds };
      if (ctx.strategy) payload.strategy = ctx.strategy;
      const batch = await api(`/api/collections/${ctx.collectionId}/evaluate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      });
      progress.textContent = `已提交 ${batch.count} 个任务的${llm ? ' LLM 复测' : '评测'}（复用缓存 ${batch.reused || 0} 个）…`;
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

function evalTaskFullState(it) {
  const s = (it && it.result && it.result.summary) || {};
  const llm = (it && it.result && it.result.llm) || {};
  const total = Number(s.total_ref_questions || 0);
  const passed = Number(s.passed || 0);
  const extra = Number(s.extra_pred_questions || 0);
  const missing = Number(s.missing_pred_questions || 0);
  const strictFull = !!(it && it.status === 'completed' && total > 0 && extra === 0 && missing === 0
    && (s.fully_passed !== undefined ? !!s.fully_passed : passed >= total));
  const llmOk = !!(llm.enabled && !llm.error && Number(llm.pending || 0) === 0);
  const fin = it && it.result && it.result.final;
  const finalFull = fin
    ? !!(it.status === 'completed' && fin.fully_passed)
    : (strictFull || (llmOk && total > 0 && extra === 0 && missing === 0
      && (passed + Number(llm.pass || 0)) >= total));
  return { strictFull, finalFull, llmOk };
}

function batchEvalSummaryStats(batch) {
  const items = (batch && batch.items) || [];
  const completed = items.filter(it => it.status === 'completed' && it.result && it.result.summary);
  let totalRef = 0, passed = 0, pred = 0, extra = 0;
  let llmUsed = 0, llmPass = 0, llmError = '';
  let llmEnabled = false;
  let finalPassed = 0, humanPassed = 0, humanExplicitReviewed = 0;
  for (const it of completed) {
    const s = it.result.summary || {};
    totalRef += Number(s.total_ref_questions || 0);
    passed += Number(s.passed || 0);
    pred += Number(s.pred_questions || 0);
    extra += Number(s.extra_pred_questions || 0);
    const hum = evalHumanSummary(it.result);
    humanPassed += hum.passed;
    humanExplicitReviewed += hum.explicitReviewed;
    finalPassed += evalFinalSummary(it.result).passed;
  }
  for (const it of items) {
    const llm = it.result && it.result.llm;
    if (!llm) continue;
    if (llm.enabled) llmEnabled = true;
    if (llm.error && !llmError) llmError = llm.error;
    llmUsed += Number(llm.used || 0);
    llmPass += Number(llm.pass || 0);
  }
  return {
    doneCount: completed.length,
    totalRef, passed, pred, extra,
    llmEnabled, llmUsed, llmPass, llmError,
    llmCombinedPassed: passed + llmPass,
    finalPassed, humanPassed, humanExplicitReviewed,
  };
}

function renderBatchEvalSummaryHtml(batch) {
  const s = batchEvalSummaryStats(batch);
  if (!s.doneCount) return '';
  const strictAllPassed = s.totalRef > 0 && s.passed >= s.totalRef && s.extra === 0;
  const finalRate = s.totalRef ? (s.finalPassed / s.totalRef * 100) : 0;
  const finalUnavailable = !!(s.llmEnabled && s.llmError && !s.humanExplicitReviewed);
  const finalAllPassed = !finalUnavailable && s.totalRef > 0 && s.finalPassed >= s.totalRef && s.extra === 0;
  const llmAllPass = s.llmEnabled && !s.llmError && s.totalRef > 0 && s.llmCombinedPassed >= s.totalRef && s.extra === 0;
  const humanAllPass = s.totalRef > 0 && s.humanPassed >= s.totalRef && s.extra === 0;
  const llmValue = !s.llmEnabled || s.llmError ? '—' : `${fmtNum(s.llmCombinedPassed)} / ${fmtNum(s.totalRef)}`;
  const llmSub = !s.llmEnabled ? '未执行 LLM 复测'
    : s.llmError ? escapeHtml(s.llmError)
      : `调用 ${fmtNum(s.llmUsed)} 次 · deepseek-flash`;
  const humanSub = s.humanExplicitReviewed
    ? `默认跟随 LLM · 已人工改判 ${fmtNum(s.humanExplicitReviewed)} 题`
    : '默认跟随 LLM 复测结果';
  return `
    <div class="eval-summary-strip eval-summary-strip-batch">
      <div class="eval-card ${strictAllPassed ? 'pass' : 'flag'}"><div class="eval-card-label">严格通过</div>
        <div class="eval-card-value">${fmtNum(s.passed)} / ${fmtNum(s.totalRef)}</div>
        <div class="eval-card-sub">题目完全匹配（0 容差）</div>
      </div>
      <div class="eval-card ${llmAllPass ? 'pass' : ''}"><div class="eval-card-label">LLM 复测</div>
        <div class="eval-card-value">${llmValue}</div>
        <div class="eval-card-sub">${llmSub}</div>
      </div>
      <div class="eval-card ${humanAllPass ? 'pass' : ''}"><div class="eval-card-label">人工复测</div>
        <div class="eval-card-value">${fmtNum(s.humanPassed)} / ${fmtNum(s.totalRef)}</div>
        <div class="eval-card-sub">${humanSub}</div>
      </div>
      <div class="eval-card ${finalAllPassed ? 'pass' : ''}"><div class="eval-card-label">最终通过率</div>
        <div class="eval-card-value">${finalUnavailable ? '—' : `${finalRate.toFixed(2)}%`}</div>
        <div class="eval-card-sub">人工终裁优先 · 默认跟随 LLM</div>
      </div>
    </div>`;
}

function evalItemBadCaseCount(it) {
  if (!it || it.status !== 'completed' || !it.result || !it.result.summary) return -1;
  const s = it.result.summary || {};
  const fin = evalFinalSummary(it.result);
  const total = Number(fin.totalRef || s.total_ref_questions || 0);
  if (total <= 0) return -1;
  const extra = Number(s.extra_pred_questions || 0);
  return Math.max(0, total - fin.passed) + extra;
}

function evalBatchSortMode() {
  return (state.evaluation && state.evaluation.batchSort) === 'bad_case' ? 'bad_case' : 'default';
}

function toggleBatchEvalSort() {
  const ctx = state.evaluation;
  if (!ctx) return;
  ctx.batchSort = evalBatchSortMode() === 'bad_case' ? 'default' : 'bad_case';
  if (ctx.lastBatch) {
    const wrap = $('#evalResult');
    if (wrap) {
      const openBatches = new Set(Array.from(wrap.querySelectorAll('details.eval-batch-details[open]')).map(d => d.dataset.evalId));
      const openQs = collectOpenEvalQuestions(wrap);
      wrap.innerHTML = renderBatchEvalHtml(ctx.lastBatch);
      for (const d of wrap.querySelectorAll('details.eval-batch-details')) {
        if (openBatches.has(d.dataset.evalId)) d.open = true;
      }
      restoreOpenEvalQuestions(wrap, openQs);
    }
  }
}

function renderBatchEvalHtml(batch) {
  const sortMode = evalBatchSortMode();
  let rows = (batch.items || []).slice();
  if (sortMode === 'bad_case') {
    rows.sort((a, b) => evalItemBadCaseCount(b) - evalItemBadCaseCount(a));
  }
  const stats = batchEvalSummaryStats(batch);
  const summaryHtml = renderBatchEvalSummaryHtml(batch);
  const finalUnavailable = !!(stats.llmEnabled && stats.llmError && !stats.humanExplicitReviewed);
  const finalRate = stats.totalRef ? (stats.finalPassed / stats.totalRef * 100) : 0;
  const totalHtml = stats.doneCount
    ? `<div class="eval-batch-total">合计：${stats.doneCount} 个任务可评测 · 严格通过 ${fmtNum(stats.passed)}/${fmtNum(stats.totalRef)}（${stats.totalRef ? (stats.passed / stats.totalRef * 100).toFixed(2) : '0.00'}%） · 最终通过 ${fmtNum(stats.finalPassed)}/${fmtNum(stats.totalRef)}（${finalUnavailable ? '—' : `${finalRate.toFixed(2)}%`}）</div>`
    : '';
  const sortBar = `<div class="eval-actions" style="margin:0 0 8px;align-items:center">
      <span style="color:var(--muted);font-size:12px">排序：${sortMode === 'bad_case' ? 'Bad Case 从多到少（最终未通过题数）' : '默认顺序'}</span>
      <button type="button" class="btn ${sortMode === 'bad_case' ? 'btn-ghost-blue' : 'btn-ghost'} btn-sm" onclick="toggleBatchEvalSort()">${sortMode === 'bad_case' ? '恢复默认排序' : '按 Bad Case 从多到少排序'}</button>
    </div>`;
  const listHtml = `<div class="eval-batch-list">${rows.map(it => {
    const s = it.result && it.result.summary || {};
    const llm = it.result && it.result.llm || {};
    const hum = evalHumanSummary(it.result || {});
    const tf = evalTaskFullState(it);
    const hasRef = it.status === 'completed' && Number(s.total_ref_questions || 0) > 0;
    const taskTag = hasRef ? ` · Task ${tf.strictFull ? '全过' : '未全过'}` : '';
    const finalTagEnabled = hum.explicitReviewed > 0 || (llm.enabled && !llm.error);
    const llmTaskTag = (hasRef && finalTagEnabled)
      ? ` · Task 最终${tf.finalFull ? '全过' : '未全过'}` : '';
    const statusText = it.status === 'pending' ? '排队中' : it.status === 'running' ? '评测中…' : it.status === 'completed' ? '完成' : it.status === 'unavailable' ? '无标准标注' : '失败';
    const llmText = llm.enabled && it.status === 'completed' && !llm.error
      ? `LLM ${fmtNum(llm.pass)} pass / ${fmtNum(llm.fail)} fail${llmTaskTag}`
      : (llm.error || '');
    const humanText = hum.totalRef > 0
      ? `<span class="eval-batch-human">人工 ${fmtNum(hum.passed)}/${fmtNum(hum.totalRef)}${hum.explicitReviewed ? `（改判 ${fmtNum(hum.explicitReviewed)} 题）` : ''}</span>` : '';
    const evalCell = `<span class="eval-batch-llm">${llmText ? `<span>${escapeHtml(llmText)}</span>` : ''}${humanText}</span>`;
    const head = `<div class="eval-batch-row">
      <span class="eval-batch-task">${escapeHtml(it.task_name || `任务 #${it.task_id}`)}</span>
      <span class="eval-batch-method">${escapeHtml(it.strategy_label || it.strategy || `run #${it.run_id}`)}</span>
      <span class="eval-batch-status">${statusText}</span>
      <span class="eval-batch-score">${it.status === 'completed' ? `严格 ${fmtNum(s.passed)}/${fmtNum(s.total_ref_questions)} (${Number(s.pass_rate || 0).toFixed(1)}%)${taskTag}` : (it.error || '')}</span>
      ${evalCell}
      <span class="eval-batch-actions">${it.run_id != null ? `<button type="button" class="btn btn-ghost btn-sm" onclick="openRunAnnotatedGallery(${Number(it.task_id)}, ${Number(it.run_id)})" title="查看该方法本次评测的预测切题标注（原页红框）">查看标注</button>` : ''}</span>
    </div>`;
    if (it.status === 'completed' && it.result && (it.result.question_results || []).length) {
      return `<div class="eval-batch-item">${head}<details class="eval-batch-details" data-eval-id="${Number(it.id)}"><summary>逐题结果（点击题目展开对比）</summary>${renderEvalQuestionList(it.result, it.id)}</details></div>`;
    }
    return `<div class="eval-batch-item">${head}</div>`;
  }).join('')}</div>`;
  return `${summaryHtml}${totalHtml}${sortBar}${listHtml}`;
}

async function pollEvaluationBatch(batchId, ctx, llm) {
  const wrap = $('#evalResult');
  const progress = $('#evalProgress');
  while (state.evaluation === ctx) {
    const batch = await api(`/api/evaluation-batches/${batchId}`);
    ctx.lastBatch = batch;
    wrap.innerHTML = renderBatchEvalHtml(batch);
    const stats = batchEvalSummaryStats(batch);
    progress.textContent = batch.finished
      ? `评测完成：${batch.total} 个任务，已完成 ${stats.doneCount} 个，合计严格通过 ${stats.passed}/${stats.totalRef}，最终通过 ${stats.finalPassed}/${stats.totalRef}`
      : `评测中 ${batch.done}/${batch.total}${llm ? '（LLM 复测进行中）' : ''}…`;
    if (batch.finished) {
      ctx.running = false;
      ctx.runningAction = null;
      if (llm) ctx.llmCompleted = true;
      else ctx.strictCompleted = true;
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

function uploadFileStem(filename) {
  const s = String(filename || '').trim();
  return s.replace(/\.[^.\\/]+$/, '');
}

function defaultUploadTaskName(files = state.uploadFiles) {
  const first = (files || [])[0];
  return first ? uploadFileStem(first.name) : '';
}

function syncUploadNameFromFiles() {
  if (!state.uploadNameAuto) return;
  const input = $('#uploadName');
  if (input) input.value = defaultUploadTaskName(state.uploadFiles || []);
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
  state.uploadNameAuto = true;
  openModal('#uploadModal');
  $('#uploadForm').reset();
  $('#uploadName').value = '';
  $('#uploadFilePreview').innerHTML = '';
  $('#uploadStatus').textContent = '';
  const hint = $('#uploadCollectionHint');
  if (hint) hint.textContent = state.currentCollection
    ? `上传目标评测集：${state.currentCollection.name}` : '未选择评测集';
  renderUploadPreview();
  $('#uploadName').focus();
}
function closeUpload() {
  closeModal('#uploadModal');
}
function renderUploadPreview() {
  const files = state.uploadFiles || [];
  syncUploadNameFromFiles();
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
  const finalName = name || defaultUploadTaskName(files);
  if (!finalName) { toast('请填写任务名称或选择文件', true); return; }
  if (!files.length) { toast('请选择试卷文件', true); return; }
  if (!state.currentCollection) { toast('请先进入一个评测集', true); return; }
  const fd = new FormData();
  fd.append('name', finalName);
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
    ? `上传目标评测集：${state.currentCollection.name}` : '未选择评测集';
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
  if (!state.currentCollection) { toast('请先进入一个评测集', true); return; }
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
  state.pendingDeleteTaskIds = [];
  state.pendingDeleteCollectionId = null;
  $('#confirmTitle').textContent = '确认删除任务';
  $('#confirmMessage').textContent = `确定删除任务「${t.name}」吗？其文件、切题记录和运行产物将一并删除。`;
  resetConfirmButton('确认删除', 'btn btn-danger');
  openModal('#confirmModal');
}

function askBatchDeleteTasks() {
  const tasks = selectedTasks();
  if (!tasks.length) { toast('请先勾选任务', true); return; }
  state.pendingConfirmAction = 'delete-tasks';
  state.pendingDeleteTaskIds = tasks.map(t => t.id);
  state.pendingDeleteTaskId = null;
  state.pendingDeleteCollectionId = null;
  $('#confirmTitle').textContent = '确认批量删除任务';
  $('#confirmMessage').textContent = `确定删除已勾选的 ${tasks.length} 个任务吗？其文件、切题记录和运行产物将一并删除，不可恢复。`;
  resetConfirmButton('确认删除', 'btn btn-danger');
  openModal('#confirmModal');
}

function askDeleteCollection(collectionId) {
  const c = state.collections.find(x => x.id === collectionId);
  if (!c) return;
  if (c.task_count > 0) {
    toast(`评测集内仍有 ${c.task_count} 个任务，请先清空后再删除评测集`, true);
    return;
  }
  state.pendingConfirmAction = 'delete-collection';
  state.pendingDeleteCollectionId = collectionId;
  state.pendingDeleteTaskId = null;
  state.pendingDeleteTaskIds = [];
  $('#confirmTitle').textContent = '确认删除评测集';
  $('#confirmMessage').textContent = `确定删除空的评测集「${c.name}」吗？删除后不可恢复。`;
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
  if (state.pendingConfirmAction === 'delete-tasks') {
    await confirmBatchDeleteTasks();
    return;
  }
  await confirmDeleteTask();
}

async function confirmBatchDeleteTasks() {
  const taskIds = (state.pendingDeleteTaskIds || []).slice();
  if (!taskIds.length) return;
  const btn = $('#confirmOkBtn');
  btn.disabled = true;
  let ok = 0;
  let fail = 0;
  let lastErr = '';
  try {
    for (const taskId of taskIds) {
      try {
        await api(`/api/tasks/${taskId}`, { method: 'DELETE' });
        ok++;
      } catch (e) {
        fail++;
        lastErr = e.message;
      }
    }
    state.pendingDeleteTaskIds = [];
    state.pendingDeleteTaskId = null;
    state.pendingConfirmAction = null;
    closeModal('#confirmModal');
    state.selectedTaskIds = new Set(Array.from(state.selectedTaskIds).filter(id => !taskIds.includes(id)));
    state.taskSelectAnchorId = null;
    await loadCollections();
    await loadTasks();
    if (fail) toast(`已删除 ${ok} 个任务，失败 ${fail} 个（${lastErr}）`, true);
    else toast(`已删除 ${ok} 个任务`);
  } catch (e) {
    toast(`批量删除失败: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function confirmDeleteTask() {
  const taskId = state.pendingDeleteTaskId;
  const collectionId = state.pendingDeleteCollectionId;
  if (taskId == null && collectionId == null) return;
  const btn = $('#confirmOkBtn');
  btn.disabled = true;
  try {
    if (collectionId != null) {
      await api(`/api/collections/${collectionId}`, { method: 'DELETE' });
      state.pendingDeleteCollectionId = null;
      state.pendingConfirmAction = null;
      closeModal('#confirmModal');
      await loadCollections();
      toast('评测集已删除');
      return;
    }
    await api(`/api/tasks/${taskId}`, { method: 'DELETE' });
    state.pendingDeleteTaskId = null;
    state.pendingConfirmAction = null;
    closeModal('#confirmModal');
    await loadCollections();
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

/* ---------- monitoring ---------- */
function stopMonitorAutoRefresh() {
  if (state.monitorTimer) {
    clearInterval(state.monitorTimer);
    state.monitorTimer = null;
  }
}

function startMonitorAutoRefresh() {
  stopMonitorAutoRefresh();
  state.monitorTimer = setInterval(() => {
    if (state.view === 'monitor' && !document.hidden) loadMonitor(false);
  }, 5000);
}

function fmtCompact(n) {
  const value = Number(n || 0);
  const abs = Math.abs(value);
  if (abs >= 1e8) return `${(value / 1e8).toFixed(2).replace(/\.?0+$/, '')} 亿`;
  if (abs >= 1e4) return `${(value / 1e4).toFixed(1).replace(/\.0$/, '')} 万`;
  return fmtNum(value);
}

function fmtShortTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function fmtClockTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function fmtRateText(success, failed) {
  const done = Number(success || 0) + Number(failed || 0);
  return done ? `${(Number(success || 0) / done * 100).toFixed(1)}%` : '—';
}

function monitorStatCard(label, value, sub, smallValue = false) {
  return `<div class="monitor-stat-card">
    <div class="monitor-stat-label">${escapeHtml(label)}</div>
    <div class="monitor-stat-value${smallValue ? ' small-value' : ''}">${value}</div>
    <div class="monitor-stat-sub">${sub}</div>
  </div>`;
}

function renderMonitor(data) {
  const s = data.summary || {};
  const todayRate = fmtRateText(s.today_success, s.today_failed);
  const totalRate = s.success_rate != null ? `${Number(s.success_rate).toFixed(1)}%` : '—';
  const queueTotal = Number(s.running || 0) + Number(s.queued || 0);
  const avgDuration = s.avg_duration_ms != null ? fmtMs(s.avg_duration_ms) : '—';

  const updated = $('#monitorUpdated');
  if (updated) {
    const clock = fmtClockTime(data.generated_at);
    updated.textContent = `${clock ? `更新于 ${clock}` : '已更新'} · 每 5 秒自动刷新`;
  }

  const summary = $('#monitorSummary');
  if (summary) {
    summary.innerHTML = [
      monitorStatCard(
        '今日外部调用',
        fmtNum(s.today_api_calls),
        `累计 ${fmtNum(s.api_calls)} 次 · LLM ${fmtNum(s.today_llm_calls)} / 其他 ${fmtNum(s.today_other_calls)}`
      ),
      monitorStatCard(
        '今日任务数',
        fmtNum(s.today_runs),
        `成功 ${fmtNum(s.today_success)} · 失败 ${fmtNum(s.today_failed)} · 累计 ${fmtNum(s.runs)}`
      ),
      monitorStatCard(
        '当前队列',
        `${fmtNum(s.running)} / ${fmtNum(s.queued)}`,
        `运行中 / 排队中 · 累计平均耗时 ${avgDuration}`,
        true
      ),
      monitorStatCard(
        '总成功率',
        totalRate,
        `今日成功率 ${todayRate} · 成功 ${fmtNum(s.success)} / 失败 ${fmtNum(s.failed)}`
      ),
      monitorStatCard(
        '今日 Token',
        fmtCompact(s.today_tokens),
        `累计 ${fmtCompact(s.tokens)} tokens`
      ),
      monitorStatCard(
        '今日预估成本',
        `¥${Number(s.today_cost_cny || 0).toFixed(4)}`,
        `累计 ¥${Number(s.cost_cny || 0).toFixed(2)} · 今日评测 LLM ${fmtNum(s.eval_llm_used_today)} 次`,
        true
      ),
    ].join('');
  }

  const trendSub = $('#monitorTrendSub');
  if (trendSub) trendSub.textContent = `近 ${data.days || 7} 天每日外部调用量、任务数与消耗`;

  const daily = data.daily || [];
  const maxCalls = Math.max(1, ...daily.map(d => Number(d.api_calls || 0)));
  const trendWrap = $('#monitorTrend');
  if (trendWrap) {
    trendWrap.innerHTML = `<table class="monitor-table">
      <thead><tr>
        <th>日期</th>
        <th class="num">任务</th>
        <th>外部调用</th>
        <th class="num">LLM</th>
        <th class="num">其他</th>
        <th class="num">Token</th>
        <th class="num">成本</th>
        <th class="num">平均耗时</th>
      </tr></thead>
      <tbody>${daily.map(d => {
        const pct = Math.max(0, Math.round(Number(d.api_calls || 0) / maxCalls * 100));
        const isToday = d.date === data.today;
        return `<tr>
          <td class="monitor-date">${escapeHtml(d.date)}${isToday ? '<span class="monitor-today-tag">今天</span>' : ''}</td>
          <td class="num">${fmtNum(d.runs)}<span class="monitor-cell-sub">成 ${fmtNum(d.success)} / 败 ${fmtNum(d.failed)}</span></td>
          <td>
            <div class="monitor-bar-cell">
              <div class="monitor-bar-track"><div class="monitor-bar-fill" style="width:${pct}%"></div></div>
              <span class="monitor-bar-value">${fmtNum(d.api_calls)}</span>
            </div>
          </td>
          <td class="num">${fmtNum(d.llm_calls)}</td>
          <td class="num">${fmtNum(d.other_calls)}</td>
          <td class="num" title="${fmtNum(d.tokens)} tokens">${fmtCompact(d.tokens)}</td>
          <td class="num">¥${Number(d.cost_cny || 0).toFixed(4)}</td>
          <td class="num">${fmtMs(d.avg_duration_ms)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table>`;
  }

  const strategiesWrap = $('#monitorStrategies');
  if (strategiesWrap) {
    const rows = data.strategies || [];
    if (!rows.length) {
      strategiesWrap.innerHTML = '<div class="monitor-empty">暂无切题记录</div>';
    } else {
      strategiesWrap.innerHTML = `<table class="monitor-table">
        <thead><tr>
          <th>切题策略</th>
          <th class="num">运行</th>
          <th class="num">成功率</th>
          <th class="num">外部调用</th>
          <th class="num">LLM / 其他</th>
          <th class="num">Token</th>
          <th class="num">平均耗时</th>
          <th class="num">成本</th>
        </tr></thead>
        <tbody>${rows.map(r => `<tr>
          <td><span class="monitor-strategy-badge" title="${escapeHtml(r.label)}">${escapeHtml(r.label)}</span></td>
          <td class="num">${fmtNum(r.runs)}<span class="monitor-cell-sub">成 ${fmtNum(r.success)} / 败 ${fmtNum(r.failed)}</span></td>
          <td class="num">${fmtRateText(r.success, r.failed)}</td>
          <td class="num">${fmtNum(r.api_calls)}</td>
          <td class="num">${fmtNum(r.llm_calls)} / ${fmtNum(r.other_calls)}</td>
          <td class="num" title="${fmtNum(r.tokens)} tokens">${fmtCompact(r.tokens)}</td>
          <td class="num">${fmtMs(r.avg_duration_ms)}</td>
          <td class="num">¥${Number(r.cost_cny || 0).toFixed(4)}</td>
        </tr>`).join('')}</tbody>
      </table>`;
    }
  }

  const runsPage = data.runs_pagination || { page: 1, page_size: state.monitorPageSize, total: 0, total_pages: 1 };
  const recentSub = $('#monitorRecentSub');
  if (recentSub) {
    recentSub.textContent = `全部切题运行记录，按开始时间从新到旧排列，包含排队中与运行中的任务（共 ${fmtNum(runsPage.total)} 次）`;
  }
  const recentWrap = $('#monitorRecentRuns');
  if (recentWrap) {
    const runs = data.runs || [];
    if (!runs.length) {
      recentWrap.innerHTML = '<div class="monitor-empty">暂无执行记录</div>';
    } else {
      recentWrap.innerHTML = `<table class="monitor-table">
        <thead><tr>
          <th>运行</th>
          <th>任务</th>
          <th>切题策略</th>
          <th>状态</th>
          <th>开始时间</th>
          <th class="num">耗时</th>
          <th class="num">题目</th>
          <th class="num">外部调用</th>
          <th class="num">Token</th>
          <th class="num">预估成本</th>
        </tr></thead>
        <tbody>${runs.map(r => {
          let durationHtml = '—';
          if (r.status === 'running') {
            const startIso = r.started_at || r.queued_at;
            const startMs = startIso ? Date.parse(startIso) : 0;
            durationHtml = startMs
              ? `<span class="task-elapsed" data-start-ms="${startMs}">${fmtElapsedClock(Date.now() - startMs)}</span>`
              : '—';
          } else if (r.status === 'queued') {
            durationHtml = '<span class="muted">等待中</span>';
          } else if (r.duration_ms != null) {
            durationHtml = fmtMs(r.duration_ms);
          } else if (r.started_at && r.finished_at) {
            const diff = Date.parse(r.finished_at) - Date.parse(r.started_at);
            durationHtml = Number.isFinite(diff) ? fmtMs(diff) : '—';
          }
          const startIso = r.started_at || r.queued_at;
          const live = r.status === 'running' || r.status === 'queued';
          const errTitle = r.error ? ` title="${escapeHtml(r.error)}"` : '';
          const taskName = r.task_name || `Task ${r.task_id ?? '—'}`;
          return `<tr${live ? ' class="monitor-live-row"' : ''}>
            <td><span class="monitor-run-id">#${escapeHtml(r.run_id)}</span></td>
            <td>
              <div class="monitor-task-name" title="${escapeHtml(taskName)}">${escapeHtml(taskName)}</div>
              <span class="monitor-run-id">Task #${escapeHtml(r.task_id ?? '—')}</span>
            </td>
            <td><span class="monitor-strategy-badge" title="${escapeHtml(r.strategy_label || r.strategy || '')}">${escapeHtml(r.strategy_label || r.strategy || '—')}</span></td>
            <td><span${errTitle}>${statusPill(r.status)}</span></td>
            <td>${fmtShortTime(startIso)}</td>
            <td class="num">${durationHtml}</td>
            <td class="num">${r.question_count ? `${fmtNum(r.question_count)} 题` : '—'}</td>
            <td class="num">${fmtNum(r.api_calls)}<span class="monitor-cell-sub">LLM ${fmtNum(r.llm_calls)} · 其他 ${fmtNum(r.other_calls)}</span></td>
            <td class="num" title="${fmtNum(r.total_tokens)} tokens">${fmtCompact(r.total_tokens)}</td>
            <td class="num">${fmtCost(r.cost_cny)}</td>
          </tr>`;
        }).join('')}</tbody>
      </table>`;
    }
  }
  renderMonitorPager(runsPage);
}

function monitorPagerItems(page, totalPages) {
  const wanted = new Set([1, totalPages, page - 1, page, page + 1]);
  if (page <= 3) { wanted.add(2); wanted.add(3); wanted.add(4); }
  if (page >= totalPages - 2) { wanted.add(totalPages - 1); wanted.add(totalPages - 2); wanted.add(totalPages - 3); }
  const nums = [...wanted].filter(n => n >= 1 && n <= totalPages).sort((a, b) => a - b);
  const items = [];
  nums.forEach((n, idx) => {
    if (idx && n - nums[idx - 1] > 1) items.push('…');
    items.push(n);
  });
  return items;
}

function renderMonitorPager(runsPage) {
  const wrap = $('#monitorRecentPager');
  if (!wrap) return;
  const total = Number(runsPage.total || 0);
  if (!total) {
    wrap.innerHTML = '';
    return;
  }
  const page = Math.max(1, Number(runsPage.page || 1));
  const totalPages = Math.max(1, Number(runsPage.total_pages || 1));
  const pageSize = Number(runsPage.page_size || state.monitorPageSize);
  const pageBtn = (label, target, opts = {}) => (
    `<button type="button" class="monitor-page-btn${opts.current ? ' is-current' : ''}"`
    + `${opts.disabled ? ' disabled' : ''}`
    + `${opts.title ? ` title="${escapeHtml(opts.title)}"` : ''}`
    + ` onclick="monitorGoPage(${target})">${label}</button>`
  );
  const numbers = monitorPagerItems(page, totalPages).map(item => (
    item === '…'
      ? '<span class="monitor-page-ellipsis">…</span>'
      : pageBtn(String(item), item, { current: item === page, title: `第 ${item} 页` })
  )).join('');
  wrap.innerHTML = `<div class="monitor-pager">
    <span class="monitor-pager-info">第 ${page} / ${totalPages} 页 · 共 ${fmtNum(total)} 条 · 每页 ${pageSize} 条 · 按开始时间从新到旧</span>
    <div class="monitor-pager-actions">
      ${pageBtn('« 首页', 1, { disabled: page <= 1, title: '首页' })}
      ${pageBtn('‹ 上一页', page - 1, { disabled: page <= 1, title: '上一页' })}
      ${numbers}
      ${pageBtn('下一页 ›', page + 1, { disabled: page >= totalPages, title: '下一页' })}
      ${pageBtn('末页 »', totalPages, { disabled: page >= totalPages, title: '末页' })}
    </div>
  </div>`;
}

function monitorGoPage(page) {
  const totalPages = Math.max(1, Number(state.monitorData?.runs_pagination?.total_pages || 1));
  const target = Math.min(Math.max(1, Number(page) || 1), totalPages);
  if (target === (Number(state.monitorPage) || 1)) return;
  state.monitorPage = target;
  loadMonitor(false);
}

async function loadMonitor(manual = false) {
  if (state.view !== 'monitor') return;
  const page = Math.max(1, Number(state.monitorPage) || 1);
  const requestId = (state.monitorRequestId || 0) + 1;
  state.monitorRequestId = requestId;
  try {
    const data = await api(`/api/monitor/overview?days=7&page=${page}&page_size=${state.monitorPageSize}`);
    if (state.view !== 'monitor' || requestId !== state.monitorRequestId) return;
    state.monitorData = data;
    state.monitorPage = Number(data.runs_pagination?.page || page);
    renderMonitor(data);
  } catch (e) {
    if (requestId !== state.monitorRequestId) return;
    if (!state.monitorData) {
      const summary = $('#monitorSummary');
      if (summary) summary.innerHTML = `<div class="monitor-error">监控数据加载失败：${escapeHtml(e.message)}</div>`;
    }
    const updated = $('#monitorUpdated');
    if (updated) updated.textContent = '刷新失败';
    if (manual) toast(`监控数据加载失败: ${e.message}`, true);
  }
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
  modalCloseOnBackdrop('#usageModal');
  modalCloseOnBackdrop('#paramsModal');
  modalCloseOnBackdrop('#confirmModal');
  modalCloseOnBackdrop('#pricingModal');
  modalCloseOnBackdrop('#collectionModal');
  modalCloseOnBackdrop('#batchAnnotateModal');

  $('#collectionForm').addEventListener('submit', handleCollectionSubmit);

  $('#uploadForm').addEventListener('submit', handleUploadSubmit);
  $('#uploadName').addEventListener('input', () => { state.uploadNameAuto = false; });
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

  const annStage = $('#annotationStage');
  if (annStage) {
    annStage.addEventListener('wheel', (e) => {
      if (!state.annotation) return;
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        setAnnotationZoom((Number(state.annotation.zoom) || 1) * (e.deltaY < 0 ? 1.15 : 1 / 1.15), e);
      }
    }, { passive: false });
  }

  $('#runParseBtn').addEventListener('click', startParse);
  $('#confirmOkBtn').addEventListener('click', handleConfirmAction);
  $('#showAllBoxes').onchange = (e) => { state.showAllBoxes = e.target.checked; renderViewer(); };

  document.addEventListener('keydown', (e) => {
    if (state.annotation) {
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test((document.activeElement && document.activeElement.tagName) || '');
      const key = String(e.key || '').toLowerCase();
      if ((e.ctrlKey || e.metaKey) && key === 's') {
        e.preventDefault();
        saveAnnotation();
        return;
      }
      if (e.key === 'Escape') { e.preventDefault(); closeAnnotation(); return; }
      if ((e.ctrlKey || e.metaKey) && e.code === 'Space') {
        e.preventDefault();
        nextAnnotationBlockSameQuestion();
        return;
      }
      if (!typing && e.key === ' ') {
        e.preventDefault();
        nextAnnotationQuestion();
        return;
      }
      if (!typing && (e.key === 'Delete' || e.key === 'Backspace') && state.annotation.selected) {
        e.preventDefault(); deleteSelectedAnnotationFragment(); return;
      }
      if (!typing && (e.key === '+' || e.key === '=')) { e.preventDefault(); stepAnnotationZoom(0.25); return; }
      if (!typing && e.key === '-') { e.preventDefault(); stepAnnotationZoom(-0.25); return; }
      if (!typing && e.key === '0') { e.preventDefault(); resetAnnotationZoom(); return; }
      if (!typing && e.key === 'ArrowLeft') { e.preventDefault(); stepAnnotationPage(-1); return; }
      if (!typing && e.key === 'ArrowRight') { e.preventDefault(); stepAnnotationPage(1); return; }
    }
    if (state.pageGallery) {
      if (e.key === 'Escape') { e.preventDefault(); closePageGallery(); return; }
      if (e.key === 'ArrowLeft') { e.preventDefault(); stepPageGallery(-1); return; }
      if (e.key === 'ArrowRight') { e.preventDefault(); stepPageGallery(1); return; }
    }
    if (e.key === 'Escape') {
      ['#uploadModal', '#batchUploadModal', '#paperModal', '#parseModal', '#historyModal', '#resultModal', '#usageModal', '#paramsModal', '#confirmModal', '#pricingModal', '#collectionModal']
        .forEach(closeModal);
      $$('.image-lightbox').forEach(el => el.remove());
    }
  });
  loadHealth();
  restoreRoute();
  setInterval(tickTaskElapsed, 1000);
});