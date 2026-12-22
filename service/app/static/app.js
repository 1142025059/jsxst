/* jsxst frontend (vanilla JS, no build step) */
const state = {
  view: 'tasks',
  tasks: [],
  currentTaskId: null,
  detail: null,
  selectedStrategy: null,
  activeRunId: null,
  activeRun: null,
  selectedQuestionId: null,
  showAllBoxes: false,
  parsing: false,
  uploadOrigin: 'tasks',
  uploadFiles: [],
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
function fmtCost(cny, usd) {
  if (cny == null) return '—';
  let s = `¥${Number(cny).toFixed(4)}`;
  if (usd && usd > 0) s += ` ($${Number(usd).toFixed(6)})`;
  return s;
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
function statusPill(status) {
  const label = status === 'success' ? '成功' : status === 'failed' ? '失败' : status === 'running' ? '运行中' : status;
  return `<span class="status-pill status-${escapeHtml(status || '')}">${escapeHtml(label)}</span>`;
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

async function navigate(view) {
  state.view = view;
  if (view === 'tasks') {
    setActiveNav('tasks');
    showView('tasksView');
    await loadTasks();
  } else if (view === 'strategies') {
    setActiveNav('strategies');
    showView('strategiesView');
    await loadStrategiesPage();
  }
}

async function backToTasks() {
  state.currentTaskId = null;
  state.detail = null;
  state.activeRunId = null;
  state.activeRun = null;
  state.selectedQuestionId = null;
  await navigate('tasks');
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

async function loadTasks() {
  try {
    state.tasks = await api('/api/tasks');
    renderTaskList();
  } catch (e) {
    toast(`加载任务列表失败: ${e.message}`, true);
  }
}

function taskRowHtml(t) {
  const last = t.last_run;
  const lastHtml = last
    ? `<div class="task-last">${statusPill(last.status)}<span class="task-last-meta">${escapeHtml(last.strategy_label || last.strategy)} · ${last.question_count} 题 · ${fmtMs(last.duration_ms)} · ${fmtCost(last.cost_cny, last.cost_usd)}</span></div>`
    : `<span class="task-last-empty">尚未解析</span>`;
  return `
    <div class="task-row" onclick="selectTask(${t.id})">
      <div class="task-row-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4M10 12h6M10 16h6"/></svg>
      </div>
      <div class="task-row-main">
        <div class="task-row-name">${escapeHtml(t.name)}</div>
        <div class="task-row-desc">${escapeHtml(t.description || '暂无备注')}</div>
      </div>
      <div class="task-row-stats">
        <span>1 份试卷</span>
        <span>${t.page_count} 页</span>
        <span>${escapeHtml(fmtTime(t.created_at))}</span>
      </div>
      <div class="task-row-last">${lastHtml}</div>
      <div class="task-row-arrow">›</div>
    </div>`;
}

function renderTaskList() {
  const el = $('#taskList');
  const count = state.tasks.length;
  const navCount = $('#navTaskCount');
  if (navCount) navCount.textContent = count ? String(count) : '';
  const sub = $('#tasksSubtitle');
  if (sub) sub.textContent = count
    ? `共 ${count} 个任务 · 按上传时间倒序，最新上传的任务排在最上面`
    : '按上传时间倒序，最新上传的任务排在最上面';

  if (!count) {
    el.innerHTML = `
      <div class="empty-list-card">
        <h3>还没有任务</h3>
        <p>上传一份试卷开始：支持 1 个 PDF 或多张同一份试卷的页面图片。</p>
        <button class="btn btn-primary" onclick="openUpload('tasks')">＋ 上传任务</button>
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
        <p>${escapeHtml(s.description)}</p>
        <div class="strategy-cost-line">${escapeHtml(s.cost_hint)}</div>
        ${s.available ? '' : `<div class="unavailable">缺少环境变量：${escapeHtml((s.missing_env || []).join(', '))}</div>`}
      </div>`).join('');
  } catch (e) {
    el.innerHTML = `<div class="empty-tip">加载解析策略失败：${escapeHtml(e.message)}</div>`;
  }
}

/* ---------- task detail ---------- */
async function selectTask(taskId) {
  state.currentTaskId = taskId;
  state.activeRunId = null;
  state.activeRun = null;
  state.selectedQuestionId = null;
  state.view = 'detail';
  $('#runDetailPanel').classList.add('hidden');
  $('#parsePanel').classList.add('hidden');
  $('#parseToggleBtn').textContent = '▶ 解析任务';
  setActiveNav('tasks');
  showView('taskView');
  await loadTaskDetail({ autoLoadRun: true });
}

async function loadTaskDetail({ autoLoadRun = false } = {}) {
  if (state.currentTaskId == null) return;
  try {
    const detail = await api(`/api/tasks/${state.currentTaskId}`);
    state.detail = detail;
    renderTaskHeader();
    renderStrategies();
    renderFiles();
    renderRunList();
    if (autoLoadRun && detail.runs && detail.runs.length) {
      const latest = detail.runs[0];
      state.activeRunId = latest.id;
      await loadRun(latest.id, { skipDetailReload: true });
    }
  } catch (e) {
    toast(`加载任务详情失败: ${e.message}`, true);
  }
}

function renderTaskHeader() {
  const d = state.detail;
  if (!d) return;
  $('#taskName').textContent = d.task.name;
  $('#taskDesc').textContent = d.task.description || '';
  $('#taskDesc').style.display = d.task.description ? '' : 'none';
  $('#taskMeta').innerHTML = `
    <span>1 份试卷</span>
    <span>${d.task.page_count} 页</span>
    <span>创建于 ${escapeHtml(fmtTime(d.task.created_at))}</span>`;
}

function renderStrategies() {
  const d = state.detail;
  if (!d || !d.strategies) return;
  const cards = $('#strategyCards');
  const current = d.strategies.find(s => s.id === state.selectedStrategy);
  if (!current || !current.available) {
    const firstAvailable = d.strategies.find(s => s.available);
    state.selectedStrategy = firstAvailable ? firstAvailable.id : null;
  }
  cards.innerHTML = d.strategies.map(s => {
    const selected = s.id === state.selectedStrategy;
    const disabled = !s.available;
    const missing = disabled ? `<div class="strategy-card-cost" style="color:#b91c1c">缺少环境变量：${escapeHtml((s.missing_env || []).join(', '))}</div>` : '';
    return `
      <div class="strategy-card ${selected ? 'selected' : ''} ${disabled ? 'disabled' : ''}"
           onclick="${disabled ? '' : `chooseStrategy('${s.id}')`}">
        <div class="strategy-card-title">
          <span>${escapeHtml(s.name)}</span>
          ${selected ? '<span class="badge">已选择</span>' : ''}
        </div>
        <div class="strategy-card-desc">${escapeHtml(s.description)}</div>
        <div class="strategy-card-cost">${escapeHtml(s.cost_hint)}</div>
        ${missing}
      </div>`;
  }).join('');
  updateParseControls();
}

function chooseStrategy(id) {
  state.selectedStrategy = id;
  renderStrategies();
}

function updateParseControls() {
  const btn = $('#runParseBtn');
  const hint = $('#parseHint');
  if (!btn) return;
  const s = state.selectedStrategy;
  btn.disabled = state.parsing || !s;
  btn.textContent = state.parsing ? '解析中…' : '开始解析';
  if (state.parsing) {
    hint.textContent = '正在调用策略解析任务，可能需要数十秒到数分钟，请保持页面打开…';
  } else if (s) {
    hint.textContent = `当前选择：${(state.detail?.strategies || []).find(x => x.id === s)?.name || s}`;
  } else {
    hint.textContent = '没有可用的解析策略，请先配置 API 环境变量';
  }
}

function renderFiles() {
  const d = state.detail;
  const el = $('#fileList');
  const source = $('#paperSourceLine');
  $('#paperPageCountBadge').textContent = d.pages.length;
  if (!d.pages.length) {
    source.innerHTML = '';
    el.innerHTML = '<div class="empty-tip">还没有试卷页面</div>';
    return;
  }
  const filesById = new Map(d.files.map(f => [f.id, f]));
  const fileLinks = d.files.map(f => `<a href="${escapeHtml(f.download_url)}" target="_blank" rel="noopener">${escapeHtml(f.filename)}</a>`).join('、');
  const totalBytes = d.files.reduce((sum, f) => sum + f.size_bytes, 0);
  const kinds = [...new Set(d.files.map(f => f.kind === 'pdf' ? 'PDF' : '图片'))].join(' + ');
  source.innerHTML = `
    <span class="paper-source-name">来源：${fileLinks}</span>
    <span>${kinds} · ${d.pages.length} 页 · ${fmtBytes(totalBytes)}</span>`;
  const canReorderImages = d.files.length > 1 && d.files.every(f => f.kind === 'image');
  el.innerHTML = d.pages.map(p => {
    const f = filesById.get(p.file_id);
    const fidx = f ? d.files.findIndex(x => x.id === f.id) : -1;
    const reorder = canReorderImages && fidx >= 0 ? `
      <div class="paper-page-order">
        <button class="btn btn-ghost btn-sm" ${fidx === 0 ? 'disabled' : ''} onclick="event.stopPropagation(); moveFile(${fidx}, -1)" title="上一页">↑</button>
        <button class="btn btn-ghost btn-sm" ${fidx === d.files.length - 1 ? 'disabled' : ''} onclick="event.stopPropagation(); moveFile(${fidx}, 1)" title="下一页">↓</button>
      </div>` : '';
    return `
      <div class="paper-page-card">
        <div class="paper-page-thumb" onclick="openLightbox('${escapeHtml(p.preview_url)}')" title="查看第 ${p.page_order} 页">
          <img src="${escapeHtml(p.preview_url)}" loading="lazy" />
          <span class="pg-label">P${p.page_order}</span>
        </div>
        ${reorder}
      </div>`;
  }).join('');
}

async function moveFile(index, delta) {
  const d = state.detail;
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
    state.detail = detail;
    renderTaskHeader();
    renderStrategies();
    renderFiles();
    renderRunList();
    if (state.activeRunId) {
      await loadRun(state.activeRunId, { skipDetailReload: true });
    }
    toast('页面顺序已更新');
  } catch (e) {
    toast(`调整顺序失败: ${e.message}`, true);
  }
}

/* ---------- parsing runs ---------- */
function toggleParsePanel() {
  const p = $('#parsePanel');
  p.classList.toggle('hidden');
  if (!p.classList.contains('hidden')) {
    $('#parseToggleBtn').textContent = '▲ 收起解析选项';
    renderStrategies();
  } else {
    $('#parseToggleBtn').textContent = '▶ 解析任务';
  }
}

async function startParse() {
  if (state.parsing || !state.selectedStrategy || !state.detail) return;
  const strategy = state.selectedStrategy;
  state.parsing = true;
  updateParseControls();
  $('#parseToggleBtn').disabled = true;
  try {
    const run = await api(`/api/tasks/${state.detail.task.id}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy, config: {} }),
    });
    state.activeRunId = run.id;
    await loadTaskDetail({ autoLoadRun: false });
    await loadRun(run.id, { skipDetailReload: true });
    if (run.status === 'success') {
      toast(`解析完成：${run.question_count} 题，耗时 ${fmtMs(run.duration_ms)}，成本 ${fmtCost(run.cost_cny, run.cost_usd)}`);
    } else {
      toast(`解析失败：${run.error || '未知错误'}`, true);
    }
  } catch (e) {
    toast(`解析请求失败: ${e.message}`, true);
  } finally {
    state.parsing = false;
    $('#parseToggleBtn').disabled = false;
    updateParseControls();
  }
}

function renderRunList() {
  const d = state.detail;
  const el = $('#runList');
  $('#runCountBadge').textContent = d.runs.length;
  if (!d.runs.length) {
    el.innerHTML = '<div class="empty-tip">尚无解析记录，点击“解析任务”开始</div>';
    return;
  }
  el.innerHTML = `
    <table class="run-table">
      <thead><tr>
        <th>#</th><th>开始时间</th><th>策略</th><th>状态</th><th>题目数</th>
        <th>耗时</th><th>API调用</th><th>LLM/其他</th><th>Tokens</th><th>成本</th>
      </tr></thead>
      <tbody>
        ${d.runs.map(r => `
          <tr class="run-row ${r.id === state.activeRunId ? 'active' : ''}" onclick="loadRun(${r.id})">
            <td>${r.id}</td>
            <td>${escapeHtml(fmtTime(r.started_at))}</td>
            <td>${escapeHtml(r.strategy_label || r.strategy)}</td>
            <td>${statusPill(r.status)}</td>
            <td>${r.question_count}</td>
            <td>${fmtMs(r.duration_ms)}</td>
            <td>${r.api_calls}</td>
            <td>${r.llm_calls} / ${r.other_calls}</td>
            <td>${fmtNum(r.total_tokens)}</td>
            <td>${fmtCost(r.cost_cny, r.cost_usd)}</td>
          </tr>`).join('')}
      </tbody>
    </table>`;
}

async function loadRun(runId, { skipDetailReload = false } = {}) {
  try {
    const run = await api(`/api/runs/${runId}`);
    state.activeRunId = run.id;
    state.activeRun = run;
    state.selectedQuestionId = (run.questions && run.questions.length) ? run.questions[0].id : null;
    if (state.detail) renderRunList();
    renderRunDetail();
    if (!skipDetailReload && state.currentTaskId != null) {
      try {
        const d = await api(`/api/tasks/${state.currentTaskId}`);
        state.detail = d;
        renderTaskHeader(); renderStrategies(); renderFiles(); renderRunList();
      } catch { /* ignore refresh issue */ }
    }
  } catch (e) {
    toast(`加载解析结果失败: ${e.message}`, true);
  }
}

function usageNotes(u) {
  const detail = u.detail || {};
  const parts = [];
  if (u.billable_units && u.billable_units.pages != null) {
    const price = u.billable_units.unit_price_cny != null ? ` × ¥${u.billable_units.unit_price_cny}/页` : '';
    parts.push(`计费页数：${u.billable_units.pages} 页${price}`);
  }
  if (detail.pricing_note) parts.push(detail.pricing_note);
  if (detail.free_quota_note) parts.push(detail.free_quota_note);
  if (detail.job_id) parts.push(`JobId：${detail.job_id}`);
  if (detail.poll_count != null) parts.push(`轮询次数：${detail.poll_count}`);
  if (detail.submit_elapsed_ms != null) parts.push(`提交耗时：${detail.submit_elapsed_ms} ms`);
  if (detail.attempts != null) parts.push(`尝试次数：${detail.attempts}`);
  if (detail.reported_models && detail.reported_models.length) parts.push(`上报模型：${detail.reported_models.join(', ')}`);
  if (detail.ocr_lines != null) parts.push(`OCR 行数：${detail.ocr_lines}`);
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
  $('#detailRunBadge').textContent = `#${run.id} · ${run.strategy_label || run.strategy}`;
  const cards = [
    ['状态', statusPill(run.status)],
    ['总耗时', fmtMs(run.duration_ms)],
    ['题目数', run.question_count],
    ['总页数', run.total_pages],
    ['API 调用次数', run.api_calls],
    ['LLM 调用次数', run.llm_calls],
    ['其他 API 调用', run.other_calls],
    ['总 Token', fmtNum(run.total_tokens)],
    ['输入 / 输出 Token', `${fmtNum(run.prompt_tokens)} / ${fmtNum(run.completion_tokens)}`],
    ['预估成本', fmtCost(run.cost_cny, run.cost_usd), 'cost'],
  ];
  $('#runSummaryCards').innerHTML = cards.map(([label, value, cls]) => `
    <div class="stat-card">
      <div class="stat-label">${label}</div>
      <div class="stat-value ${cls || ''}">${typeof value === 'string' && value.startsWith('<span') ? value : escapeHtml(value)}</div>
    </div>`).join('');

  const errBox = $('#runErrorBox');
  if (run.error) {
    errBox.textContent = `错误：${run.error}`;
    errBox.classList.remove('hidden');
  } else {
    errBox.classList.add('hidden');
  }

  const usage = run.usage || [];
  const usageHtml = usage.length ? `
    <div class="usage-box">
      <h4>外部调用与成本明细</h4>
      <table class="usage-table">
        <thead><tr><th>Provider</th><th>模型/接口</th><th>操作</th><th>调用次数</th><th>耗时</th><th>输入/输出 Token</th><th>成本</th><th>说明</th></tr></thead>
        <tbody>
          ${usage.map(u => `
            <tr>
              <td>${escapeHtml(u.provider || '')}</td>
              <td>${escapeHtml(u.model || '')}</td>
              <td>${escapeHtml(u.operation || '')}</td>
              <td>${u.calls ?? 0}</td>
              <td>${fmtMs(u.duration_ms)}</td>
              <td>${fmtNum(u.prompt_tokens)} / ${fmtNum(u.completion_tokens)}</td>
              <td>${fmtCost(u.cost_cny, u.cost_usd)}</td>
              <td>${escapeHtml(usageNotes(u))}</td>
            </tr>`).join('')}
        </tbody>
      </table>
      <div class="usage-note">说明：腾讯云按后付费刊例价 ¥0.24/页统计，未扣减免费资源包；工作流按 token 估算价统计。实际账单以各平台为准。</div>
    </div>` : '';
  const metaText = metaNotes(run.meta);
  $('#usageTableWrap').innerHTML = usageHtml + (metaText ? `<div class="usage-box"><h4>本次运行信息</h4><div class="usage-note">${escapeHtml(metaText)}</div></div>` : '');

  const qs = run.questions || [];
  const qSection = $('#questionSection');
  if (!qs.length) {
    qSection.classList.add('hidden');
    return;
  }
  qSection.classList.remove('hidden');
  $('#showAllBoxes').checked = state.showAllBoxes;
  renderQuestionList();
  renderViewer();
}

function renderQuestionList() {
  const run = state.activeRun;
  const el = $('#questionList');
  const qs = run.questions || [];
  el.innerHTML = qs.map(q => {
    const selected = q.id === state.selectedQuestionId;
    const pageLabels = [...new Set((q.fragments || []).map(f => f.page))].join(',');
    const multi = (q.fragments || []).length > 1;
    const crop = q.crop_url
      ? `<img class="question-crop" src="${escapeHtml(q.crop_url)}" loading="lazy" onclick="event.stopPropagation(); openLightbox('${escapeHtml(q.crop_url)}')" />`
      : `<div class="question-crop-placeholder">无裁剪</div>`;
    const snippet = (q.text || '').replace(/\s+/g, ' ').slice(0, 160);
    return `
      <div class="question-card ${selected ? 'selected' : ''}" onclick="selectQuestion(${q.id})">
        ${crop}
        <div class="question-info">
          <div class="question-title">
            <span class="q-no">Q${escapeHtml(q.question_no || q.sort_order)}</span>
            <span class="q-tags">第 ${escapeHtml(pageLabels)} 页${multi ? ` · ${(q.fragments || []).length} 个片段` : ''}</span>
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
  const detail = state.detail;
  const viewer = $('#viewer');
  const q = (run.questions || []).find(x => x.id === state.selectedQuestionId);
  if (!q || !detail) {
    viewer.innerHTML = '<div class="viewer-empty muted">选择左侧题目查看定位与裁剪图</div>';
    return;
  }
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
          <img src="${escapeHtml(pm.preview_url)}" />
          ${boxes}
        </div>
      </div>`;
  }).join('');

  const cropBox = q.crop_url ? `
    <div class="viewer-crop-box">
      <h4>题目裁剪图（Q${escapeHtml(q.question_no || q.sort_order)}）</h4>
      <img class="viewer-crop" src="${escapeHtml(q.crop_url)}" onclick="openLightbox('${escapeHtml(q.crop_url)}')" />
    </div>` : '';

  viewer.innerHTML = `${cropBox}<div class="viewer-pages-box"><h4>原页定位框</h4>${pageBlocks || '<div class="muted">无坐标片段</div>'}</div>`;
}

/* ---------- upload ---------- */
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
    const err = paperSelectionError(state.uploadFiles);
    if (err) {
      state.uploadFiles = [];
      renderUploadPreview();
      toast(err, true);
      return;
    }
    renderUploadPreview();
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    toast(`选择文件失败: ${e.message}`, true);
  }
}

function paperSelectionError(files) {
  if (!files || !files.length) return null;
  const pdfCount = files.filter(f => /\.pdf$/i.test(f.name)).length;
  if (files.length > 1 && pdfCount > 0) {
    return '一个任务只能对应一份试卷：请只上传 1 个 PDF，或多张同一份试卷的图片';
  }
  return null;
}

function openUpload(origin = 'tasks') {
  state.uploadOrigin = origin;
  state.uploadFiles = [];
  $('#uploadModal').classList.remove('hidden');
  $('#uploadForm').reset();
  $('#uploadName').value = uploadTimestampName();
  $('#uploadFilePreview').innerHTML = '';
  $('#uploadStatus').textContent = '';
  renderUploadPreview();
  $('#uploadName').focus();
}
function closeUpload() {
  $('#uploadModal').classList.add('hidden');
}
function renderUploadPreview() {
  const files = state.uploadFiles || [];
  $('#uploadFilePreview').innerHTML = files.map((f, i) => `
    <div class="uf-item">${i + 1}. ${escapeHtml(f.name)}（${fmtBytes(f.size)}）</div>`).join('');
  const hint = $('#uploadPickHint');
  if (hint) hint.textContent = files.length
    ? `已选择 ${files.length} 个文件${files.length > 1 ? '（作为同一份试卷的页面）' : ''}`
    : '选择一个 PDF，或多选同一份试卷的页面图片；下次会记住上次选择的文件夹';
}

async function handleUploadSubmit(ev) {
  ev.preventDefault();
  const name = $('#uploadName').value.trim();
  const desc = $('#uploadDesc').value.trim();
  const files = state.uploadFiles.length ? state.uploadFiles : Array.from($('#uploadFiles').files || []);
  if (!name) { toast('请填写任务名称', true); return; }
  if (!files.length) { toast('请选择试卷文件', true); return; }
  const pdfCount = files.filter(f => /\.pdf$/i.test(f.name)).length;
  if (files.length > 1 && pdfCount > 0) {
    toast('一个任务只能对应一份试卷：请只上传 1 个 PDF，或多张同一份试卷的图片', true);
    return;
  }
  const origin = state.uploadOrigin || 'tasks';
  const fd = new FormData();
  fd.append('name', name);
  fd.append('description', desc);
  for (const f of files) fd.append('files', f, f.name);
  const btn = $('#uploadSubmitBtn');
  const statusEl = $('#uploadStatus');
  btn.disabled = true;
  statusEl.textContent = '正在上传并解析页面（PDF 需要逐页渲染）…';
  try {
    const detail = await api('/api/tasks', { method: 'POST', body: fd });
    closeUpload();
    await loadTasks();
    if (origin === 'detail') {
      await selectTask(detail.task.id);
      toast(`新任务已创建：${detail.task.name}（1 份试卷 · ${detail.task.page_count} 页）`);
    } else {
      showView('tasksView');
      setActiveNav('tasks');
      toast(`新任务已创建并排在最上面：${detail.task.name}（1 份试卷 · ${detail.task.page_count} 页）`);
    }
  } catch (e) {
    statusEl.textContent = '';
    toast(`上传失败: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- lightbox & delete ---------- */
function openLightbox(url) {
  const div = document.createElement('div');
  div.className = 'image-lightbox';
  div.innerHTML = `<img src="${escapeHtml(url)}" />`;
  div.onclick = () => div.remove();
  document.body.appendChild(div);
}

async function deleteCurrentTask() {
  if (!state.detail) return;
  const name = state.detail.task.name;
  if (!confirm(`确定删除任务「${name}」吗？其文件、解析记录和运行产物将一并删除。`)) return;
  try {
    await api(`/api/tasks/${state.detail.task.id}`, { method: 'DELETE' });
    state.currentTaskId = null; state.detail = null; state.activeRun = null; state.activeRunId = null;
    $('#runDetailPanel').classList.add('hidden');
    await loadTasks();
    showView('tasksView');
    setActiveNav('tasks');
    toast('任务已删除');
  } catch (e) {
    toast(`删除失败: ${e.message}`, true);
  }
}

/* ---------- init ---------- */
document.addEventListener('DOMContentLoaded', () => {
  $('#parseToggleBtn').onclick = toggleParsePanel;
  $('#runParseBtn').onclick = startParse;
  $('#deleteTaskBtn').onclick = deleteCurrentTask;
  $('#closeRunDetailBtn').onclick = () => { $('#runDetailPanel').classList.add('hidden'); };
  $('#showAllBoxes').onchange = (e) => { state.showAllBoxes = e.target.checked; renderViewer(); };
  $('#uploadForm').addEventListener('submit', handleUploadSubmit);
  $('#uploadPickBtn').addEventListener('click', pickUploadFiles);
  $('#uploadFiles').addEventListener('change', () => {
    const picked = Array.from($('#uploadFiles').files || []);
    const err = paperSelectionError(picked);
    if (err) {
      $('#uploadFiles').value = '';
      state.uploadFiles = [];
      renderUploadPreview();
      toast(err, true);
      return;
    }
    state.uploadFiles = picked;
    renderUploadPreview();
  });
  $('#uploadModal').addEventListener('click', (e) => { if (e.target.id === 'uploadModal') closeUpload(); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeUpload();
      $$('.image-lightbox').forEach(el => el.remove());
    }
  });
  loadHealth();
  const taskParam = new URLSearchParams(window.location.search).get('task');
  if (taskParam && /^\d+$/.test(taskParam)) {
    navigate('tasks').then(() => selectTask(Number(taskParam)));
  } else {
    navigate('tasks');
  }
});