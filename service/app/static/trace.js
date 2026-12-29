/* Workflow Trace as a visual state graph: original page -> OCR -> blocks -> grouping -> ownership -> delivery. */
const traceState = {
  runId: null,
  data: null,
  page: null,
  crops: [],
};

function traceEsc(value) {
  return escapeHtml(value == null ? '' : value);
}

function traceSetHeader(titleHtml, subtitle) {
  const h = document.querySelector('#traceModal .trace-head h2');
  if (h) h.innerHTML = titleHtml;
  const p = document.querySelector('#traceModal .trace-head p');
  if (p) p.textContent = subtitle || '';
}

async function openTraceModal() {
  const runId = state.activeRunId || (state.activeRun && state.activeRun.id);
  if (!runId) {
    toast('请先打开一次切题结果，再查看 Trace', true);
    return;
  }
  traceState.runId = runId;
  traceState.data = null;
  traceState.page = null;
  traceState.crops = [];
  const run = state.activeRun || {};
  traceState.label = run.strategy_label || run.strategy || '';
  const label = $('#traceRunLabel');
  if (label) label.textContent = `#${runId} · ${traceState.label}`;
  const tabs = $('#tracePageTabs');
  if (tabs) tabs.innerHTML = '';
  const signals = $('#traceSignalChips');
  if (signals) signals.innerHTML = '';
  const body = $('#traceBody');
  if (body) body.innerHTML = '<div class="list-loading muted">加载 Trace…</div>';
  openModal('#traceModal');
  try {
    const data = await api(`/api/runs/${runId}/trace`);
    traceState.data = data;
    if (data && data.available) {
      const pages = (data.state_graph && data.state_graph.pages) || [];
      if (pages.length) traceState.page = pages[0].page;
    }
    traceRender();
  } catch (e) {
    const b = $('#traceBody');
    if (b) b.innerHTML = `<div class="trace-card"><h4>加载 Trace 状态图失败</h4><p class="trace-hint">${traceEsc(e.message || e)}</p></div>`;
  }
}

function traceSelectPage(page) {
  traceState.page = Number(page);
  traceRender();
}

function traceRenderTabs(pages, activePage) {
  const el = $('#tracePageTabs');
  if (!el) return;
  if (!pages.length) {
    el.innerHTML = '';
    return;
  }
  if (pages.length === 1) {
    el.innerHTML = `<span class="trace-page-label">第 ${traceEsc(activePage)} 页</span>`;
    return;
  }
  el.innerHTML = '<span class="trace-page-label">页码：</span>' + pages.map(p => (
    `<button type="button" class="trace-page-tab ${Number(p.page) === Number(activePage) ? 'active' : ''}" onclick="traceSelectPage(${Number(p.page)})">第 ${traceEsc(p.page)} 页</button>`
  )).join('');
}

function traceRenderSignals(signals) {
  const el = $('#traceSignalChips');
  if (!el) return;
  if (!signals.length) {
    el.innerHTML = '<span class="trace-signal-ok">未发现自动异常信号</span>';
    return;
  }
  el.innerHTML = signals.map(sig => {
    const tone = sig.level === 'error' ? 'error' : 'warn';
    const label = sig.level === 'error' ? '错误' : '注意';
    return `<span class="trace-signal-chip trace-signal-${tone}" title="${traceEsc(sig.message)}"><b>${label}</b> ${traceEsc(sig.message)}</span>`;
  }).join('');
}

function traceFindStage(stageId) {
  const data = traceState.data;
  if (!data) return {};
  for (const st of (data.stages || [])) {
    if (st.id === stageId) return st;
  }
  return {};
}

function traceStateArtifacts(stageId) {
  const map = {
    ocr: ['ocr'],
    candidates: ['candidates'],
    grouping: ['grouping'],
    ownership: ['clean', 'ownership'],
    delivery: ['delivery'],
    tencent_raw: ['tencent_raw'],
    tencent_parsed: ['tencent_raw'],
    tencent_delivery: ['tencent_delivery'],
  };
  const ids = map[stageId] || [];
  const out = [];
  for (const id of ids) {
    const st = traceFindStage(id);
    for (const a of (st.artifacts || [])) {
      if (a && a.url && !out.some(x => x.url === a.url)) out.push(a);
    }
  }
  return out;
}

function traceOpenLightbox(payload) {
  const lb = $('#traceLightbox');
  if (!lb) return;
  const img = $('#traceLightboxImg');
  if (img) {
    img.src = payload.url || '';
    img.alt = payload.title || '';
  }
  const title = $('#traceLightboxTitle');
  if (title) title.textContent = payload.title || '';
  const subtitle = $('#traceLightboxSubtitle');
  if (subtitle) subtitle.textContent = payload.subtitle || '';
  const summary = $('#traceLightboxSummary');
  if (summary) summary.textContent = payload.summary || '';
  const links = $('#traceLightboxLinks');
  if (links) {
    const items = [];
    if (payload.url) items.push(`<a class="trace-artifact-link" href="${traceEsc(payload.url)}" target="_blank" rel="noopener">新窗口打开图片</a>`);
    for (const a of (payload.links || [])) {
      if (a && a.url) items.push(`<a class="trace-artifact-link" href="${traceEsc(a.url)}" target="_blank" rel="noopener">${traceEsc(a.label || a.path || '原始产物')}</a>`);
    }
    links.innerHTML = items.join('');
  }
  lb.classList.remove('hidden');
}

function traceCloseLightbox() {
  const lb = $('#traceLightbox');
  if (lb) lb.classList.add('hidden');
}

function traceOpenStateLightbox(stageId) {
  const data = traceState.data;
  if (!data || !data.state_graph) return;
  const pageObj = (data.state_graph.pages || []).find(p => Number(p.page) === Number(traceState.page));
  if (!pageObj) return;
  const st = (pageObj.states || []).find(s => s.id === stageId);
  if (!st) return;
  traceOpenLightbox({
    url: st.image_url,
    title: `第 ${pageObj.page} 页 · ${st.label}`,
    subtitle: st.subtitle || '',
    summary: st.summary || '',
    links: traceStateArtifacts(stageId),
  });
}

function traceOpenCropLightbox(qi) {
  const crop = (traceState.crops || []).find(c => Number(c.qi) === Number(qi));
  if (!crop) return;
  const frags = crop.fragments || [];
  const fragText = frags.length
    ? frags.map(f => `第${f.page}页 [${((f.bbox || f.bbox_api || f.bbox_norm || []).map(v => typeof v === 'number' ? Math.round(v * 100) / 100 : v)).join(', ')}]`).join('；')
    : '无片段';
  traceOpenLightbox({
    url: crop.url,
    title: `Q${crop.number} · 最终交付裁图`,
    subtitle: `${frags.length} 个片段`,
    summary: fragText,
    links: [],
  });
}

function traceStateCardHtml(st) {
  const tone = st.tone || 'ok';
  const pill = tone === 'warn' ? 'warn' : (tone === 'fail' ? 'fail' : 'ok');
  return `<article class="trace-state-card trace-tone-${traceEsc(tone)}" data-stage="${traceEsc(st.id)}">
    <div class="trace-state-head">
      <span class="trace-state-index">${traceEsc(st.index)}</span>
      <div class="trace-state-headings">
        <div class="trace-state-title">${traceEsc(st.label)}</div>
        <div class="trace-state-subtitle">${traceEsc(st.subtitle || '')}</div>
      </div>
      <span class="trace-pill ${pill}">${traceEsc(st.badge || '')}</span>
    </div>
    <button type="button" class="trace-state-thumb" onclick="traceOpenStateLightbox('${traceEsc(st.id)}')" title="点击放大查看状态图">
      <img src="${traceEsc(st.image_url)}" alt="${traceEsc(st.label)}" loading="eager" />
      <span class="trace-state-zoom">点击放大</span>
    </button>
    <div class="trace-state-caption">${traceEsc(st.summary || '')}</div>
  </article>`;
}

function traceCropGalleryHtml(crops) {
  if (!crops.length) return '';
  return `<section class="trace-card trace-crop-card">
    <div class="trace-crop-head">
      <h4>最终交付裁图（${crops.length} 题）</h4>
      <span class="muted small">点击任意裁图放大查看</span>
    </div>
    <div class="trace-crop-grid">
      ${crops.map(c => `<button type="button" class="trace-crop-item" onclick="traceOpenCropLightbox(${Number(c.qi)})" title="点击放大查看 Q${traceEsc(c.number)} 裁图">
        <img src="${traceEsc(c.url)}" alt="Q${traceEsc(c.number)} 最终裁图" loading="lazy" />
        <div class="trace-crop-label"><b>Q${traceEsc(c.number)}</b><span>${(c.fragments || []).length} 片段</span></div>
      </button>`).join('')}
    </div>
  </section>`;
}

function traceOpenAgentInputPage(pno) {
  const ag = traceState.data && traceState.data.agent;
  if (!ag) return;
  const p = (ag.pages || []).find(x => Number(x.page) === Number(pno));
  if (!p || !p.url) return;
  traceOpenLightbox({
    url: p.url,
    title: `第 ${p.page} 页 · 初始输入原页`,
    subtitle: `${p.width || '?'}×${p.height || '?'} · 初始 qwen3.5-ocr：${p.initial_box_count || 0} 个框`,
    summary: p.initial_error ? `初始 OCR 错误：${p.initial_error}` : '橙框 = 初始 qwen3.5-ocr 返回的题目框；Agent 可继续重新调用 OCR/裁剪/改框。',
    links: p.initial_artifact ? [p.initial_artifact] : [],
  });
}

function traceOpenAgentObsImage(stepNo, idx) {
  const ag = traceState.data && traceState.data.agent;
  if (!ag) return;
  const step = (ag.steps || []).find(s => Number(s.step) === Number(stepNo));
  const img = step && (step.observation_images || [])[idx];
  if (!img || !img.url) return;
  traceOpenLightbox({
    url: img.url,
    title: `第 ${step.step} 步 · ${step.action} · Observation 图`,
    subtitle: img.name || '',
    summary: step.thought || '',
    links: img.artifact_url ? [{ label: '原始图片', url: img.artifact_url }] : [],
  });
}

function traceAgentShortInput(ai) {
  if (ai == null) return '';
  if (typeof ai !== 'object') return String(ai).slice(0, 100);
  if (Array.isArray(ai)) return `${ai.length} 项`;
  const parts = [];
  if (ai.page != null) parts.push(`第 ${ai.page} 页`);
  if (ai.bbox) parts.push(`bbox [${ai.bbox.join(', ')}]`);
  if (ai.roi) parts.push(`roi [${ai.roi.join(', ')}]`);
  if (ai.show_candidates) parts.push('叠加候选框');
  if (Array.isArray(ai.questions)) parts.push(`${ai.questions.length} 题`);
  if (ai.reason) parts.push(String(ai.reason));
  if (ai.question_no != null) parts.push(`Q${ai.question_no}`);
  if (ai.title) parts.push(String(ai.title));
  if (!parts.length) {
    const keys = Object.keys(ai);
    if (keys.length) {
      try {
        return JSON.stringify(ai).slice(0, 110);
      } catch (e) {
        return keys.join(', ');
      }
    }
    return '';
  }
  return parts.join(' · ').slice(0, 130);
}

function traceAgentFragsText(frags) {
  return (frags || []).map(f => {
    const b = (f.bbox || []).map(v => Number(v)).join(', ');
    return `p${f.page} [${b}]`;
  }).join('；');
}

function traceAgentQuestionsTableHtml(questions) {
  const rows = (questions || []).map(q => {
    const num = q && q.number != null ? String(q.number) : '?';
    const frags = q && q.fragments ? q.fragments : [];
    return `<tr><td><b>Q${traceEsc(num)}</b></td><td class="trace-mono">${traceEsc(traceAgentFragsText(frags) || '无片段')}</td></tr>`;
  }).join('');
  return `<div class="trace-table-wrap"><table class="trace-table"><thead><tr><th>题号</th><th>片段（页 + bbox）</th></tr></thead><tbody>${rows || '<tr><td colspan="2" class="muted">无</td></tr>'}</tbody></table></div>`;
}

function traceAgentCandidatesHtml(cands, prevCands) {
  const list = Array.isArray(cands) ? cands : [];
  let totalFrags = 0;
  const prevMap = new Map();
  for (const q of (prevCands || [])) {
    prevMap.set(String(q && q.number != null ? q.number : '?'), JSON.stringify(q && q.fragments || []));
  }
  let changedCount = 0;
  const rows = list.map(q => {
    const num = q && q.number != null ? String(q.number) : '?';
    const frags = Array.isArray(q && q.fragments) ? q.fragments : [];
    totalFrags += frags.length;
    const sig = JSON.stringify(frags);
    const changed = !!prevCands && prevMap.get(num) !== sig;
    if (changed) changedCount += 1;
    return `<tr class="${changed ? 'agent-candidate-changed' : ''}">
      <td><b>Q${traceEsc(num)}</b></td>
      <td class="trace-mono">${traceEsc(traceAgentFragsText(frags) || '无片段')}</td>
      <td>${prevCands ? (changed ? '<span class="trace-pill warn">变化</span>' : '<span class="trace-pill muted">未变</span>') : ''}</td>
    </tr>`;
  }).join('');
  return `<details class="agent-candidates">
    <summary>候选框快照：${list.length} 题 / ${totalFrags} 片段${prevCands && changedCount ? ` · <b>${changedCount} 题有变化</b>` : ''}</summary>
    <div class="trace-table-wrap">
      <table class="trace-table">
        <thead><tr><th>题号</th><th>片段（页 + bbox）</th><th>变化</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="3" class="muted">无候选</td></tr>'}</tbody>
      </table>
    </div>
  </details>`;
}

function traceRenderAgent() {
  const data = traceState.data;
  const ag = data.agent || {};
  const body = $('#traceBody');
  if (!body) return;
  const steps = ag.steps || [];
  const pages = ag.pages || [];
  const finalQuestions = ag.final_questions || [];
  const lastCandidates = ag.last_candidates || [];
  const usage = ag.usage || {};
  const ds = usage.deepseek || {};
  const qw = usage.qwen || {};
  traceState.crops = ag.crops || [];
  traceRenderTabs([], null);
  traceRenderSignals(data.signals || []);

  const stopTone = ag.stop_reason === 'finished' ? 'ok' : 'fail';
  const pageHtml = pages.map(p => {
    const w = Number(p.width) || 1;
    const h = Number(p.height) || 1;
    const boxes = (p.initial_regions || []).map((b, i) => {
      const left = (Number(b[0]) / w) * 100;
      const top = (Number(b[1]) / h) * 100;
      const width = ((Number(b[2]) - Number(b[0])) / w) * 100;
      const height = ((Number(b[3]) - Number(b[1])) / h) * 100;
      return `<span class="agent-initial-box" style="left:${left}%;top:${top}%;width:${width}%;height:${height}%" title="初始 qwen 框 #${i + 1} [${traceEsc((b || []).join(', '))}]"></span>`;
    }).join('');
    const imageHtml = p.url
      ? `<button type="button" class="agent-page-thumb" onclick="traceOpenAgentInputPage(${Number(p.page)})" title="点击放大初始原页">
          <div class="trace-page-wrap agent-initial-wrap">
            <img src="${traceEsc(p.url)}" alt="第${traceEsc(p.page)}页初始原图" loading="lazy" />
            ${boxes}
            <span class="trace-state-zoom">点击放大</span>
          </div>
        </button>`
      : '<div class="agent-missing-img">未找到输入原页图片</div>';
    const raw = p.initial_raw_text
      ? `<details class="agent-raw"><summary>初始 qwen3.5-ocr 原始输出（未解析）</summary><pre class="agent-code">${traceEsc(p.initial_raw_text)}</pre></details>`
      : '';
    const art = p.initial_artifact
      ? `<div class="trace-stage-artifacts"><a class="trace-artifact-link" href="${traceEsc(p.initial_artifact.url)}" target="_blank" rel="noopener">${traceEsc(p.initial_artifact.label)}</a></div>`
      : '';
    return `<article class="agent-page-card">
      <div class="agent-page-head">
        <b>第 ${traceEsc(p.page)} 页</b>
        <span>${traceEsc(p.width || '?')}×${traceEsc(p.height || '?')} · 初始 OCR <b>${Number(p.initial_box_count) || 0}</b> 框${p.initial_error ? ` · <span class="agent-inline-error">${traceEsc(p.initial_error)}</span>` : ''}</span>
      </div>
      ${imageHtml}
      ${art}
      ${raw}
    </article>`;
  }).join('') || '<div class="trace-empty">没有初始页面信息</div>';

  let prevCandidates = null;
  const stepHtml = steps.map(s => {
    const action = s.action || '';
    const actionClass = /^[a-z_]+$/.test(action) ? `act-${action}` : '';
    const toneClass = (s.parse_error || s.tool_error || s.error) ? 'agent-step-error'
      : (action === 'finish' ? 'agent-step-finish' : '');
    const ai = s.action_input;
    const aiText = ai == null ? '' : JSON.stringify(ai, null, 2);
    const usageTotal = s.deepseek_usage && s.deepseek_usage.total_tokens ? `tok ${Number(s.deepseek_usage.total_tokens)}` : '';
    const metaParts = [];
    if (s.page_hint) metaParts.push(`第 ${s.page_hint} 页`);
    if (s.seconds) metaParts.push(`${Number(s.seconds).toFixed(1)}s`);
    if (usageTotal) metaParts.push(usageTotal);
    const images = (s.observation_images || []).map((img, idx) => (
      `<button type="button" class="agent-obs-img" onclick="traceOpenAgentObsImage(${Number(s.step)}, ${idx})" title="点击放大查看 Observation 图">
        <img src="${traceEsc(img.url)}" alt="${traceEsc(img.name || 'observation')}" loading="lazy" />
        <span>${traceEsc(img.name || 'image')} · 点击放大</span>
      </button>`
    )).join('');
    const errors = [];
    if (s.parse_error) errors.push(`<div class="agent-error-line">ACTION 解析错误：${traceEsc(s.parse_error)}</div>`);
    if (s.tool_error) errors.push(`<div class="agent-error-line">${traceEsc(s.tool_error)}</div>`);
    if (s.error) errors.push(`<div class="agent-error-line">${traceEsc(s.error)}</div>`);
    const candidateHtml = Array.isArray(s.candidates_after)
      ? traceAgentCandidatesHtml(s.candidates_after, prevCandidates)
      : '';
    if (Array.isArray(s.candidates_after)) prevCandidates = s.candidates_after;
    const rawAssistant = s.assistant_raw
      ? `<details class="agent-raw"><summary>模型原始输出 assistant_raw</summary><pre class="agent-code">${traceEsc(s.assistant_raw)}</pre></details>`
      : '';
    return `<details class="agent-step-card ${toneClass}" open>
      <summary class="agent-step-head">
        <span class="agent-step-no">#${traceEsc(s.step)}</span>
        <span class="agent-action-pill ${actionClass}">${traceEsc(action || '未解析')}</span>
        <span class="agent-step-summary">${traceEsc(traceAgentShortInput(ai))}</span>
        <span class="agent-step-meta">${traceEsc(metaParts.join(' · '))}</span>
      </summary>
      <div class="agent-step-body">
        <div class="agent-block">
          <div class="agent-block-label">Thought</div>
          <div class="agent-thought">${s.thought ? traceEsc(s.thought) : '<span class="muted">（无 thought）</span>'}</div>
        </div>
        <div class="agent-block">
          <div class="agent-block-label">Action</div>
          <div class="agent-action-input-label"><span class="agent-action-pill ${actionClass}">${traceEsc(action || '未解析')}</span>${s.page_hint ? `<span class="muted small">第 ${traceEsc(s.page_hint)} 页</span>` : ''}</div>
          ${aiText ? `<pre class="agent-code">${traceEsc(aiText)}</pre>` : ''}
        </div>
        <div class="agent-block">
          <div class="agent-block-label">Observation</div>
          ${s.observation ? `<pre class="agent-observation">${traceEsc(s.observation)}</pre>` : '<div class="muted small">（无文本 observation）</div>'}
          ${errors.join('')}
          ${images ? `<div class="agent-obs-images">${images}</div>` : ''}
          ${candidateHtml}
        </div>
        ${rawAssistant}
      </div>
    </details>`;
  }).join('') || '<div class="trace-empty">没有执行步骤记录</div>';

  const finishSummary = ag.finish_reason
    ? `<div class="agent-finish-reason"><b>finish reason：</b>${traceEsc(ag.finish_reason)}</div>`
    : '';
  const finalHtml = finalQuestions.length
    ? `<div class="agent-final-meta">${finalQuestions.length} 题 / ${finalQuestions.reduce((n, q) => n + ((q.fragments || []).length), 0)} 片段已由 finish 提交。</div>${traceAgentQuestionsTableHtml(finalQuestions)}`
    : `<div class="agent-warning-box">模型未通过 finish 提交最终结果；以下是最后候选（${lastCandidates.length} 题，仅用于诊断）。</div>${traceAgentQuestionsTableHtml(lastCandidates)}`;
  const artifactLinks = (ag.artifacts || []).map(a => (
    `<a class="trace-artifact-link" href="${traceEsc(a.url)}" target="_blank" rel="noopener">${traceEsc(a.label || a.path || '原始产物')}</a>`
  )).join('');

  body.innerHTML = `
    <div class="agent-trace-page">
      <section class="trace-card agent-summary-card">
        <div class="trace-kpi-grid">
          <div class="trace-kpi">
            <div class="trace-kpi-label">控制器 / OCR 模型</div>
            <div class="trace-kpi-value">${traceEsc(ag.controller_model || 'deepseek-flash')}</div>
            <div class="trace-kpi-sub">OCR：${traceEsc(ag.ocr_model || 'qwen3.5-ocr')} · 调用 ${escapeHtml(usage.qwen_calls || 0)} 次 / ${escapeHtml((qw.total_tokens || 0))} tokens</div>
          </div>
          <div class="trace-kpi">
            <div class="trace-kpi-label">执行步数 / 终止原因</div>
            <div class="trace-kpi-value">${escapeHtml(steps.length)} / ${escapeHtml(ag.max_steps || '?')} 步</div>
            <div class="trace-kpi-sub">stop_reason：<span class="trace-pill ${stopTone}">${traceEsc(ag.stop_reason || '未知')}</span></div>
          </div>
          <div class="trace-kpi">
            <div class="trace-kpi-label">耗时 / Token</div>
            <div class="trace-kpi-value">${Number(ag.seconds || 0).toFixed(1)} s</div>
            <div class="trace-kpi-sub">deepseek ${escapeHtml(usage.deepseek_calls || 0)} 次：prompt ${escapeHtml(ds.prompt_tokens || 0)} · completion ${escapeHtml(ds.completion_tokens || 0)} · cached ${escapeHtml(ds.cached_tokens || 0)}</div>
          </div>
          <div class="trace-kpi">
            <div class="trace-kpi-label">最终提交</div>
            <div class="trace-kpi-value">${escapeHtml(finalQuestions.length)} 题 / ${escapeHtml(finalQuestions.reduce((n, q) => n + ((q.fragments || []).length), 0))} 片段</div>
            <div class="trace-kpi-sub">最后候选 ${escapeHtml(lastCandidates.length)} 题 · 初始页面 ${escapeHtml(pages.length)} 页</div>
          </div>
        </div>
        ${finishSummary}
        ${artifactLinks ? `<div class="trace-stage-artifacts">${artifactLinks}</div>` : ''}
      </section>

      <details class="trace-card agent-section" open>
        <summary class="agent-section-title">初始输入：原页 + 初始 qwen3.5-ocr 题目区域（橙框）</summary>
        <div class="agent-page-grid">${pageHtml}</div>
      </details>

      <section class="trace-card">
        <div class="agent-section-head">
          <h4>执行时间线：Thought → Action → Observation</h4>
          <span class="muted small">共 ${escapeHtml(steps.length)} 步 · 每步可展开/折叠查看原始输出与候选框快照</span>
        </div>
        <div class="agent-timeline">${stepHtml}</div>
      </section>

      <section class="trace-card">
        <h4>最终提交结果</h4>
        ${finalHtml}
      </section>
      ${traceCropGalleryHtml(traceState.crops)}
    </div>
  `;
}

function traceTencentMs(ms) {
  const n = Number(ms) || 0;
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 1 : 2)} s`;
  return `${Math.round(n)} ms`;
}

function traceTencentSize(bytes) {
  const n = Number(bytes) || 0;
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(2)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

function traceRenderTencent() {
  const data = traceState.data;
  const ten = data.tencent || {};
  const api = ten.api || {};
  const norm = ten.normalization || {};
  const rawInfo = ten.raw || {};
  const qinfoOk = !!rawInfo.qinfo_available;
  const pdf = ten.pdf || {};
  const questions = ten.questions || [];
  const topItems = ten.top_items || [];
  const polls = api.polls || [];
  const sg = data.state_graph || {};
  const pages = sg.pages || [];
  const body = $('#traceBody');
  if (!body) return;

  traceState.crops = sg.crops || ten.crops || [];
  let pageObj = pages.find(p => Number(p.page) === Number(traceState.page)) || pages[0];
  traceState.page = pageObj ? pageObj.page : 1;
  traceRenderTabs(pages, traceState.page);
  traceRenderSignals(data.signals || []);

  const pollCount = Number(api.poll_count) || polls.length;
  const calls = Number(api.api_calls) || (1 + pollCount);
  const totalMs = Number(api.total_duration_ms) || Number((data.run || {}).duration_ms) || 0;
  const cost = Number(api.cost_cny) || 0;
  const unit = Number(api.unit_price_cny) || 0;
  const multiCount = (norm.multi_fragment_questions || []).length;
  const emptyCount = (norm.empty_text_questions || []).length;
  const pollSeq = polls.map(p => p.status || '?').join(' → ') || (api.job_status || '—');
  const pollTone = /DONE/.test(pollSeq) ? 'ok' : (polls.length ? 'info' : 'muted');

  const artifactLinks = [];
  const addArt = (a) => { if (a && a.url && !artifactLinks.some(x => x.url === a.url)) artifactLinks.push(a); };
  addArt(rawInfo.artifact);
  addArt(pdf.artifact);
  const artifactHtml = artifactLinks.length
    ? `<div class="trace-stage-artifacts">${artifactLinks.map(a => `<a class="trace-artifact-link" href="${traceEsc(a.url)}" target="_blank" rel="noopener">${traceEsc(a.label || a.path || '原始产物')}</a>`).join('')}</div>`
    : '';

  const submitErr = api.submit_error ? (typeof api.submit_error === 'string' ? api.submit_error : JSON.stringify(api.submit_error)) : '';
  const runStatus = String((data.run || {}).status || '');
  const submitTone = (submitErr || runStatus === 'failed') ? 'step-fail' : 'step-ok';
  const pdfTone = pdf.exists ? 'step-ok' : 'step-warn';
  const rawTone = rawInfo.qinfo_available ? 'step-ok' : 'step-warn';
  const rawBody = rawInfo.qinfo_available
    ? `JobStatus：<b>${traceEsc(api.job_status || '—')}</b> · RequestId：<span class="trace-mono">${traceEsc(api.request_id || '—')}</span><br>QuestionInfo ${Number(api.pages) || pages.length} 页 · 顶层 ResultList <b>${Number(norm.raw_top_items) || 0}</b> 条 → 解析展开后 <b>${Number(norm.parsed_items) || 0}</b> 条 → 归一化 <b>${Number(norm.final_questions) || questions.length}</b> 题`
    : `${rawInfo.available ? '原始返回不含 QuestionInfo（旧版保存格式/仅提交响应），无法回放原始条目与解析中间态。' : '未找到 tencent_raw_response.json（无腾讯云原始返回）。'}${api.job_status ? ` JobStatus：${traceEsc(api.job_status)}` : ''}`;
  const pollChips = polls.length
    ? polls.map(p => {
      const tone = p.status === 'DONE' ? 'ok' : (p.status === 'RUN' ? 'info' : 'fail');
      const extra = p.error ? ` · ${p.error}` : (p.exception ? ` · ${p.exception}` : '');
      return `<span class="trace-pill ${tone}" title="HTTP ${traceEsc(p.http_status == null ? '—' : p.http_status)}">#${traceEsc(p.index)} ${traceEsc(p.status || '?')} · ${traceEsc(traceTencentMs(p.elapsed_ms))}${traceEsc(extra)}</span>`;
    }).join(' ')
    : '<span class="muted small">无轮询记录</span>';

  const apiStepsHtml = `
    <div class="trace-journey">
      <div class="trace-step ${pdfTone}">
        <div class="trace-step-title">① 合成输入 PDF · tencent_input.pdf</div>
        <div class="trace-step-body">${pdf.exists
          ? `将 ${traceEsc(api.pages || '?')} 页试卷预览图合并为 1 个多页 PDF（${traceEsc(traceTencentSize(pdf.size_bytes))}），以 Base64 提交 QuestionInfo 异步切题。`
          : '<b>未找到 tencent_input.pdf</b>（可能在提交前即失败）。'}</div>
      </div>
      <div class="trace-step ${submitTone}">
        <div class="trace-step-title">② ${traceEsc(api.submit_action || 'SubmitQuestionSplitJob')} · ${traceEsc(traceTencentMs(api.submit_elapsed_ms))}</div>
        <div class="trace-step-body">${submitErr
          ? `<span class="agent-inline-error">${traceEsc(submitErr)}</span>`
          : `JobId：<span class="trace-mono">${traceEsc(api.job_id || '—')}</span> · Region：${traceEsc(api.region || '—')} · Endpoint：${traceEsc(api.endpoint || '—')}`}</div>
      </div>
      <div class="trace-step ${polls.some(p => p.status && p.status !== 'RUN' && p.status !== 'DONE') ? 'step-fail' : (pollCount ? 'step-ok' : 'step-warn')}">
        <div class="trace-step-title">③ ${traceEsc(api.poll_action || 'DescribeQuestionSplitJob')} 轮询 · ${traceEsc(pollCount)} 次 / ${traceEsc(traceTencentMs(api.poll_duration_ms))}</div>
        <div class="trace-step-body">${pollChips}</div>
      </div>
      <div class="trace-step ${rawTone}">
        <div class="trace-step-title">④ 腾讯云原始返回（QuestionInfo → ResultList）</div>
        <div class="trace-step-body">${rawBody}${api.free_quota_note ? `<br><span class="muted small">${traceEsc(api.free_quota_note)}</span>` : ''}</div>
      </div>
    </div>`;

  const changeLabel = { flatten: '空容器展开', nested_merge: '嵌套合并', duplicate: '重复合并', option: '选项碎片合并' };
  const changeTone = { flatten: 'info', nested_merge: 'muted', duplicate: 'warn', option: 'ignored' };
  const changes = norm.changes || [];
  const changesHtml = !qinfoOk
    ? '<div class="muted small">原始返回不含 QuestionInfo（旧版保存格式），无法回放展开/合并变更；最终交付为库中保存的交付结果。</div>'
    : (changes.length
      ? `<ul class="tencent-change-list">${changes.map(c => (
        `<li><span class="trace-pill ${changeTone[c.type] || 'muted'}">${traceEsc(changeLabel[c.type] || c.type || '变更')}</span> <b class="trace-mono">${traceEsc(c.label || '')}</b> ${traceEsc(c.detail || '')}</li>`
      )).join('')}</ul>`
      : '<div class="muted small">无展开/合并变更（原始条目与交付题目一一对应）。</div>');

  const normHtml = `
    <div class="trace-kpi-grid tencent-norm-grid">
      <div class="trace-kpi">
        <div class="trace-kpi-label">腾讯云原始顶层 ResultList</div>
        <div class="trace-kpi-value">${qinfoOk ? `${traceEsc(norm.raw_top_items || 0)} 条` : '—'}</div>
        <div class="trace-kpi-sub">${qinfoOk ? `${traceEsc(norm.nested_parents_merged || 0)} 条含嵌套 Question.ResultList 文本并回父题` : '旧版原始返回不含 QuestionInfo'}</div>
      </div>
      <div class="trace-kpi">
        <div class="trace-kpi-label">解析展开后条目</div>
        <div class="trace-kpi-value">${qinfoOk ? `${traceEsc(norm.parsed_items || 0)} 条` : '—'}</div>
        <div class="trace-kpi-sub">${qinfoOk ? `空容器展开 ${traceEsc(norm.flattened_wrappers || 0)} 处 · 父题合并 ${traceEsc(norm.nested_parents_merged || 0)} 处` : '无法回放解析中间态'}</div>
      </div>
      <div class="trace-kpi">
        <div class="trace-kpi-label">碎片并入宿主题</div>
        <div class="trace-kpi-value">${qinfoOk ? `${traceEsc((norm.duplicate_merges || 0) + (norm.option_merges || 0))} 处` : '—'}</div>
        <div class="trace-kpi-sub">${qinfoOk ? `重复条目 ${traceEsc(norm.duplicate_merges || 0)} · 仅选项碎片 ${traceEsc(norm.option_merges || 0)}` : '无法回放解析中间态'}</div>
      </div>
      <div class="trace-kpi">
        <div class="trace-kpi-label">最终交付（顺序编号 1..N）</div>
        <div class="trace-kpi-value">${traceEsc(norm.final_questions || questions.length)} 题 / ${traceEsc(norm.fragments || 0)} 片段</div>
        <div class="trace-kpi-sub">多片段 ${traceEsc(multiCount)} 题 · 空文本 ${traceEsc(emptyCount)} 题</div>
      </div>
    </div>
    <div class="tencent-norm-changes">${changesHtml}</div>
    <div class="muted small tencent-rule-note">${traceEsc(norm.rule_note || '')}</div>`;

  const states = pageObj ? (pageObj.states || []) : [];
  const flowRows = [];
  for (let i = 0; i < states.length; i += 2) flowRows.push(states.slice(i, i + 2));
  const flowHtml = flowRows.map((row, ri) => {
    const cards = row.map((st, i) => (
      traceStateCardHtml(st) + (i < row.length - 1 ? '<div class="trace-state-arrow" aria-hidden="true">→</div>' : '')
    )).join('');
    const connector = ri < flowRows.length - 1 ? '<div class="trace-state-row-down" aria-hidden="true">↓</div>' : '';
    return `<div class="trace-state-row">${cards}</div>${connector}`;
  }).join('');

  const legend = `<div class="trace-legend tencent-legend">
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#2563eb;background:rgba(37,99,235,.16)"></span>原始 ResultList 条目 / 保留条目</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#0d9488;background:rgba(13,148,136,.16)"></span>空容器展开子条目</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#7c3aed;background:rgba(124,58,237,.16)"></span>仅选项碎片（并入宿主）</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#d97706;background:rgba(217,119,6,.16)"></span>原始嵌套 Question.ResultList 子项 / 重复条目（虚线）</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#dc2626;background:rgba(220,38,38,.16)"></span>未归属</span>
    <span class="trace-legend-item">最终结果按题号 1..N 着色，<b>Q15·1 / Q15·2</b> = 同一题多片段</span>
  </div>`;

  const qRows = questions.map(q => {
    const mergedParts = [];
    if (q.merged_option_labels && q.merged_option_labels.length) {
      mergedParts.push(`选项：${q.merged_option_labels.map(l => `<span class="trace-mono">${traceEsc(l)}</span>`).join('、')}`);
    }
    if (q.merged_duplicate_labels && q.merged_duplicate_labels.length) {
      mergedParts.push(`重复：${q.merged_duplicate_labels.map(l => `<span class="trace-mono">${traceEsc(l)}</span>`).join('、')}`);
    }
    if (q.from_flatten) mergedParts.push('<span class="trace-pill info">空容器展开</span>');
    const cropCell = q.crop_url
      ? `<button type="button" class="trace-id-btn" onclick="traceOpenCropLightbox(${Number(q.qi)})">查看</button>`
      : '<span class="muted small">—</span>';
    return `<tr>
      <td><b>Q${traceEsc(q.number)}</b></td>
      <td>${traceEsc((q.pages || [q.page]).join('、'))}</td>
      <td>${traceEsc(q.fragment_count || 0)}</td>
      <td>${q.source_label ? `<span class="trace-mono">${traceEsc(q.source_label)}</span>` : '—'}</td>
      <td>${mergedParts.join('<br>') || '—'}</td>
      <td class="tencent-q-text">${q.empty_text ? '<span class="trace-pill warn">空文本</span>' : traceEsc(q.text_preview || '')}</td>
      <td>${cropCell}</td>
    </tr>`;
  }).join('');

  const modeLabel = { normal: '普通条目', flatten: '空容器展开', nested_merge: '父题合并嵌套文本' };
  const modePill = { normal: 'muted', flatten: 'info', nested_merge: 'muted' };
  const rawRows = topItems.map(t => {
    const outcomes = (t.outcomes || []).map(o => {
      if (!o.order) return `<span class="trace-mono">${traceEsc(o.label)}</span> → <span class="trace-pill fail">未归属</span>`;
      if (o.role === 'option') return `<span class="trace-pill ignored">选项</span> <span class="trace-mono">${traceEsc(o.label)}</span> → <b>Q${traceEsc(o.order)}</b>`;
      if (o.role === 'duplicate') return `<span class="trace-pill warn">重复</span> <span class="trace-mono">${traceEsc(o.label)}</span> → <b>Q${traceEsc(o.order)}</b>`;
      return `<span class="trace-mono">${traceEsc(o.label)}</span> → <b>Q${traceEsc(o.order)}</b>`;
    }).join('<br>') || '—';
    return `<tr>
      <td><b class="trace-mono tencent-raw-label">${traceEsc(t.label)}</b></td>
      <td>${traceEsc(t.qi_page)}</td>
      <td>${traceEsc(t.coord_count || 0)}</td>
      <td>${t.nested_count ? `含 ${traceEsc(t.nested_count)}` : '—'}</td>
      <td><span class="trace-pill ${modePill[t.mode] || 'muted'}">${traceEsc(modeLabel[t.mode] || t.mode || '—')}</span></td>
      <td>${outcomes}</td>
      <td class="tencent-q-text">${traceEsc(t.text || '')}</td>
    </tr>`;
  }).join('');

  body.innerHTML = `
    <div class="agent-trace-page tencent-trace-page">
      <section class="trace-card agent-summary-card">
        <div class="trace-kpi-grid">
          <div class="trace-kpi">
            <div class="trace-kpi-label">腾讯云异步任务 / 区域</div>
            <div class="trace-kpi-value">${traceEsc(api.job_id || '—')}</div>
            <div class="trace-kpi-sub">${traceEsc(api.region || '—')} · ${traceEsc(api.endpoint || '—')}</div>
          </div>
          <div class="trace-kpi">
            <div class="trace-kpi-label">API 调用 / 轮询</div>
            <div class="trace-kpi-value">${traceEsc(calls)} 次</div>
            <div class="trace-kpi-sub">Submit ×1 + Describe ×${traceEsc(pollCount)} · 状态：<span class="trace-pill ${pollTone}">${traceEsc(pollSeq)}</span></div>
          </div>
          <div class="trace-kpi">
            <div class="trace-kpi-label">耗时 / 费用</div>
            <div class="trace-kpi-value">${traceEsc(traceTencentMs(totalMs))}</div>
            <div class="trace-kpi-sub">提交 ${traceEsc(traceTencentMs(api.submit_elapsed_ms))} · 轮询 ${traceEsc(traceTencentMs(api.poll_duration_ms))} · ¥${traceEsc(cost)}（${traceEsc(api.pages || '?')} 页 × ¥${traceEsc(unit)}）</div>
          </div>
          <div class="trace-kpi">
            <div class="trace-kpi-label">返回 → 解析 → 交付</div>
            <div class="trace-kpi-value">${traceEsc(norm.final_questions || questions.length)} 题 / ${traceEsc(norm.fragments || 0)} 片段</div>
            <div class="trace-kpi-sub">${qinfoOk
              ? `顶层 ResultList ${traceEsc(norm.raw_top_items || 0)} 条 → 解析 ${traceEsc(norm.parsed_items || 0)} 条 · 多片段 ${traceEsc(multiCount)} 题 · 空文本 ${traceEsc(emptyCount)} 题`
              : `原始返回不含 QuestionInfo（旧版格式）· 多片段 ${traceEsc(multiCount)} 题 · 空文本 ${traceEsc(emptyCount)} 题`}</div>
          </div>
        </div>
        ${artifactHtml}
      </section>

      <section class="trace-card">
        <h4>腾讯云 API 调用链：合成 PDF → Submit → Describe 轮询 → 原始返回</h4>
        ${apiStepsHtml}
      </section>

      <section class="trace-card">
        <h4>归一化（纯规则后处理，不改动腾讯云原始返回）</h4>
        ${normHtml}
      </section>

      <section class="trace-card">
        <div class="agent-section-head">
          <h4>逐页状态图：原页 → 腾讯云原始返回 → 解析展开/合并 → 最终切题结果</h4>
          <span class="muted small">第 ${traceEsc(traceState.page)} 页 · 点击任意状态图放大查看（含原始产物链接）</span>
        </div>
        ${flowHtml || '<div class="trace-empty">没有可展示的页面状态图</div>'}
        ${legend}
      </section>

      ${traceCropGalleryHtml(traceState.crops)}

      <section class="trace-card">
        <div class="agent-section-head">
          <h4>最终交付题目与来源（Q1..Q${traceEsc(questions.length)}）</h4>
          <span class="muted small">${traceEsc(questions.length)} 题 · ${traceEsc(norm.fragments || 0)} 片段 · 来源列 = 该题主条目在腾讯云 ResultList 中的位置（R{QuestionInfo 页}-{ResultList 序号}）</span>
        </div>
        <div class="trace-table-wrap">
          <table class="trace-table">
            <thead><tr><th>题号</th><th>页</th><th>片段</th><th>来源 ResultList 条目</th><th>合并 / 展开来源</th><th>文本摘要</th><th>裁图</th></tr></thead>
            <tbody>${qRows || '<tr><td colspan="7" class="muted">无题目</td></tr>'}</tbody>
          </table>
        </div>
      </section>

      <details class="trace-card agent-section" open>
        <summary class="agent-section-title">腾讯云原始 ResultList 条目 → 最终题号对照（${traceEsc(topItems.length)} 条）</summary>
        <div class="trace-table-wrap">
          <table class="trace-table">
            <thead><tr><th>原始条目</th><th>页</th><th>Coord</th><th>嵌套</th><th>解析模式</th><th>最终归属</th><th>文本摘要</th></tr></thead>
            <tbody>${rawRows || '<tr><td colspan="7" class="muted">无原始条目（原始返回不含 QuestionInfo 或未找到原始返回）</td></tr>'}</tbody>
          </table>
        </div>
      </details>
    </div>
  `;
}

function traceRender() {
  const data = traceState.data;
  const body = $('#traceBody');
  if (!body) return;
  if (!data) {
    body.innerHTML = '<div class="list-loading muted">加载状态图…</div>';
    return;
  }
  if (data.kind === 'agent_react') {
    traceSetHeader(`切题 Agent 执行 Trace · #${traceState.runId}${data.task_name ? ` · ${traceEsc(data.task_name)}` : ''}`, '初始输入 → 每一步 Thought / Action / Observation → 最终提交；点击观察图可放大，用于 bad case 追踪');
  } else if (data.kind === 'tencent_async') {
    traceSetHeader(`腾讯云 API 切题 Trace · #${traceState.runId}${data.task_name ? ` · ${traceEsc(data.task_name)}` : ''}`, '输入原页 → SubmitQuestionSplitJob → DescribeQuestionSplitJob 轮询 → 腾讯云原始返回 → 解析/合并（纯规则）→ 最终交付；点击任意状态图可放大查看');
  } else {
    traceSetHeader(`工作流状态图 · <span id="traceRunLabel">#${traceState.runId}${traceState.label ? ` · ${traceEsc(traceState.label)}` : ''}</span>`, '从输入原页到最终切题结果，每一步的中间状态都是一张可对照的图；点击任意状态图可放大查看');
  }
  if (!data.available) {
    traceRenderTabs([], null);
    traceRenderSignals([]);
    body.innerHTML = `<div class="trace-card"><h4>Trace 不可用</h4><p class="trace-hint">${traceEsc(data.reason || '当前运行没有可用的 Trace 产物')}</p></div>`;
    return;
  }
  if (data.kind === 'agent_react' && data.agent) {
    traceRenderAgent();
    return;
  }
  if (data.kind === 'tencent_async' && data.tencent) {
    traceRenderTencent();
    return;
  }
  const sg = data.state_graph || {};
  const pages = sg.pages || [];
  if (!pages.length) {
    body.innerHTML = '<div class="trace-card"><h4>没有可展示的状态图</h4><p class="trace-hint">未在工作流产物中找到页面状态图。</p></div>';
    return;
  }
  let pageObj = pages.find(p => Number(p.page) === Number(traceState.page)) || pages[0];
  traceState.page = pageObj.page;
  traceState.crops = sg.crops || [];
  traceRenderTabs(pages, pageObj.page);
  traceRenderSignals(data.signals || []);

  const states = pageObj.states || [];
  const rows = [];
  for (let i = 0; i < states.length; i += 3) rows.push(states.slice(i, i + 3));
  const flowHtml = rows.map((row, ri) => {
    const cards = row.map((st, i) => (
      traceStateCardHtml(st) + (i < row.length - 1 ? '<div class="trace-state-arrow" aria-hidden="true">→</div>' : '')
    )).join('');
    const connector = ri < rows.length - 1 ? '<div class="trace-state-row-down" aria-hidden="true">↓</div>' : '';
    return `<div class="trace-state-row">${cards}</div>${connector}`;
  }).join('');

  const pageLabel = `第 ${traceEsc(pageObj.page)} 页`;
  body.innerHTML = `
    <div class="trace-flow-title">
      <span>状态链：原页 <b>→</b> OCR 原始行 <b>→</b> 候选块 <b>→</b> 语义分组 <b>→</b> 清洗/归属 <b>→</b> 最终切题结果</span>
      <span class="muted small">${pageLabel} · 点击任意状态图放大查看</span>
    </div>
    <div class="trace-state-flow">${flowHtml}</div>
    ${traceCropGalleryHtml(traceState.crops)}
  `;
}

document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  const lb = document.getElementById('traceLightbox');
  if (lb && !lb.classList.contains('hidden')) {
    e.stopPropagation();
    traceCloseLightbox();
  }
});