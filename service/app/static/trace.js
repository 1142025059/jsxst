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
  const label = $('#traceRunLabel');
  if (label) label.textContent = `#${runId} · ${run.strategy_label || run.strategy || ''}`;
  const tabs = $('#tracePageTabs');
  if (tabs) tabs.innerHTML = '';
  const signals = $('#traceSignalChips');
  if (signals) signals.innerHTML = '';
  const body = $('#traceBody');
  if (body) body.innerHTML = '<div class="list-loading muted">加载状态图…</div>';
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
    ? frags.map(f => `第${f.page}页 [${(f.bbox || []).join(', ')}]`).join('；')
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

function traceRender() {
  const data = traceState.data;
  const body = $('#traceBody');
  if (!body) return;
  if (!data) {
    body.innerHTML = '<div class="list-loading muted">加载状态图…</div>';
    return;
  }
  if (!data.available) {
    traceRenderTabs([], null);
    traceRenderSignals([]);
    body.innerHTML = `<div class="trace-card"><h4>Trace 不可用</h4><p class="trace-hint">${traceEsc(data.reason || '当前运行没有可用的工作流 Trace 产物')}</p></div>`;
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