/* Workflow stage Trace modal: inspect a run block-by-block and question-by-question. */
const traceState = {
  runId: null,
  data: null,
  query: '',
  loading: false,
};

function traceEsc(value) {
  return escapeHtml(value == null ? '' : value);
}

function traceFmtBbox(bbox) {
  return Array.isArray(bbox) && bbox.length === 4 ? `[${bbox.map(v => Number(v)).join(', ')}]` : '—';
}

function traceKindText(b) {
  if (!b) return '—';
  return b.kind === 'figure' ? 'figure · 残余墨迹连通域规则块（无 OCR 文本）' : 'text · qwen3.5-ocr 文字行';
}

function traceTextHtml(b) {
  const text = String((b && b.text) || '').trim();
  if (!text || text === '[图示/非文字区域]') {
    return '<span class="muted">[图示/非文字区域]（占位符，无 OCR 文本）</span>';
  }
  return traceEsc(text);
}

function traceBidButton(bid, cls = '') {
  return `<button type="button" class="trace-id-btn ${cls}" onclick="traceGo('${traceEsc(bid)}')">${traceEsc(bid)}</button>`;
}

function traceQButton(number) {
  return `<button type="button" class="trace-chip" onclick="traceGo('Q${traceEsc(number)}')">Q${traceEsc(number)}</button>`;
}

function traceArtifactLinkHtml(art) {
  if (!art || !art.url) return '';
  return `<a class="trace-artifact-link" href="${traceEsc(art.url)}" target="_blank" rel="noopener" title="${traceEsc(art.path || '')}">${traceEsc(art.label || art.path || '文件')}</a>`;
}

function traceStagesHtml() {
  const data = traceState.data;
  const stages = (data && data.stages) || [];
  return stages.map(st => {
    const status = st.status || 'ok';
    const metrics = st.metrics || {};
    let extra = '';
    if (st.id === 'grouping') {
      const ignored = metrics.ignored_blocks || [];
      if (ignored.length) {
        extra = `<div class="trace-stage-chips"><span class="muted small">ignored：</span>${ignored.slice(0, 16).map(id => traceBidButton(id)).join('')}${ignored.length > 16 ? '<span class="muted small">…</span>' : ''}</div>`;
      }
      const pm = metrics.prompt || {};
      if (pm.sha256) {
        extra += `<div class="trace-stage-note muted small">prompt sha256 ${traceEsc(String(pm.sha256).slice(0, 12))}… · 选项先验 ${pm.has_option_prior ? '存在' : '未检测到'}</div>`;
      }
    }
    if (st.id === 'candidates' && metrics.figure_blocks != null) {
      extra = `<div class="trace-stage-note muted small">text ${metrics.text_blocks} / figure ${metrics.figure_blocks}（figure 由残余墨迹连通域生成）</div>`;
    }
    if (st.id === 'ownership' && metrics.summary) {
      const os = metrics.summary;
      extra = `<div class="trace-stage-note muted small">group_owned ${os.group_owned_blocks ?? '—'} · final_assigned ${os.final_assigned_blocks ?? '—'} · unassigned ${os.final_unassigned_blocks ?? '—'} · changed ${os.ownership_changed_blocks ?? 0}</div>`;
    }
    const arts = (st.artifacts || []).map(traceArtifactLinkHtml).join('');
    return `<section class="trace-stage-card trace-stage-${traceEsc(status)}">
      <div class="trace-stage-head">
        <span class="trace-stage-title">${traceEsc(st.label || st.id)}</span>
        <span class="trace-pill ${traceEsc(status)}">${status === 'ok' ? 'OK' : status === 'warn' ? '注意' : status === 'error' ? '错误' : traceEsc(status)}</span>
      </div>
      <div class="trace-stage-summary">${traceEsc(st.summary || '')}</div>
      ${extra}
      ${arts ? `<div class="trace-stage-artifacts">${arts}</div>` : ''}
    </section>`;
  }).join('');
}

function traceQuickChipsHtml() {
  const data = traceState.data;
  if (!data || !data.available) return '';
  const parts = [];
  const qs = data.questions || [];
  if (qs.length) {
    parts.push(`<span class="trace-chip-label">题目：</span>`);
    parts.push(qs.map(q => traceQButton(q.number)).join(''));
  }
  const suspectIds = [];
  for (const sig of (data.signals || [])) {
    for (const bid of (sig.blocks || [])) {
      if (!suspectIds.includes(bid)) suspectIds.push(bid);
    }
  }
  if (suspectIds.length) {
    parts.push(`<span class="trace-chip-label">可疑块：</span>`);
    parts.push(suspectIds.slice(0, 12).map(id => {
      const b = data.blocks[id];
      const cls = b && b.grouping && b.grouping.ignored ? 'warn' : '';
      return `<button type="button" class="trace-chip ${cls}" onclick="traceGo('${traceEsc(id)}')">${traceEsc(id)}</button>`;
    }).join(''));
  }
  return parts.join('');
}

function traceRenderQuickChips() {
  const el = $('#traceQuickChips');
  if (el) el.innerHTML = traceQuickChipsHtml();
}

function traceParseQuery(raw) {
  const s = String(raw || '').trim();
  if (!s) return { type: 'overview' };
  let m = s.match(/^B\s*(\d+)$/i);
  if (m) return { type: 'block', id: `B${m[1]}` };
  m = s.match(/^(?:Q|q|第)?\s*(\d+)\s*(?:题)?$/);
  if (m) return { type: 'question', number: m[1] };
  return { type: 'unknown', raw: s };
}

function traceBlockBoxHtml(b, opts, pageW, pageH) {
  const bbox = b.bbox || [];
  if (bbox.length !== 4 || !pageW || !pageH) return '';
  const [x0, y0, x1, y1] = bbox.map(Number);
  if (!(x1 > x0 && y1 > y0)) return '';
  const left = Math.max(0, Math.min(1, x0 / pageW)) * 100;
  const top = Math.max(0, Math.min(1, y0 / pageH)) * 100;
  const width = Math.max(0.2, Math.min(1, (x1 - x0) / pageW) * 100);
  const height = Math.max(0.2, Math.min(1, (y1 - y0) / pageH) * 100);

  const isTarget = opts.targetId === b.id;
  const isFinal = opts.finalSet && opts.finalSet.has(b.id);
  const isGrouped = opts.groupSet && opts.groupSet.has(b.id);
  const isRelated = opts.relatedSet && opts.relatedSet.has(b.id);
  const isUnassigned = b.ownership && b.ownership.final_owner_qi == null;

  let cls = 'trace-page-box';
  if (isTarget) cls += ' target';
  else if (isFinal) cls += ' final';
  else if (isGrouped) cls += ' grouped';
  else if (isUnassigned) cls += ' unassigned';
  else if (isRelated) cls += ' related';
  else cls += ' other';

  const showLabel = isTarget || isFinal || isGrouped || (isUnassigned && opts.showUnassigned !== false) || opts.showAllLabels;
  const tip = `${b.id} · ${b.kind} · ${b.text || ''} · bbox [${bbox.join(', ')}] · 最终：${b.final_status || '—'}`;
  const clickable = showLabel || isRelated || isTarget;
  const onclick = clickable ? ` onclick="event.stopPropagation(); traceGo('${traceEsc(b.id)}')"` : '';
  return `<div class="${cls}" style="left:${left}%;top:${top}%;width:${width}%;height:${height}%" title="${traceEsc(tip)}"${onclick}>
    ${showLabel ? `<span class="trace-box-tag">${traceEsc(b.id)}</span>` : ''}
  </div>`;
}

function tracePageOverlayHtml(pageNo, opts = {}) {
  const data = traceState.data;
  const page = ((data && data.pages) || []).find(p => Number(p.page) === Number(pageNo));
  if (!page || !page.url) return '<div class="muted small">未找到该页原图</div>';
  const pageW = Number(page.width) || 0;
  const pageH = Number(page.height) || 0;
  const blocks = Object.values((data && data.blocks) || {}).filter(b => Number(b.page) === Number(pageNo));
  const boxes = blocks.map(b => traceBlockBoxHtml(b, opts, pageW, pageH)).join('');
  return `<div class="trace-page-wrap">
    <img src="${traceEsc(page.url)}" alt="第 ${traceEsc(pageNo)} 页" />
    ${boxes}
  </div>
  <div class="trace-legend">
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#16a34a"></span>最终归属本页题目</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#2563eb"></span>分组归入本页题目</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#7c3aed;border-style:dashed"></span>ignored / 未归属</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#dc2626"></span>当前查询块</span>
    <span class="trace-legend-item"><span class="trace-legend-swatch" style="border-color:#cbd5e1"></span>其他题块</span>
  </div>`;
}

function traceOverviewHtml() {
  const data = traceState.data;
  const qs = data.questions || [];
  const signals = data.signals || [];
  const unassigned = data.unassigned_blocks || [];

  const signalsHtml = signals.length ? `
    <div class="trace-card">
      <h4>自动信号（只读提示，不是结论）</h4>
      ${signals.map(sig => `
        <div class="trace-signal">
          <span class="trace-pill ${sig.level === 'warn' ? 'warn' : sig.level === 'error' ? 'error' : 'info'}">${sig.level === 'warn' ? '注意' : sig.level === 'error' ? '错误' : '提示'}</span>
          <div>
            <div>${traceEsc(sig.message)}</div>
            ${(sig.blocks || []).length ? `<div class="trace-stage-chips">${(sig.blocks || []).slice(0, 16).map(id => traceBidButton(id)).join('')}${(sig.blocks || []).length > 16 ? ' <span class="muted small">…</span>' : ''}</div>` : ''}
          </div>
        </div>`).join('')}
    </div>` : '';

  const unassignedRows = unassigned.map(b => `
    <tr>
      <td>${traceBidButton(b.id)}</td>
      <td>${traceEsc(b.page)}</td>
      <td>${traceEsc(b.kind)}<div class="muted small">${traceEsc(b.source === 'ocr_text_line' ? 'OCR 文字行' : '残余墨迹规则块')}</div></td>
      <td>${traceEsc(b.text || '')}</td>
      <td class="trace-mono">${traceEsc(traceFmtBbox(b.bbox))}</td>
      <td>${b.grouping && b.grouping.ignored ? '<span class="trace-pill ignored">ignored</span>' : `<span class="trace-pill muted">${traceEsc((b.grouping && b.grouping.status) || '—')}</span>`}</td>
      <td>${(b.clean_views || []).length ? (b.clean_views || []).map(v => `Q${traceEsc(v.number)}${v.adjacent_ext ? '(邻接)' : ''}`).join('、') : '—'}</td>
      <td><span class="trace-pill fail">${traceEsc(b.reason || '未归属')}</span></td>
    </tr>`).join('');

  const questionCards = qs.map(q => `
    <button type="button" class="trace-question-card" onclick="traceGo('Q${traceEsc(q.number)}')">
      <div class="trace-question-card-head"><strong>Q${traceEsc(q.number)}</strong><span class="muted small">${(q.final.fragments || []).length} 片段</span></div>
      <div class="muted small">分组 ${(q.grouping_block_ids || []).length} 块 · 最终 ${(q.final.final_block_ids || []).length} 块</div>
    </button>`).join('');

  const unassignedCard = unassigned.length ? `
    <div class="trace-card">
      <h4>未归属 / ignored 块 <span class="badge">${unassigned.length}</span></h4>
      <p class="trace-hint">这些候选块在最终归属账本里没有 owner，不会出现在任何题目的最终片段/裁图中。点块 ID 查看它在分组、清洗、归属、交付每一步的完整流转。</p>
      <div class="trace-table-wrap"><table class="trace-table">
        <thead><tr><th>块 ID</th><th>页</th><th>类型 / 来源</th><th>OCR 文本</th><th>bbox</th><th>分组状态</th><th>清洗视图</th><th>原因</th></tr></thead>
        <tbody>${unassignedRows}</tbody>
      </table></div>
    </div>` : '';

  return `
    <div class="trace-card">
      <h4>怎么用 Trace 定位问题</h4>
      <p class="trace-hint">输入<b>题号</b>（如 <code>5</code> 或 <code>Q5</code>）查看该题在 分组 → 清洗 → 归属 → 交付 各阶段的块流转；输入<b>候选块 ID</b>（如 <code>B2</code>、<code>B15</code>）查看该块走过每一步后的状态与原因。候选块在 Stage 2 由 OCR 文字行 + 残余墨迹连通域规则生成，所以 figure 块的文本字段固定是 <code>[图示/非文字区域]</code>。</p>
    </div>
    ${signalsHtml}
    ${unassignedCard}
    <div class="trace-card">
      <h4>题目 Trace 快速入口 <span class="badge">${qs.length}</span></h4>
      <div class="trace-question-grid">${questionCards || '<div class="muted">暂无题目</div>'}</div>
    </div>`;
}

function traceQuestionHtml(number) {
  const data = traceState.data;
  const matches = (data.questions || []).filter(q => String(q.number) === String(number));
  if (!matches.length) {
    return `<div class="trace-card"><div class="trace-view-head"><button type="button" class="btn btn-ghost btn-sm" onclick="traceGo('')">← 返回概览</button><h3>未找到 Q${traceEsc(number)}</h3></div><p class="trace-hint">本次运行没有该题号的输出。可返回概览查看题目列表。</p></div>`;
  }
  const q = matches[0];
  const relatedIds = q.related_block_ids || [];
  const finalSet = new Set((q.final.final_block_ids || []).map(String));
  const groupSet = new Set((q.grouping_block_ids || []).map(String));
  const visSet = new Set((q.clean.vis_ids || []).map(String));
  const adjSet = new Set((q.clean.adjacent_ext_ids || []).map(String));
  const removedSet = new Set((q.clean.removed || []).map(String));
  const adoptedSet = new Set((q.clean.adopted || []).map(String));
  const cleanRemovedSet = new Set((q.final.clean_vlm_removed || []).map(String));

  const clean = q.clean || {};
  const delivery = q.delivery || {};
  const final = q.final || {};
  const fragments = final.fragments || [];
  const fragText = fragments.length
    ? fragments.map(f => `第${traceEsc(f.page)}页 ${traceEsc(traceFmtBbox(f.bbox))}`).join('；')
    : '无片段';

  const relatedBlocks = relatedIds.map(id => data.blocks[id]).filter(Boolean);
  const relatedPages = [...new Set([
    ...fragments.map(f => Number(f.page)),
    ...relatedBlocks.map(b => Number(b.page)),
  ])].filter(p => p > 0).sort((a, b) => a - b);

  const rows = relatedIds.map(id => {
    const b = data.blocks[id];
    if (!b) return '';
    const gCls = groupSet.has(id) ? 'ok' : (b.grouping.ignored ? 'ignored' : 'muted');
    const gText = groupSet.has(id) ? `归 Q${q.number}` : (b.grouping.ignored ? 'ignored' : (b.grouping.status || '—'));
    let viewText = '—';
    if (visSet.has(id)) viewText = adjSet.has(id) ? '本题视图（邻接扩展）' : '本题视图';
    else if ((b.clean.view_questions || []).length) viewText = b.clean.view_questions.map(v => `Q${v.number}${v.adjacent_ext ? '(邻接)' : ''}`).join('、');
    let actionText = '—';
    if (adoptedSet.has(id)) actionText = '<span class="trace-pill ok">adopted</span>';
    else if (removedSet.has(id)) actionText = '<span class="trace-pill warn">removed</span>';
    else if (cleanRemovedSet.has(id)) actionText = '<span class="trace-pill muted">本题 VLM 移除</span>';
    else if ((b.clean.removed_by || []).length) actionText = `<span class="trace-pill muted">被 Q${b.clean.removed_by.map(x => traceEsc(x.number)).join('、Q')} removed</span>`;
    const ownerText = b.ownership.final_owner_number != null
      ? `<span class="trace-pill ok">Q${traceEsc(b.ownership.final_owner_number)}</span>`
      : `<span class="trace-pill ${b.ownership.reason === 'unassigned_no_claimant' ? 'fail' : 'muted'}">${traceEsc(b.ownership.reason || '未归属')}</span>`;
    return `<tr>
      <td>${traceBidButton(id)}</td>
      <td>${traceEsc(b.page)}</td>
      <td>${traceEsc(b.kind)}<div class="muted small">${traceEsc(b.source === 'ocr_text_line' ? 'OCR 行' : '残余墨迹')}</div></td>
      <td>${traceTextHtml(b)}</td>
      <td class="trace-mono">${traceEsc(traceFmtBbox(b.bbox))}</td>
      <td><span class="trace-pill ${gCls}">${traceEsc(gText)}</span></td>
      <td>${traceEsc(viewText)}</td>
      <td>${actionText}</td>
      <td>${ownerText}</td>
      <td>${finalSet.has(id) ? '<span class="trace-pill final">✓ 最终</span>' : '<span class="muted">—</span>'}</td>
    </tr>`;
  }).join('');

  const overlayHtml = relatedPages.map(pageNo => `
    <div class="trace-card">
      <h4>第 ${traceEsc(pageNo)} 页 · 候选块分布与归属</h4>
      ${tracePageOverlayHtml(pageNo, { finalSet, groupSet, relatedSet: new Set(relatedIds) })}
    </div>`).join('');

  const cleanArt = clean.artifact ? traceArtifactLinkHtml(clean.artifact) : '';
  const imgs = [];
  if (clean.clean_view_url) imgs.push(`<div class="trace-image-card"><a href="${traceEsc(clean.clean_view_url)}" target="_blank" rel="noopener"><img src="${traceEsc(clean.clean_view_url)}" alt="清洗视图" /></a><div><a href="${traceEsc(clean.clean_view_url)}" target="_blank" rel="noopener">打开清洗视图（VLM 实际看到的内容）</a></div></div>`);
  if (clean.rule_image_url) imgs.push(`<div class="trace-image-card"><a href="${traceEsc(clean.rule_image_url)}" target="_blank" rel="noopener"><img src="${traceEsc(clean.rule_image_url)}" alt="规则裁图" /></a><div><a href="${traceEsc(clean.rule_image_url)}" target="_blank" rel="noopener">打开规则裁图</a></div></div>`);
  if (final.crop_url) imgs.push(`<div class="trace-image-card"><a href="${traceEsc(final.crop_url)}" target="_blank" rel="noopener"><img src="${traceEsc(final.crop_url)}" alt="最终裁图" /></a><div><a href="${traceEsc(final.crop_url)}" target="_blank" rel="noopener">打开最终交付裁图</a></div></div>`);

  const missingNote = !(q.grouping_block_ids || []).length
    ? '<div class="trace-signal"><span class="trace-pill error">注意</span><div>该题在分组结果中没有 block_ids（分组缺失/未识别到题目）。</div></div>'
    : '';
  const cleanCalled = clean.called === false
    ? '<span class="trace-pill muted">未调用 VLM 清洗</span>'
    : (clean.called ? '<span class="trace-pill ok">已调用</span>' : '<span class="trace-pill muted">—</span>');

  return `
    <div class="trace-card">
      <div class="trace-view-head">
        <button type="button" class="btn btn-ghost btn-sm" onclick="traceGo('')">← 返回概览</button>
        <h3>题目 Q${traceEsc(q.number)} Trace</h3>
        <span class="badge">qi ${traceEsc(q.qi)}</span>
        <span class="badge">第 ${traceEsc(q.page ?? '—')} 页</span>
        ${matches.length > 1 ? `<span class="muted small">同题号出现 ${matches.length} 次，显示第 1 个（qi ${traceEsc(q.qi)}）</span>` : ''}
      </div>
      ${missingNote}
      <div class="trace-kpi-grid">
        <div class="trace-kpi"><div class="trace-kpi-label">分组 VLM（Stage 3）</div><div class="trace-kpi-value">${(q.grouping_block_ids || []).length} 块</div><div class="trace-kpi-sub">${(q.grouping_block_ids || []).slice(0, 12).map(traceBidButton).join('')}${(q.grouping_block_ids || []).length > 12 ? '…' : ''}</div></div>
        <div class="trace-kpi"><div class="trace-kpi-label">清洗 VLM（Stage 4）</div><div class="trace-kpi-value">${cleanCalled}</div><div class="trace-kpi-sub">视图 ${(clean.vis_ids || []).length} 块（邻接 ${(clean.adjacent_ext_ids || []).length}） · removed ${(clean.removed || []).length} · adopted ${(clean.adopted || []).length}</div></div>
        <div class="trace-kpi"><div class="trace-kpi-label">归属解析（Stage 5）</div><div class="trace-kpi-value">${(delivery.final_block_ids || []).length} 块</div><div class="trace-kpi-sub">initial bbox ${traceEsc(traceFmtBbox(delivery.initial_bbox_union))} · final bbox ${traceEsc(traceFmtBbox((delivery.final_bboxes || [])[0]))}</div></div>
        <div class="trace-kpi"><div class="trace-kpi-label">交付（Stage 6）</div><div class="trace-kpi-value">${fragments.length} 片段</div><div class="trace-kpi-sub">${fragText}</div></div>
      </div>
      ${clean.error ? `<div class="trace-signal"><span class="trace-pill error">清洗错误</span><div>${traceEsc(clean.error)}</div></div>` : ''}
    </div>

    <div class="trace-card">
      <h4>本题相关候选块（分组 ∪ 清洗视图 ∪ 最终）</h4>
      <p class="trace-hint">点块 ID 查看该块完整流转；清洗视图里的邻接块可能是上一题/下一题被纳入本题视图的块，被 <code>removed</code> 不代表出错。</p>
      <div class="trace-table-wrap"><table class="trace-table">
        <thead><tr><th>块 ID</th><th>页</th><th>类型</th><th>OCR 文本</th><th>bbox</th><th>分组</th><th>清洗视图</th><th>清洗动作</th><th>归属</th><th>最终</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="10" class="muted">无关联候选块</td></tr>'}</tbody>
      </table></div>
    </div>

    ${overlayHtml}

    <div class="trace-card">
      <h4>原始产物与视图</h4>
      <div class="trace-stage-artifacts">${cleanArt}</div>
      ${imgs.length ? `<div class="trace-images" style="margin-top:8px">${imgs.join('')}</div>` : '<div class="muted small">无可用图片</div>'}
    </div>`;
}

function traceBlockHtml(bid) {
  const data = traceState.data;
  const b = (data.blocks || {})[bid];
  if (!b) {
    const stage = (data.stages || []).find(s => s.id === 'candidates');
    const filtered = (stage && stage.metrics && stage.metrics.filtered_ids) || [];
    const inFiltered = filtered.includes(bid);
    return `<div class="trace-card"><div class="trace-view-head"><button type="button" class="btn btn-ghost btn-sm" onclick="traceGo('')">← 返回概览</button><h3>未找到块 ${traceEsc(bid)}</h3></div><p class="trace-hint">${inFiltered ? '该块在候选块阶段被伪图示过滤（candidate_filter）移除，不在最终候选块中。' : '该 ID 不在本次运行的候选块清单中（检查输入是否正确，例如 B2 必须大写字母开头）。'}</p></div>`;
  }
  const g = b.grouping || {};
  const clean = b.clean || {};
  const own = b.ownership || {};
  const del = b.delivery || {};

  const stepCls = {
    cand: 'step-ok',
    group: g.status === 'assigned' ? 'step-ok' : (g.status === 'ignored' || g.status === 'missing' || g.status === 'unmentioned') ? 'step-warn' : 'step-ok',
    clean: (clean.removed_by || []).length ? 'step-warn' : ((clean.adopted_by || []).length ? 'step-ok' : (clean.view_questions || []).length ? 'step-ok' : ''),
    own: own.final_owner_qi != null ? 'step-ok' : 'step-fail',
    deliver: (del.in_final_questions || []).length ? 'step-ok' : 'step-fail',
  };

  const groupDesc = g.status === 'assigned'
    ? `分组 VLM 将本块归入 <b>Q${traceEsc(g.owner_number)}</b>（qi ${traceEsc(g.owner_qi)}）。`
    : g.status === 'ignored'
      ? '分组 VLM 将本块写入 <b>ignored_blocks</b>（未归入任何题目）。'
      : g.status === 'missing'
        ? '分组 VLM 输出既没有归入任何题目，也没有写入 ignored_blocks（<b>missing_blocks</b>）。'
        : '分组输出未提及本块（不应发生；请检查分组校验）。';

  const viewList = (clean.view_questions || []).map(v => `Q${traceEsc(v.number)}${v.adjacent_ext ? '（邻接扩展）' : ''}${v.called === false ? '（未调用）' : ''}`).join('、');
  const removedList = (clean.removed_by || []).map(v => `Q${traceEsc(v.number)} · ${traceEsc(v.case_id || '')}`).join('、');
  const adoptedList = (clean.adopted_by || []).map(v => `Q${traceEsc(v.number)} · ${traceEsc(v.case_id || '')}`).join('、');
  const protectedList = (clean.protected_removed_by || []).map(v => `Q${traceEsc(v.number)}`).join('、');
  let cleanDesc = '';
  if (viewList) cleanDesc += `出现在清洗视图：${viewList}。`;
  if (removedList) cleanDesc += ` 被 ${removedList} 判为 removed。`;
  if (adoptedList) cleanDesc += ` 被 ${adoptedList} adopted。`;
  if (protectedList) cleanDesc += ` protected_removed_by：${protectedList}。`;
  if (!cleanDesc) cleanDesc = '不在任何题目的 VLM 清洗视图中，因此清洗阶段没有对它做任何操作。';

  const finalQs = (del.in_final_questions || []).map(v => `Q${traceEsc(v.number)}`).join('、');
  let deliveryDesc = '';
  if (finalQs) deliveryDesc = `进入 ${finalQs} 的 final_block_ids，参与最终片段/裁图。`;
  else deliveryDesc = '未进入任何题目的 final_block_ids → 最终交付片段不会包含本块。';
  if ((del.erased_in_delivery || []).length) deliveryDesc += ` 另在交付阶段被涂白/擦除：${del.erased_in_delivery.map(v => `Q${traceEsc(v.number)}`).join('、')}。`;

  const viewNumbers = [...new Set([...(clean.view_questions || []).map(v => String(v.number)), ...(own.removed_by_numbers || []).map(String)])];

  // related artifacts
  const artifactList = [];
  const pushArts = (stageId) => {
    const st = (data.stages || []).find(s => s.id === stageId);
    for (const a of (st && st.artifacts) || []) {
      if (a && a.url && !artifactList.some(x => x.url === a.url)) artifactList.push(a);
    }
  };
  pushArts('candidates');
  pushArts('grouping');
  pushArts('ownership');
  for (const q of (data.questions || [])) {
    if (viewNumbers.includes(String(q.number)) && q.clean && q.clean.artifact && q.clean.artifact.url) {
      if (!artifactList.some(x => x.url === q.clean.artifact.url)) artifactList.push(q.clean.artifact);
    }
  }

  const pageHtml = tracePageOverlayHtml(b.page, { targetId: bid, showUnassigned: true });

  const relatedButtons = [];
  if (g.owner_number != null) relatedButtons.push(`<span class="muted small">分组归属：</span>${traceQButton(g.owner_number)}`);
  for (const v of (clean.view_questions || [])) relatedButtons.push(`<span class="muted small">出现在</span>${traceQButton(v.number)}<span class="muted small">清洗视图</span>`);
  if (own.final_owner_number != null) relatedButtons.push(`<span class="muted small">最终归属：</span>${traceQButton(own.final_owner_number)}`);

  return `
    <div class="trace-card">
      <div class="trace-view-head">
        <button type="button" class="btn btn-ghost btn-sm" onclick="traceGo('')">← 返回概览</button>
        <h3>候选块 ${traceEsc(bid)} Trace</h3>
        <span class="trace-pill ${b.kind === 'figure' ? 'ignored' : 'info'}">${traceEsc(b.kind)}</span>
        <span class="badge">第 ${traceEsc(b.page)} 页</span>
        <span class="trace-pill ${own.final_owner_qi != null ? 'ok' : 'fail'}">${own.final_owner_qi != null ? `最终归 Q${traceEsc(own.final_owner_number)}` : '最终未归属'}</span>
      </div>
      <div class="trace-block-meta">
        <div><span class="muted">来源：</span>${traceEsc(b.source_label || traceKindText(b))}</div>
        <div><span class="muted">bbox：</span><span class="trace-mono">${traceEsc(traceFmtBbox(b.bbox))}</span> <span class="muted">尺寸：</span>${traceEsc((b.size || []).join('×'))} px <span class="muted">文本：</span>${traceTextHtml(b)}</div>
        ${relatedButtons.length ? `<div class="trace-block-links">${relatedButtons.join(' ')}</div>` : ''}
      </div>
    </div>

    <div class="trace-card">
      <h4>分阶段流转（按时间顺序）</h4>
      <div class="trace-journey">
        <div class="trace-step ${stepCls.cand}">
          <div class="trace-step-title">① 候选块生成（Stage 2 · 规则）</div>
          <div class="trace-step-body">已检出 ✓ · 类型 <b>${traceEsc(b.kind)}</b> · 来源：${traceEsc(b.source_label || traceKindText(b))} · bbox ${traceEsc(traceFmtBbox(b.bbox))} · ${traceEsc((b.size || []).join('×'))} px${b.kind === 'figure' ? ' · 文本字段是固定占位符，无 OCR 文本' : ''}</div>
        </div>
        <div class="trace-step ${stepCls.group}">
          <div class="trace-step-title">② 语义分组（Stage 3 · deepseek-flash VLM）</div>
          <div class="trace-step-body">${groupDesc}</div>
        </div>
        <div class="trace-step ${stepCls.clean}">
          <div class="trace-step-title">③ 逐题 VLM 清洗（Stage 4 · deepseek-flash VLM）</div>
          <div class="trace-step-body">${cleanDesc}</div>
        </div>
        <div class="trace-step ${stepCls.own}">
          <div class="trace-step-title">④ 唯一归属解析（Stage 5 · ownership ledger）</div>
          <div class="trace-step-body">
            group_owner = ${own.group_owner_number != null ? `Q${traceEsc(own.group_owner_number)}` : '—'} ·
            removed_by = ${(own.removed_by_numbers || []).length ? `Q${(own.removed_by_numbers || []).map(traceEsc).join('、Q')}` : '—'} ·
            adopted_by = ${(own.adopted_by_numbers || []).length ? `Q${(own.adopted_by_numbers || []).map(traceEsc).join('、Q')}` : '—'} ·
            retainers = ${(own.retainers_numbers || []).length ? `Q${(own.retainers_numbers || []).map(traceEsc).join('、Q')}` : '—'} ·
            final_owner = ${own.final_owner_number != null ? `Q${traceEsc(own.final_owner_number)}` : '—'} ·
            reason = <b>${traceEsc(own.reason || '—')}</b> ·
            option_rule_tag = ${traceEsc(own.option_rule_tag || '—')}
          </div>
        </div>
        <div class="trace-step ${stepCls.deliver}">
          <div class="trace-step-title">⑤ 最终交付（Stage 6）</div>
          <div class="trace-step-body">${deliveryDesc}</div>
        </div>
      </div>
    </div>

    <div class="trace-card">
      <h4>第 ${traceEsc(b.page)} 页 · 本块位置（红框=当前块；紫框=ignored/未归属；绿框=最终归属其他块）</h4>
      ${pageHtml}
    </div>

    <div class="trace-card">
      <h4>原始产物</h4>
      <div class="trace-stage-artifacts">${artifactList.map(traceArtifactLinkHtml).join('') || '<span class="muted small">无</span>'}</div>
    </div>`;
}

function traceRenderBody() {
  const data = traceState.data;
  const body = $('#traceBody');
  if (!body) return;
  if (!data) {
    body.innerHTML = '<div class="list-loading muted">加载 Trace 中…</div>';
    return;
  }
  if (!data.available) {
    body.innerHTML = `<div class="trace-card"><h4>Trace 不可用</h4><p class="trace-hint">${traceEsc(data.reason || '当前运行没有可用的工作流 Trace 产物')}</p></div>`;
    return;
  }
  const parsed = traceParseQuery(traceState.query);
  let main = '';
  if (parsed.type === 'block') main = traceBlockHtml(parsed.id);
  else if (parsed.type === 'question') main = traceQuestionHtml(parsed.number);
  else if (parsed.type === 'unknown') {
    main = `<div class="trace-card"><h4>无法识别查询 “${traceEsc(parsed.raw)}”</h4><p class="trace-hint">请输入题号（如 <code>5</code> 或 <code>Q5</code>），或候选块 ID（如 <code>B2</code>、<code>B15</code>）。<button type="button" class="btn btn-ghost btn-sm" onclick="traceGo('')">返回概览</button></p></div>`;
  } else main = traceOverviewHtml();

  body.innerHTML = `<div class="trace-layout">
    <aside class="trace-side">
      <div class="trace-side-title">阶段概览（点击阶段卡片下方产物可看原始文件）</div>
      ${traceStagesHtml()}
    </aside>
    <main class="trace-main">${main}</main>
  </div>`;
}

function onTraceSearchInput(value) {
  traceState.query = value || '';
  traceRenderBody();
}

function traceGo(query) {
  traceState.query = query || '';
  const input = $('#traceSearch');
  if (input) input.value = traceState.query;
  traceRenderBody();
}

async function openTraceModal() {
  const runId = state.activeRunId || (state.activeRun && state.activeRun.id);
  if (!runId) {
    toast('请先打开一次切题结果，再查看 Trace', true);
    return;
  }
  traceState.runId = runId;
  traceState.data = null;
  traceState.query = '';
  const label = $('#traceRunLabel');
  const run = state.activeRun || {};
  if (label) label.textContent = `#${runId} · ${run.strategy_label || run.strategy || ''}`;
  const input = $('#traceSearch');
  if (input) input.value = '';
  const chips = $('#traceQuickChips');
  if (chips) chips.innerHTML = '';
  openModal('#traceModal');
  traceRenderBody();
  try {
    const data = await api(`/api/runs/${runId}/trace`);
    traceState.data = data;
    if (data && data.available) {
      const qs = (state.activeRun && state.activeRun.questions) || [];
      const sel = qs.find(q => q.id === state.selectedQuestionId) || qs[0];
      if (sel) {
        const no = sel.question_no || sel.sort_order;
        traceState.query = `Q${no}`;
        if (input) input.value = traceState.query;
      }
    }
    traceRenderQuickChips();
    traceRenderBody();
  } catch (e) {
    traceState.data = null;
    const body = $('#traceBody');
    if (body) body.innerHTML = `<div class="trace-card"><h4>加载 Trace 失败</h4><p class="trace-hint">${traceEsc(e.message || e)}</p></div>`;
  }
}