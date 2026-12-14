/* ==========================================================================
   SCRIPT ĐIỀU KHIỂN DASHBOARD SLA (VANILLA JS SẠCH, OFFLINE, DỄ SỬA)
   ========================================================================== */

const state = {
  activeTab: 'overview',
  showAll: false,
  redThr: window.DASHBOARD_CONFIG.defaultRedThr,
  yellowThr: window.DASHBOARD_CONFIG.defaultYellowThr,
  tier: 'ALL',
  page: 1,
  chartData: null,
  binWidth: 0.10,
  boxMode: 'res_log',
  descriptiveData: null,
  selectedScenarioId: 'balanced_budget',
  selectedScenarioName: 'Kịch bản D: Cân bằng 3-Moderate trong Trần công suất',
  dataSource: 'model10',
  verificationLoaded: false,
  lastTickets: [],
};

const $ = (id) => document.getElementById(id);

function escHtml(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function badgeClassForTier(tier) {
  if (tier.startsWith('DO')) return 'badge-red';
  if (tier.startsWith('VANG')) return 'badge-yellow';
  return 'badge-blue';
}

function tierShortName(tier) {
  if (tier.startsWith('DO')) return 'Đỏ - Can thiệp';
  if (tier.startsWith('VANG')) return 'Vàng - Theo dõi';
  return 'Xanh - Chuẩn';
}

function barColorForTier(tier) {
  if (tier.startsWith('DO')) return '#da1e28';
  if (tier.startsWith('VANG')) return '#b28600';
  return '#0f62fe';
}

/* --------------------------------------------------------------------------
   0. ĐIỀU HƯỚNG TAB & NÚT HIỆN TẤT CẢ
   -------------------------------------------------------------------------- */
function switchTab(tabKey, scrollTargetId = null) {
  state.activeTab = tabKey;
  document.querySelectorAll('.tab-btn').forEach((b) => {
    const isSel = b.dataset.tab === tabKey;
    b.classList.toggle('active', isSel);
    b.setAttribute('aria-selected', isSel ? 'true' : 'false');
  });
  document.querySelectorAll('.tab-panel').forEach((p) => {
    p.classList.toggle('active', p.dataset.tab === tabKey);
  });

  if (tabKey === 'scenarios' || state.showAll) loadScenarios();
  if (tabKey === 'descriptive' || state.showAll) loadDescriptive();
  if ((tabKey === 'verification' || state.showAll) && !state.verificationLoaded) {
    loadVerification();
    loadDataPreview();
  }

  if (scrollTargetId && $(scrollTargetId)) {
    setTimeout(() => $(scrollTargetId).scrollIntoView({ behavior: 'smooth', block: 'start' }), 60);
  }
}

/* --------------------------------------------------------------------------
   1. ĐỒNG BỘ THANH TRƯỢT NGƯỠNG & LINK XUẤT CSV
   -------------------------------------------------------------------------- */
function syncThresholdInputs(changedSource) {
  let y = parseFloat($('yellow-thr').value);
  let r = parseFloat($('red-thr').value);

  if (y >= r - 0.05) {
    if (changedSource === 'yellow') {
      r = Math.min(0.95, +(y + 0.05).toFixed(2));
      $('red-thr').value = r;
    } else {
      y = Math.max(0.05, +(r - 0.05).toFixed(2));
      $('yellow-thr').value = y;
    }
  }

  state.yellowThr = +y.toFixed(2);
  state.redThr = +r.toFixed(2);
  $('val-yellow-thr').textContent = state.yellowThr.toFixed(2);
  $('val-red-thr').textContent = state.redThr.toFixed(2);
  $('kpi-thr-label').textContent = state.yellowThr.toFixed(2);
  updateExportLink();
}

function updateExportLink() {
  const params = new URLSearchParams({
    red_thr: state.redThr,
    yellow_thr: state.yellowThr,
    tier: state.tier,
    priority: $('filter-priority').value,
    contact_type: $('filter-contact').value,
    category: $('filter-category').value,
    prob_band: $('filter-band').value,
    search: $('filter-search').value.trim(),
    sort_by: $('filter-sort').value,
  });
  $('btn-export-csv').href = `/api/export?${params.toString()}`;
}

/* --------------------------------------------------------------------------
   2. TAB 1: KPI TỔNG QUAN, 3 THẺ PHÂN TẦNG & 4 BIỂU ĐỒ CHÍNH
   -------------------------------------------------------------------------- */
async function loadOverview() {
  const res = await fetch(`/api/overview?red_thr=${state.redThr}&yellow_thr=${state.yellowThr}`);
  const data = await res.json();

  $('kpi-auc').textContent = data.model_metrics.roc_auc.toFixed(4);
  const hl = data.operational_highlight;
  $('kpi-coverage').textContent = `${hl.coverage_pct.toFixed(1)}%`;
  $('kpi-coverage-note').textContent = `Bắt được ${hl.caught_violations}/${hl.total_test_violations} ca trễ trong ${hl.attention_share_pct}% ticket (Đỏ + Vàng)`;

  const my = data.model_metrics.at_yellow;
  $('kpi-f1').textContent = `F1: ${my.f1.toFixed(4)}`;
  $('kpi-prf-note').textContent = `Prec: ${(my.precision * 100).toFixed(1)}% | Rec: ${(my.recall * 100).toFixed(1)}% | Acc: ${(my.accuracy * 100).toFixed(1)}%`;
  $('kpi-decisions').textContent = hl.decisions_logged;

  renderTierCards(data.tiers);
  renderTierBarChart(data.tiers);
  if (state.chartData) renderPrCurveChart(state.chartData.pr_curve);
}

function renderTierCards(tiers) {
  const box = $('tiers-cards');
  box.innerHTML = '';
  tiers.forEach((t) => {
    const colorClass = t.badge === 'red' ? 'tier-red' : (t.badge === 'yellow' ? 'tier-yellow' : 'tier-blue');
    const shortKey = t.key.split(' ')[0];
    const isActive = state.tier === shortKey ? 'active-tier' : '';

    const card = document.createElement('article');
    card.className = `card tier-card ${colorClass} ${isActive}`;
    card.innerHTML = `
      <div class="tier-top">
        <span class="badge ${badgeClassForTier(t.key)}">${escHtml(t.label)}</span>
        <span class="muted">${escHtml(t.rule)}</span>
      </div>
      <div class="tier-stats">Trễ thực tế: ${t.violation_rate_pct}%</div>
      <div class="tier-meta">${t.count} ticket (${t.share_pct}% tập test) · ${t.violations} ca vi phạm</div>
    `;
    card.addEventListener('click', () => {
      state.tier = state.tier === shortKey ? 'ALL' : shortKey;
      $('filter-tier').value = state.tier;
      state.page = 1;
      loadOverview();
      loadTickets();
    });
    box.appendChild(card);
  });
}

function renderTierBarChart(tiers) {
  $('chart-tiers').innerHTML = tiers.map((t) => `
    <div class="hbar-row">
      <span class="hbar-label">${escHtml(t.label)}</span>
      <div class="hbar-track"><div class="hbar-fill" style="width:${t.violation_rate_pct}%; background:${barColorForTier(t.key)};"></div></div>
      <span class="hbar-val">${t.violation_rate_pct}% (${t.count} ca)</span>
    </div>
  `).join('');
}

function renderPriorityChart(items) {
  $('chart-priority').innerHTML = items.map((p) => `
    <div class="hbar-row">
      <span class="hbar-label">${escHtml(p.priority)}</span>
      <div class="hbar-track"><div class="hbar-fill" style="width:${p.rate_pct}%; background:#0f62fe;"></div></div>
      <span class="hbar-val">Trễ ${p.rate_pct}% | Đóng góp ${p.share_pct}%</span>
    </div>
  `).join('');
}

function renderPrCurveChart(points) {
  const w = 480, h = 210, padL = 42, padR = 16, padT = 16, padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const xPos = (thr) => padL + ((thr - 0.05) / 0.90) * plotW;
  const yPos = (val) => padT + (1 - val) * plotH;

  const precPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xPos(p.threshold).toFixed(1)},${yPos(p.precision).toFixed(1)}`).join(' ');
  const recPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xPos(p.threshold).toFixed(1)},${yPos(p.recall).toFixed(1)}`).join(' ');

  const xYel = xPos(state.yellowThr).toFixed(1);
  const xRed = xPos(state.redThr).toFixed(1);

  $('chart-pr-curve').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="215" role="img" aria-label="Đồ thị Precision và Recall">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#e0e0e0"/>
      <line x1="${padL}" y1="${yPos(0.5)}" x2="${w - padR}" y2="${yPos(0.5)}" stroke="#e0e0e0" stroke-dasharray="3,3"/>
      <line x1="${xYel}" y1="${padT}" x2="${xYel}" y2="${padT + plotH}" stroke="#b28600" stroke-width="1.8" stroke-dasharray="5,4"/>
      <line x1="${xRed}" y1="${padT}" x2="${xRed}" y2="${padT + plotH}" stroke="#da1e28" stroke-width="1.8" stroke-dasharray="5,4"/>
      <path d="${precPath}" fill="none" stroke="#198038" stroke-width="2.4"/>
      <path d="${recPath}" fill="none" stroke="#da1e28" stroke-width="2.4"/>
      <text x="${xYel}" y="${padT + 13}" fill="#8e6a00" font-size="10.5" font-weight="700" text-anchor="middle">Vàng ${state.yellowThr.toFixed(2)}</text>
      <text x="${xRed}" y="${padT + 26}" fill="#da1e28" font-size="10.5" font-weight="700" text-anchor="middle">Đỏ ${state.redThr.toFixed(2)}</text>
      <text x="${padL + 6}" y="${padT + plotH - 8}" fill="#198038" font-size="11" font-weight="700">— Precision</text>
      <text x="${padL + 84}" y="${padT + plotH - 8}" fill="#da1e28" font-size="11" font-weight="700">— Recall</text>
      <text x="${padL}" y="${h - 8}" fill="#525252" font-size="10.5">0.05</text>
      <text x="${xPos(0.5)}" y="${h - 8}" fill="#525252" font-size="10.5" text-anchor="middle">Ngưỡng P = 0.50</text>
      <text x="${w - padR}" y="${h - 8}" fill="#525252" font-size="10.5" text-anchor="end">0.95</text>
      <text x="${padL - 6}" y="${padT + 8}" fill="#525252" font-size="10.5" text-anchor="end">1.0</text>
      <text x="${padL - 6}" y="${padT + plotH}" fill="#525252" font-size="10.5" text-anchor="end">0.0</text>
    </svg>
  `;
}

function renderBetaChart(posList, negList) {
  const maxAbs = 3.5;
  const rows = [
    ...posList.slice(0, 5).map((item) => ({ ...item, isPos: true })),
    ...negList.slice(0, 5).map((item) => ({ ...item, isPos: false })),
  ];
  $('chart-betas').innerHTML = rows.map((r) => {
    const pct = Math.min(100, (Math.abs(r.beta) / maxAbs) * 100).toFixed(1);
    const color = r.isPos ? '#da1e28' : '#198038';
    const sign = r.beta >= 0 ? '+' : '';
    return `
      <div class="hbar-row">
        <span class="hbar-label" title="${escHtml(r.label)}">${escHtml(r.label)}</span>
        <div class="hbar-track"><div class="hbar-fill" style="width:${pct}%; background:${color};"></div></div>
        <span class="hbar-val">β=${sign}${r.beta.toFixed(2)} (OR=${r.odds_ratio})</span>
      </div>
    `;
  }).join('');
}

async function loadCharts() {
  const res = await fetch('/api/charts');
  state.chartData = await res.json();
  renderPriorityChart(state.chartData.priority_paradox);
  renderPrCurveChart(state.chartData.pr_curve);
  renderBetaChart(state.chartData.beta_positive, state.chartData.beta_negative);
}

/* --------------------------------------------------------------------------
   3. TAB 2: KỊCH BẢN QUẢN LÝ TÁC NGHIỆP (WHAT-IF)
   -------------------------------------------------------------------------- */
async function loadScenarios() {
  const cap = parseInt($('input-capacity').value, 10) || 450;
  const bud = parseFloat($('input-budget').value) || 120;
  const eff = parseFloat($('input-effect').value) || 45;

  const params = new URLSearchParams({
    red_thr: state.redThr,
    yellow_thr: state.yellowThr,
    capacity_limit: cap,
    budget_million: bud,
    effect_pct: eff,
  });
  const res = await fetch(`/api/scenarios?${params.toString()}`);
  const data = await res.json();

  if (data.saved_decision && !$('chosen-scenario-note').dataset.dirty) {
    state.selectedScenarioId = data.saved_decision.scenario_id;
    state.selectedScenarioName = data.saved_decision.scenario_name;
    $('chosen-scenario-name').textContent = data.saved_decision.scenario_name;
    $('chosen-scenario-note').value = data.saved_decision.note;
  }

  $('scenario-baseline-bar').innerHTML = `
    <span class="baseline-chip">Nền Tập Test: <strong>${data.baseline.total_tickets}</strong> ticket · Trễ: <strong>${data.baseline.violations}</strong> ca (<strong>${data.baseline.violation_rate_pct}%</strong>)</span>
    <span class="baseline-chip">Số ca đủ tiền &amp; công suất trực tiếp: <strong>${data.inputs.effective_direct_slots}</strong> ca (Trần: ${data.inputs.capacity_limit} | Theo ngân sách: ${Math.floor(data.inputs.budget_million / data.inputs.unit_direct_cost)})</span>
    <span class="baseline-chip">Ngưỡng Đỏ ≥ <strong>${data.inputs.red_thr.toFixed(2)}</strong> · Vàng ≥ <strong>${data.inputs.yellow_thr.toFixed(2)}</strong></span>
  `;

  renderScenarioTradeoffChart(data.scenarios);
  renderScenarioCards(data.scenarios);
}

function renderScenarioTradeoffChart(scenarios) {
  const maxVal = Math.max(100, ...scenarios.flatMap((s) => [s.prevented_violations, s.overflow_count]));
  $('chart-scenario-tradeoff').innerHTML = scenarios.map((s) => {
    const prevPct = Math.min(100, (s.prevented_violations / maxVal) * 100).toFixed(1);
    const overPct = Math.min(100, (s.overflow_count / maxVal) * 100).toFixed(1);
    const shortTitle = s.short_name.split(':')[0];
    return `
      <div style="margin-bottom:12px;">
        <div class="hbar-row" style="margin-bottom:4px;">
          <span class="hbar-label">${escHtml(shortTitle)} (Giảm trễ)</span>
          <div class="hbar-track"><div class="hbar-fill" style="width:${prevPct}%; background:#198038;"></div></div>
          <span class="hbar-val">-${s.prevented_violations} ca (${s.new_violation_rate_pct}% mới)</span>
        </div>
        <div class="hbar-row" style="margin-bottom:0;">
          <span class="hbar-label muted">${escHtml(shortTitle)} (Vượt tải)</span>
          <div class="hbar-track"><div class="hbar-fill" style="width:${overPct}%; background:#da1e28;"></div></div>
          <span class="hbar-val" style="color:${s.overflow_count > 0 ? '#da1e28' : '#198038'};">
            ${s.overflow_count} tràn · ${s.flank_risk_count} ngoài ngưỡng
          </span>
        </div>
      </div>
    `;
  }).join('');
}

function renderScenarioCards(scenarios) {
  const box = $('scenario-cards-grid');
  box.innerHTML = scenarios.map((s) => {
    const selectedCls = s.id === state.selectedScenarioId ? 'selected-scenario' : '';
    const borderCls = `sc-${s.badge}`;
    return `
      <article class="card scenario-card ${borderCls} ${selectedCls}">
        <div class="sc-head">
          <div class="sc-title">${escHtml(s.short_name)}</div>
          <span class="badge badge-${s.badge}">${escHtml(s.level)}</span>
        </div>
        <div class="muted"><strong>Gắn Feature:</strong> ${escHtml(s.feature_link)}</div>
        <div class="sc-metrics">
          <div>Mục tiêu: <strong>${s.targeted_count}</strong> ca</div>
          <div>Xử lý được: <strong>${s.covered_count}</strong> ca</div>
          <div>Vượt tải: <strong style="color:${s.overflow_count > 0 ? '#da1e28' : '#198038'};">${s.overflow_count}</strong> ca</div>
          <div>Ngoài ngưỡng: <strong style="color:${s.flank_risk_count > 0 ? '#da1e28' : '#198038'};">${s.flank_risk_count}</strong> ca</div>
          <div>Chi phí: <strong>${s.cost_million} tr</strong></div>
          <div>Giảm trễ ròng: <strong style="color:#198038;">-${s.prevented_violations} ca</strong></div>
        </div>
        <div class="sub-cell">${escHtml(s.model_counterfactual_note || '')}</div>
        <p class="sc-verdict"><strong>Đánh giá:</strong> ${escHtml(s.verdict)}</p>
        <button type="button" class="btn btn-outline btn-sm js-choose-scenario" data-id="${escHtml(s.id)}" data-name="${escHtml(s.short_name)}">
          ${s.id === state.selectedScenarioId ? '✓ Đang chọn để báo cáo' : 'Chọn kịch bản này'}
        </button>
      </article>
    `;
  }).join('');

  box.querySelectorAll('.js-choose-scenario').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedScenarioId = btn.dataset.id;
      state.selectedScenarioName = btn.dataset.name;
      $('chosen-scenario-name').textContent = btn.dataset.name;
      renderScenarioCards(scenarios);
    });
  });
}

async function saveScenarioDecision() {
  const note = $('chosen-scenario-note').value.trim();
  const res = await fetch('/api/scenarios/decision', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      scenario_id: state.selectedScenarioId,
      scenario_name: state.selectedScenarioName,
      note,
    }),
  });
  const out = await res.json();
  if (out.ok) {
    $('scenario-save-status').textContent = '✓ Đã ghi nhận lựa chọn của Quản lý.';
    $('chosen-scenario-note').dataset.dirty = '';
  }
}

/* --------------------------------------------------------------------------
   4. TAB 3: THỐNG KÊ MÔ TẢ, HISTOGRAM THEO BIN, BOX PLOT & TƯƠNG QUAN
   -------------------------------------------------------------------------- */
async function loadDescriptive() {
  const res = await fetch(`/api/descriptive?bin_width=${state.binWidth}`);
  const data = await res.json();
  state.descriptiveData = data;

  renderHistPolygonChart(data.hist_prob);
  renderBoxPlotChart();
  renderDescriptiveStatsTable();
  renderEdaStageSummary(data.eda_stage_summary || []);
  renderReassignmentChart(data.reassignment_impact);
  renderCorrelationChart(data.correlations);
}

function renderEdaStageSummary(rows) {
  const tb = $('eda-stage-tbody');
  if (!tb) return;
  const keep = rows.filter((r) => ['stage1_feb_apr_2016', 'stage2_may_2016_plus'].includes(r.dataset) && ['resolution_time_hours', 'reassignment_count', 'open_hour'].includes(r.feature));
  if (keep.length === 0) {
    tb.innerHTML = '<tr><td colspan="7" class="center muted">Chưa có dữ liệu đối chiếu.</td></tr>';
    return;
  }
  const dsMap = { stage1_feb_apr_2016: 'Mẫu gốc (<01/05)', stage2_may_2016_plus: 'Mới (≥01/05)' };
  tb.innerHTML = keep.map((r) => `
    <tr>
      <td><strong>${escHtml(dsMap[r.dataset] || r.dataset)}</strong></td>
      <td><code>${escHtml(r.feature)}</code></td>
      <td>${Number(r.count).toLocaleString('vi-VN')}</td>
      <td>${r.mean}</td>
      <td><strong>${r.median_50pct}</strong></td>
      <td>${r.iqr}</td>
      <td>${r.skewness}</td>
    </tr>
  `).join('');
}

function renderHistPolygonChart(bins) {
  const w = 520, h = 230, padL = 44, padR = 16, padT = 22, padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxPct = Math.max(25, ...bins.flatMap((b) => [b.pct_0, b.pct_1])) * 1.15;
  const xPos = (mid) => padL + mid * plotW;
  const yPos = (val) => padT + (1 - val / maxPct) * plotH;
  const slotW = plotW / bins.length;
  const barW = Math.max(3, slotW * 0.36);

  const barsSvg = bins.map((b) => {
    const cx = xPos(b.mid);
    const h0 = (b.pct_0 / maxPct) * plotH;
    const h1 = (b.pct_1 / maxPct) * plotH;
    return `
      <rect x="${(cx - barW - 1).toFixed(1)}" y="${(padT + plotH - h0).toFixed(1)}" width="${barW.toFixed(1)}" height="${h0.toFixed(1)}" fill="#0f62fe" opacity="0.58"/>
      <rect x="${(cx + 1).toFixed(1)}" y="${(padT + plotH - h1).toFixed(1)}" width="${barW.toFixed(1)}" height="${h1.toFixed(1)}" fill="#da1e28" opacity="0.58"/>
    `;
  }).join('');

  const poly0 = bins.map((b, i) => `${i === 0 ? 'M' : 'L'}${xPos(b.mid).toFixed(1)},${yPos(b.pct_0).toFixed(1)}`).join(' ');
  const poly1 = bins.map((b, i) => `${i === 0 ? 'M' : 'L'}${xPos(b.mid).toFixed(1)},${yPos(b.pct_1).toFixed(1)}`).join(' ');
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  $('chart-hist-poly').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="230" role="img" aria-label="Histogram và đa giác tần số">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#e0e0e0"/>
      ${barsSvg}
      <path d="${poly0}" fill="none" stroke="#0043ce" stroke-width="2.2"/>
      <path d="${poly1}" fill="none" stroke="#a2191f" stroke-width="2.2"/>
      ${bins.map((b) => `<circle cx="${xPos(b.mid).toFixed(1)}" cy="${yPos(b.pct_0).toFixed(1)}" r="2.8" fill="#0043ce"/><circle cx="${xPos(b.mid).toFixed(1)}" cy="${yPos(b.pct_1).toFixed(1)}" r="2.8" fill="#a2191f"/>`).join('')}
      <text x="${w - padR - 8}" y="${padT + 14}" fill="#0043ce" font-size="11" font-weight="700" text-anchor="end">— Đúng hạn (y=0)</text>
      <text x="${w - padR - 8}" y="${padT + 28}" fill="#a2191f" font-size="11" font-weight="700" text-anchor="end">— Vi phạm SLA (y=1)</text>
      ${ticks.map((t) => `<text x="${xPos(t).toFixed(1)}" y="${h - 10}" fill="#525252" font-size="10.5" text-anchor="middle">${t.toFixed(1)}</text>`).join('')}
      <text x="${padL - 6}" y="${padT + 10}" fill="#525252" font-size="10.5" text-anchor="end">${maxPct.toFixed(0)}%</text>
      <text x="${padL - 6}" y="${padT + plotH}" fill="#525252" font-size="10.5" text-anchor="end">0%</text>
    </svg>
  `;
}

function getBoxStatsGroup() {
  const d = state.descriptiveData;
  if (state.boxMode === 'res_raw') return { title: 'Thời gian (Giờ gốc)', unit: 'h', obj: d.stats_resolution_raw };
  if (state.boxMode === 'prob') return { title: 'Xác suất rủi ro P', unit: '', obj: d.stats_prob };
  return { title: 'log10(Giờ + 1)', unit: '', obj: d.stats_resolution_log };
}

function renderBoxPlotChart() {
  if (!state.descriptiveData) return;
  const g = getBoxStatsGroup();
  const groups = [
    { label: 'Toàn tập', s: g.obj.all, fill: '#e0e0e0', stroke: '#161616' },
    { label: 'Đúng hạn (y=0)', s: g.obj.ontime, fill: '#d0e2ff', stroke: '#0f62fe' },
    { label: 'Vi phạm SLA (y=1)', s: g.obj.violate, fill: '#ffd7d9', stroke: '#da1e28' },
  ];

  const w = 520, h = 236, padL = 54, padR = 20, padT = 28, padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const yMin = Math.min(...groups.map((x) => x.s.min));
  const yMax = Math.max(...groups.map((x) => x.s.max)) || 1;
  const span = Math.max(0.01, yMax - yMin) * 1.12;
  const yPos = (val) => padT + (1 - (val - yMin) / span) * plotH;

  const boxesSvg = groups.map((item, idx) => {
    const cx = padL + ((idx + 0.5) / groups.length) * plotW;
    const bw = 54;
    const yWhiLo = yPos(item.s.whisker_low);
    const yWhiHi = yPos(item.s.whisker_high);
    const yQ1 = yPos(item.s.q1);
    const yQ3 = yPos(item.s.q3);
    const yMed = yPos(item.s.median);
    const yMean = yPos(item.s.mean);
    return `
      <line x1="${cx}" y1="${yWhiHi}" x2="${cx}" y2="${yWhiLo}" stroke="${item.stroke}" stroke-width="1.8"/>
      <line x1="${cx - 14}" y1="${yWhiHi}" x2="${cx + 14}" y2="${yWhiHi}" stroke="${item.stroke}" stroke-width="1.8"/>
      <line x1="${cx - 14}" y1="${yWhiLo}" x2="${cx + 14}" y2="${yWhiLo}" stroke="${item.stroke}" stroke-width="1.8"/>
      <rect x="${cx - bw / 2}" y="${yQ3}" width="${bw}" height="${Math.max(2, yQ1 - yQ3)}" fill="${item.fill}" stroke="${item.stroke}" stroke-width="1.8" rx="3"/>
      <line x1="${cx - bw / 2}" y1="${yMed}" x2="${cx + bw / 2}" y2="${yMed}" stroke="#161616" stroke-width="2.4"/>
      <circle cx="${cx}" cy="${yMean}" r="4" fill="#8e6a00" stroke="#ffffff" stroke-width="1"/>
      <text x="${cx}" y="${h - 10}" fill="#161616" font-size="11" font-weight="600" text-anchor="middle">${escHtml(item.label)}</text>
    `;
  }).join('');

  $('chart-boxplot').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="236" role="img" aria-label="Box Plot 5 số và ngoại lai">
      <text x="${padL}" y="15" fill="#525252" font-size="10.8" font-weight="600">— Đen = Median | ● Cam = Mean | Râu = 1,5×IQR</text>
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#e0e0e0"/>
      ${boxesSvg}
      <text x="${padL - 6}" y="${padT + 10}" fill="#525252" font-size="10.5" text-anchor="end">${yMax.toFixed(1)}${g.unit}</text>
      <text x="${padL - 6}" y="${padT + plotH}" fill="#525252" font-size="10.5" text-anchor="end">${yMin.toFixed(1)}${g.unit}</text>
    </svg>
  `;
}

function renderDescriptiveStatsTable() {
  const g = getBoxStatsGroup();
  const rows = [
    ['Toàn bộ tập dữ liệu', g.obj.all],
    ['Nhóm Đúng hạn (y=0)', g.obj.ontime],
    ['Nhóm Vi phạm SLA (y=1)', g.obj.violate],
  ];
  $('descriptive-stats-tbody').innerHTML = rows.map(([name, s]) => `
    <tr>
      <td><strong>${escHtml(name)}</strong></td>
      <td>${s.n.toLocaleString('vi-VN')}</td>
      <td><strong>${s.mean}</strong></td>
      <td>${s.std}</td>
      <td>${s.skewness}</td>
      <td>${s.min}</td>
      <td>${s.q1}</td>
      <td><strong>${s.median}</strong></td>
      <td>${s.q3}</td>
      <td>${s.max}</td>
      <td><strong>${s.iqr}</strong></td>
      <td>${s.outlier_count} (${s.outlier_pct}%)</td>
    </tr>
  `).join('');
}

function renderReassignmentChart(items) {
  $('chart-reassignment').innerHTML = items.map((r) => `
    <div class="hbar-row">
      <span class="hbar-label">${escHtml(r.label)}</span>
      <div class="hbar-track"><div class="hbar-fill" style="width:${r.rate_pct}%; background:${r.rate_pct >= 55 ? '#da1e28' : '#0f62fe'};"></div></div>
      <span class="hbar-val">Trễ ${r.rate_pct}% (${r.count} ca · Med ${r.median_hours}h)</span>
    </div>
  `).join('');
}

function renderCorrelationChart(corrs) {
  $('chart-correlation').innerHTML = corrs.map((c) => {
    const absPct = Math.min(100, (Math.abs(c.with_sla) / 0.5) * 100).toFixed(1);
    const color = c.with_sla >= 0 ? '#da1e28' : '#198038';
    const sign = c.with_sla >= 0 ? '+' : '';
    return `
      <div class="hbar-row">
        <span class="hbar-label" title="${escHtml(c.label)}">${escHtml(c.label)}</span>
        <div class="hbar-track"><div class="hbar-fill" style="width:${absPct}%; background:${color};"></div></div>
        <span class="hbar-val">r(SLA)=${sign}${c.with_sla} | r(P)=${c.with_prob}</span>
      </div>
    `;
  }).join('');
}

/* --------------------------------------------------------------------------
   5. TAB 4: BẢNG CẢNH BÁO TICKET & MÔ PHỎNG TICKET MỚI
   -------------------------------------------------------------------------- */
async function loadTickets() {
  updateExportLink();
  const params = new URLSearchParams({
    red_thr: state.redThr,
    yellow_thr: state.yellowThr,
    tier: state.tier,
    priority: $('filter-priority').value,
    contact_type: $('filter-contact').value,
    category: $('filter-category').value,
    prob_band: $('filter-band').value,
    search: $('filter-search').value.trim(),
    sort_by: $('filter-sort').value,
    page: state.page,
    limit: 15,
  });

  const res = await fetch(`/api/tickets?${params.toString()}`);
  const data = await res.json();

  $('table-count-info').textContent = `${data.total_rows} ticket khớp bộ lọc`;
  $('page-indicator').textContent = `Trang ${data.page} / ${data.total_pages}`;
  $('btn-prev-page').disabled = data.page <= 1;
  $('btn-next-page').disabled = data.page >= data.total_pages;

  const tbody = $('tickets-tbody');
  state.lastTickets = data.tickets;
  if (data.tickets.length === 0) {
    tbody.innerHTML = '<tr><td colspan="9" class="center muted">Không có ticket nào khớp bộ lọc hiện tại.</td></tr>';
    return;
  }

  tbody.innerHTML = data.tickets.map((t, idx) => {
    const probPct = Math.min(99.9, Math.max(0.1, t.probability * 100)).toFixed(1);
    const barColor = barColorForTier(t.tier);
    const actualBadge = t.sla_violation === 1
      ? '<span class="badge badge-red">Trễ SLA</span>'
      : '<span class="badge badge-green">Đúng hạn</span>';

    const actionOpts = window.DASHBOARD_CONFIG.actions.map((act) =>
      `<option value="${escHtml(act)}" ${act === t.manager_action ? 'selected' : ''}>${escHtml(act)}</option>`
    ).join('');
    const savedClass = t.manager_action !== 'Chưa xử lý' ? 'action-saved' : '';

    return `
      <tr>
        <td>
          <strong>${escHtml(t.number)}</strong>
          <div class="sub-cell">${escHtml(t.location)}</div>
          <button type="button" class="btn-link-sim js-load-ticket" data-idx="${idx}" aria-label="Nạp ${escHtml(t.number)} lên Form mô phỏng">Mô phỏng t=0</button>
        </td>
        <td>${escHtml(t.priority)}</td>
        <td>
          <div>${escHtml(t.category)} · ${escHtml(t.subcategory)}</div>
          <div class="sub-cell">${escHtml(t.u_symptom)}</div>
        </td>
        <td>
          <div>${escHtml(t.contact_type)}</div>
          <div class="sub-cell">Mở lúc ${t.open_hour}:00</div>
        </td>
        <td>
          <div class="prob-bar-wrap">
            <div class="prob-bar"><div class="prob-bar-fill" style="width:${probPct}%; background:${barColor};"></div></div>
            <strong>${probPct}%</strong>
          </div>
        </td>
        <td><span class="badge ${badgeClassForTier(t.tier)}">${tierShortName(t.tier)}</span></td>
        <td>
          <div>${escHtml(t.assignment_group)}</div>
          <div class="sub-cell">Chuyển tuyến: ${t.reassignment_count} lần · ${t.resolution_time_hours}h</div>
        </td>
        <td>${actualBadge}</td>
        <td>
          <select class="action-select ${savedClass}" data-ticket="${escHtml(t.number)}" aria-label="Quyết định quản lý cho ${escHtml(t.number)}">${actionOpts}</select>
        </td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('.js-load-ticket').forEach((btn) => {
    btn.addEventListener('click', () => {
      const ticket = state.lastTickets[parseInt(btn.dataset.idx, 10)];
      if (ticket) loadTicketIntoSimulator(ticket);
    });
  });

  tbody.querySelectorAll('.action-select').forEach((sel) => {
    sel.addEventListener('change', async (e) => {
      const ticketNumber = e.target.dataset.ticket;
      const action = e.target.value;
      const r = await fetch(`/api/tickets/${encodeURIComponent(ticketNumber)}/action`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action }),
      });
      const out = await r.json();
      e.target.classList.toggle('action-saved', action !== 'Chưa xử lý');
      $('kpi-decisions').textContent = out.decisions_logged;
    });
  });
}

function getSimulatorPayload() {
  const hourVal = parseInt($('sim-hour').value, 10);
  const dowVal = parseInt($('sim-dow').value, 10);
  const monthVal = parseInt($('sim-month').value, 10);
  return {
    category: $('sim-category').value,
    subcategory: $('sim-subcategory').value,
    u_symptom: $('sim-symptom').value,
    priority: $('sim-priority').value,
    contact_type: $('sim-contact').value,
    location: $('sim-location').value,
    open_hour: Number.isNaN(hourVal) ? 0 : hourVal,
    open_dayofweek: Number.isNaN(dowVal) ? 0 : dowVal,
    open_month: Number.isNaN(monthVal) ? 3 : monthVal,
    red_thr: state.redThr,
    yellow_thr: state.yellowThr,
  };
}

async function fetchPredict(payload) {
  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return res.json();
}

async function runPrediction(e) {
  if (e) {
    e.preventDefault();
    $('sim-compare-box').hidden = true;
    $('sim-source-note').hidden = true;
  }
  const data = await fetchPredict(getSimulatorPayload());

  $('sim-prob-value').textContent = `${data.probability_pct.toFixed(1)}%`;
  const badge = $('sim-tier-badge');
  badge.className = `badge ${badgeClassForTier(data.tier)}`;
  badge.textContent = data.tier;
  if ($('sim-formula') && data.logit_z !== undefined) {
    $('sim-formula').textContent = `Công thức Slide 5: p = 1/(1+e^-z) | z = β₀ + ∑βⱼXⱼ = ${data.logit_z} (β₀ = ${data.intercept_b0})`;
  }
  $('sim-recommendation').textContent = data.recommendation;

  $('sim-drivers').innerHTML = data.drivers.map((d) => {
    const cls = d.impact >= 0 ? 'driver-pos' : 'driver-neg';
    const sign = d.impact >= 0 ? '+' : '';
    return `
      <div class="driver-item">
        <span>${escHtml(d.feature)}</span>
        <span class="${cls}">${sign}${d.impact.toFixed(2)} (OR=${d.odds_ratio})</span>
      </div>
    `;
  }).join('');
}

async function runInterventionCompare() {
  const beforePayload = getSimulatorPayload();
  const afterPayload = { ...beforePayload };
  const changes = [];
  const topSymptom = window.DASHBOARD_CONFIG.topKnownSymptom || 'Symptom 491';

  if (afterPayload.u_symptom === 'Unknown_Symptom') {
    changes.push(`Triệu chứng: Unknown_Symptom → ${topSymptom}`);
    afterPayload.u_symptom = topSymptom;
  }

  const beforeData = await fetchPredict(beforePayload);
  const afterData = changes.length > 0 ? await fetchPredict(afterPayload) : beforeData;
  const delta = afterData.probability_pct - beforeData.probability_pct;
  const deltaText = `${delta > 0 ? '+' : ''}${delta.toFixed(1)} điểm %`;
  const deltaColor = delta < 0 ? '#198038' : '#525252';

  const box = $('sim-compare-box');
  box.hidden = false;
  box.innerHTML = `
    <div class="sim-compare-head">
      <span>So sánh can thiệp chuẩn hóa t=0</span>
      <span style="color:${deltaColor};">${deltaText}</span>
    </div>
    <div class="sim-compare-row">
      <div>Trước: <strong>${beforeData.probability_pct.toFixed(1)}%</strong> (${escHtml(tierShortName(beforeData.tier))})</div>
      <span>→</span>
      <div>Sau t=0: <strong>${afterData.probability_pct.toFixed(1)}%</strong> (${escHtml(tierShortName(afterData.tier))})</div>
    </div>
    <div class="muted">${changes.length > 0
      ? escHtml(changes.join(' · '))
      : 'Ticket này đã khai báo triệu chứng rõ ngay lúc mở — cần xử lý theo định tuyến Category / khóa chuyển tuyến.'
    }</div>
  `;
}

function loadTicketIntoSimulator(ticket) {
  $('sim-category').value = ticket.category;
  populateSubcategories(ticket.category, ticket.subcategory);
  $('sim-symptom').value = ticket.u_symptom;
  $('sim-priority').value = ticket.priority;
  $('sim-contact').value = ticket.contact_type;
  $('sim-location').value = ticket.location;
  $('sim-hour').value = ticket.open_hour;
  $('sim-dow').value = String(ticket.open_dayofweek);
  $('sim-month').value = ticket.open_month;

  const note = $('sim-source-note');
  note.hidden = false;
  note.textContent = `Đang mô phỏng: ${ticket.number} · Thực tế: ${ticket.sla_violation === 1 ? 'Trễ SLA' : 'Đúng hạn'}`;
  $('sim-compare-box').hidden = true;

  $('simulator-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
  runPrediction();
}

function populateSubcategories(catVal, preferredSub = null) {
  const validSubs = (window.DASHBOARD_CONFIG.categorySubcats && window.DASHBOARD_CONFIG.categorySubcats[catVal]) || [];
  const subEl = $('sim-subcategory');
  if (validSubs.length === 0) return;
  const targetSub = preferredSub && validSubs.includes(preferredSub) ? preferredSub : validSubs[0];
  subEl.innerHTML = validSubs
    .map((s) => `<option value="${escHtml(s)}" ${s === targetSub ? 'selected' : ''}>${escHtml(s)}</option>`)
    .join('');
}

function applyPreset(kind) {
  if (kind === 'high') {
    // Mẫu thật từ tập dữ liệu (INC0000820): 3 - Moderate nhưng xác suất trễ ~87.9%
    $('sim-category').value = 'Category 34';
    populateSubcategories('Category 34', 'Subcategory 112');
    $('sim-symptom').value = 'Symptom 134';
    $('sim-priority').value = '3 - Moderate';
    $('sim-contact').value = 'Phone';
    $('sim-location').value = 'Location 161';
    $('sim-hour').value = 15;
    $('sim-dow').value = '1';
    $('sim-month').value = 3;
  } else {
    // Mẫu thật từ tập dữ liệu (INC0014595): 3 - Moderate nhưng xác suất trễ ~8.0%
    $('sim-category').value = 'Category 32';
    populateSubcategories('Category 32', 'Subcategory 9');
    $('sim-symptom').value = 'Symptom 105';
    $('sim-priority').value = '3 - Moderate';
    $('sim-contact').value = 'Phone';
    $('sim-location').value = 'Location 143';
    $('sim-hour').value = 8;
    $('sim-dow').value = '0';
    $('sim-month').value = 4;
  }
  const note = $('sim-source-note');
  note.hidden = false;
  note.textContent = kind === 'high' ? 'Mẫu thật: INC0000820 (Moderate)' : 'Mẫu thật: INC0014595 (Moderate)';
  $('sim-compare-box').hidden = true;
  runPrediction();
}

/* --------------------------------------------------------------------------
   6. TAB 5: KIỂM CHỨNG THUẬT TOÁN, BIẾN ĐẦU VÀO & SHOW DỮ LIỆU GỐC
   -------------------------------------------------------------------------- */
async function loadVerification() {
  const res = await fetch('/api/verification');
  const d = await res.json();
  state.verificationLoaded = true;

  const mp = d.model_proof;
  const ts = mp.time_split || {};
  $('verify-model-proof').innerHTML = `
    <div class="verify-row"><strong>Bài toán:</strong> ${escHtml(d.problem_definition.type)}</div>
    <div class="verify-row"><strong>Phạm vi tác nghiệp:</strong> ${escHtml(d.problem_definition.decision_scope || '')}</div>
    <div class="verify-row"><strong>Định nghĩa Vi phạm SLA:</strong> ${escHtml(d.problem_definition.target_definition)}</div>
    <div class="verify-row"><strong>Công thức (Slide 5):</strong> <code>pᵢ = P(Yᵢ=1 | Xᵢ) = 1 / (1 + e^-(β₀ + ∑ βⱼXᵢⱼ))</code> · β₀ = <strong>${mp.intercept_beta0}</strong></div>
    <div class="verify-row"><strong>Cấu hình Pipeline chạy thực:</strong> <code>${escHtml(mp.algorithm)}</code> · solver=<code>${escHtml(mp.solver)}</code> · C=${mp.penalty_l2_C} · max_iter=${mp.max_iter} · OHE min_frequency=${mp.ohe_min_frequency} (${mp.total_encoded_features} chiều)</div>
    <div class="verify-row"><strong>Chia ngẫu nhiên 80/20:</strong> ${escHtml(mp.split)}</div>
    <div class="verify-row"><strong>Kiểm chứng thời gian (Out-of-time):</strong> Mẫu gốc &lt; 01/05/2016 (Train 80% = ${ts.train_n} ca) → Dữ liệu mới ≥ 01/05/2016 (${ts.test_n} ca): ROC-AUC = <strong>${ts.roc_auc}</strong> · Dự đoán TB <strong>${ts.pred_mean_pct}%</strong> vs Thực tế <strong>${ts.actual_mean_pct}%</strong> · Chỉnh ngưỡng 0.25 đạt Recall <strong>${(ts.rec_25 * 100).toFixed(1)}%</strong> (F1=${ts.f1_25})</div>
  `;

  const dg = d.data_governance;
  $('verify-data-gov').innerHTML = `
    <div class="verify-row"><strong>Nguồn dữ liệu:</strong> ${escHtml(dg.source)}</div>
    <div class="verify-row"><strong>Quy mô dữ liệu:</strong> Gốc <code>${escHtml(dg.raw_shape)}</code> → Sạch <code>${escHtml(dg.clean_shape)}</code> → Mô hình (Slide 4) <code>${escHtml(dg.model_shape || '')}</code></div>
    <div class="verify-row"><strong>Kiểm tra Survivorship Bias:</strong> ${escHtml(dg.survivorship_check)}</div>
    <div class="verify-row"><strong>Chống rò rỉ (Anti-Leakage):</strong> ${escHtml(dg.leakage_check)}</div>
    <div class="verify-row"><strong>Giới hạn khách quan:</strong> ${escHtml(dg.scope_limit)}</div>
  `;

  $('model-comparison-tbody').innerHTML = d.model_comparison.map((m) => `
    <tr class="${m.is_selected ? 'row-selected' : ''}">
      <td>${escHtml(m.model_name)}</td>
      <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
      <td>${m.acc_50.toFixed(4)}</td>
      <td>${m.f1_50.toFixed(4)}</td>
      <td>${m.rec_35.toFixed(4)}</td>
      <td>${m.f1_35.toFixed(4)}</td>
      <td>${m.fit_time_s}s</td>
      <td>${escHtml(m.note)}</td>
    </tr>
  `).join('');

  $('feature-rationale-list').innerHTML = d.feature_rationale.map((item) => `
    <div class="rationale-card">
      <strong>${escHtml(item.feature)}</strong>
      <span>${escHtml(item.role)}</span>
    </div>
  `).join('');

  const tsVal = d.two_step_validation;
  if (tsVal && $('two-step-tbody')) {
    const s1 = tsVal.stage1_dataset || {};
    const s2 = tsVal.stage2_dataset || {};
    if ($('two-step-subtitle')) {
      $('two-step-subtitle').textContent = `Giai đoạn 1: ${s1.period} (${s1.total_n} ca, trễ ${s1.delayed_rate_pct}%) → Giai đoạn 2: ${s2.period} (${s2.total_n} ca, trễ ${s2.delayed_rate_pct}%)`;
    }
    $('two-step-tbody').innerHTML = Object.entries(tsVal.models || {}).map(([key, m]) => {
      const i20 = m.internal_test_20pct;
      const fut = m.future_new_data;
      const t25 = fut.threshold_0_25 || {};
      const isLr = key === 'logistic_regression';
      return `
        <tr class="${isLr ? 'row-selected' : ''}">
          <td><strong>${escHtml(m.label)}</strong></td>
          <td>${m.cv_5fold_roc_auc_mean.toFixed(4)} ± ${m.cv_5fold_roc_auc_std.toFixed(4)}</td>
          <td><strong>${i20.roc_auc.toFixed(4)}</strong> / ${i20.pr_auc.toFixed(4)}</td>
          <td><strong>${fut.roc_auc.toFixed(4)}</strong> / ${fut.pr_auc.toFixed(4)}</td>
          <td>${(fut.mean_predicted_prob * 100).toFixed(1)}% vs ${(fut.delayed_ratio * 100).toFixed(1)}%</td>
          <td>Rec ${(t25.recall * 100).toFixed(1)}% · F1 ${t25.f1.toFixed(4)} · Cờ ${t25.flagged_pct}%</td>
        </tr>
      `;
    }).join('');
  }
}

async function loadDataPreview() {
  const search = $('preview-search').value.trim();
  const params = new URLSearchParams({ source: state.dataSource, search, limit: 12 });
  const res = await fetch(`/api/data-preview?${params.toString()}`);
  const data = await res.json();

  $('preview-shape-info').textContent = `Đang xem file ${data.file_name} (${data.shape_label}) — Nguồn công khai UCI hợp lệ, hiển thị trực tiếp ${data.rows.length} dòng.`;
  if (data.rows.length === 0) {
    $('preview-thead').innerHTML = '';
    $('preview-tbody').innerHTML = '<tr><td class="center muted">Không tìm thấy dòng nào khớp từ khóa.</td></tr>';
    return;
  }

  $('preview-thead').innerHTML = `<tr>${data.columns.map((c) => `<th>${escHtml(c)}</th>`).join('')}</tr>`;
  $('preview-tbody').innerHTML = data.rows.map((r) =>
    `<tr>${data.columns.map((c) => `<td>${escHtml(r[c])}</td>`).join('')}</tr>`
  ).join('');
}

/* --------------------------------------------------------------------------
   7. GẮN SỰ KIỆN KHI TRANG TẢI XONG
   -------------------------------------------------------------------------- */
document.addEventListener('DOMContentLoaded', () => {
  // Navigation tabs & Show-all toggle (gom ca phim mui ten trai/phai cho a11y)
  const tabBtns = Array.from(document.querySelectorAll('.tab-btn'));
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener('click', () => {
      state.showAll = false;
      document.body.classList.remove('show-all-tabs');
      $('btn-show-all').classList.remove('active-pill');
      $('btn-show-all').textContent = 'Hiện tất cả';
      switchTab(btn.dataset.tab);
    });
    btn.addEventListener('keydown', (e) => {
      if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      let nextIdx = idx;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabBtns.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabBtns.length) % tabBtns.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabBtns.length - 1;
      tabBtns[nextIdx].focus();
      tabBtns[nextIdx].click();
    });
  });

  document.querySelectorAll('.js-jump').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab, btn.dataset.target));
  });

  $('btn-show-all').addEventListener('click', () => {
    state.showAll = !state.showAll;
    document.body.classList.toggle('show-all-tabs', state.showAll);
    $('btn-show-all').classList.toggle('active-pill', state.showAll);
    $('btn-show-all').textContent = state.showAll ? 'Thu gọn theo Tab' : 'Hiện tất cả';
    if (state.showAll) {
      loadScenarios();
      loadDescriptive();
      if (!state.verificationLoaded) {
        loadVerification();
        loadDataPreview();
      }
    }
  });

  // Threshold sliders
  const onThresholdMove = (src) => {
    syncThresholdInputs(src);
    state.page = 1;
    loadOverview();
    loadTickets();
    runPrediction();
    if (!$('sim-compare-box').hidden) runInterventionCompare();
    if (state.activeTab === 'scenarios' || state.showAll) loadScenarios();
  };
  $('yellow-thr').addEventListener('input', () => onThresholdMove('yellow'));
  $('red-thr').addEventListener('input', () => onThresholdMove('red'));

  $('btn-reset-thr').addEventListener('click', () => {
    $('yellow-thr').value = window.DASHBOARD_CONFIG.defaultYellowThr;
    $('red-thr').value = window.DASHBOARD_CONFIG.defaultRedThr;
    state.tier = 'ALL';
    $('filter-tier').value = 'ALL';
    onThresholdMove('red');
  });

  // What-If Scenario controls (two-way sync number <-> range)
  const syncPair = (numId, rangeId) => {
    $(rangeId).addEventListener('input', () => { $(numId).value = $(rangeId).value; loadScenarios(); });
    $(numId).addEventListener('change', () => { $(rangeId).value = $(numId).value; loadScenarios(); });
  };
  syncPair('input-capacity', 'range-capacity');
  syncPair('input-budget', 'range-budget');
  syncPair('input-effect', 'range-effect');

  document.querySelectorAll('.js-cap-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('input-capacity').value = btn.dataset.cap;
      $('range-capacity').value = btn.dataset.cap;
      $('input-budget').value = btn.dataset.bud;
      $('range-budget').value = btn.dataset.bud;
      $('input-effect').value = btn.dataset.eff;
      $('range-effect').value = btn.dataset.eff;
      loadScenarios();
    });
  });

  $('chosen-scenario-note').addEventListener('input', () => {
    $('chosen-scenario-note').dataset.dirty = '1';
  });
  $('btn-save-scenario-decision').addEventListener('click', saveScenarioDecision);

  // Descriptive controls
  document.querySelectorAll('.js-bin-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.js-bin-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.binWidth = parseFloat(btn.dataset.bin);
      loadDescriptive();
    });
  });

  document.querySelectorAll('.js-box-mode').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.js-box-mode').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.boxMode = btn.dataset.mode;
      renderBoxPlotChart();
      renderDescriptiveStatsTable();
    });
  });

  // Operations filters & simulator
  ['filter-tier', 'filter-priority', 'filter-contact', 'filter-category', 'filter-band', 'filter-sort'].forEach((id) => {
    $(id).addEventListener('change', () => {
      if (id === 'filter-tier') state.tier = $('filter-tier').value;
      state.page = 1;
      loadOverview();
      loadTickets();
    });
  });

  let searchTimer = null;
  $('filter-search').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { state.page = 1; loadTickets(); }, 250);
  });

  $('btn-prev-page').addEventListener('click', () => {
    if (state.page > 1) { state.page -= 1; loadTickets(); }
  });
  $('btn-next-page').addEventListener('click', () => { state.page += 1; loadTickets(); });

  $('sim-category').addEventListener('change', () => {
    populateSubcategories($('sim-category').value);
    $('sim-compare-box').hidden = true;
    runPrediction();
  });
  $('predict-form').addEventListener('submit', runPrediction);
  $('btn-sim-intervene').addEventListener('click', runInterventionCompare);
  $('btn-preset-high').addEventListener('click', () => applyPreset('high'));
  $('btn-preset-safe').addEventListener('click', () => applyPreset('safe'));

  // Data preview controls
  document.querySelectorAll('.js-data-source').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.js-data-source').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.dataSource = btn.dataset.source;
      loadDataPreview();
    });
  });
  $('btn-preview-load').addEventListener('click', loadDataPreview);
  $('preview-search').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); loadDataPreview(); }
  });

  // Initial load
  populateSubcategories($('sim-category').value, $('sim-subcategory').value);
  syncThresholdInputs('red');
  loadCharts();
  loadOverview();
  loadTickets();
  runPrediction();
});
