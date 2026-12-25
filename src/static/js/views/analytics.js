import { apiFetch, escapeHtml, fmtSec, renderSafeMarkdown, showToast } from '../api.js';
import { confirmDialog, openAuditDiagnosisDialog, openFormDialog } from '../dialogs.js';

export async function loadAnalytics() {
  try {
    const [anaRes, bcRes] = await Promise.all([
      apiFetch('/api/staff/analytics?days=7'),
      apiFetch('/api/staff/eval/badcases'),
    ]);
    const data = await anaRes.json();
    const bcData = await bcRes.json();
    const a = data.analytics || {};
    const s = a.sessions || {};
    const lat = a.latency || {};
    const msgs = a.messages || {};
    const bks = a.bookings || {};
    const eq = data.embed_quota || {};

    document.getElementById('analyticsKpiGrid').innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">AI 独立解决率</div>
        <div class="kpi-value" style="color: var(--brand-text);">${escapeHtml(s.ai_resolved_rate ?? 0)}%</div>
        <div class="kpi-sub">独立解决 ${s.ai_resolved_sessions || 0} / 总会话 ${s.total || 0}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">当前转人工占比</div>
        <div class="kpi-value" style="color: var(--danger);">${escapeHtml(s.handoff_rate ?? 0)}%</div>
        <div class="kpi-sub">人工接管 ${s.human_handoff || 0} ｜ 待审批 ${s.waiting_approval || 0}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">AI 响应延迟 P50 / P95</div>
        <div class="kpi-value" style="font-size: 20px;">${fmtSec(lat.p50_ms)} / ${fmtSec(lat.p95_ms)}</div>
        <div class="kpi-sub">平均 ${fmtSec(lat.avg_ms)}（样本 ${lat.samples || 0}）</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">累计对话消息</div>
        <div class="kpi-value">${escapeHtml(msgs.total || 0)}</div>
        <div class="kpi-sub">买家 ${msgs.buyer || 0} · AI ${msgs.ai || 0} · 人工 ${msgs.human_staff || 0}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">上门预约工单</div>
        <div class="kpi-value" style="color: var(--info);">${escapeHtml((bks.DRAFT || 0) + (bks.CONFIRMED || 0))}</div>
        <div class="kpi-sub">待确认 ${bks.DRAFT || 0} ｜ 已排期 ${bks.CONFIRMED || 0} ｜ 完成 ${bks.COMPLETED || 0}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">${eq.enabled && (eq.unlimited || eq.quota_guarded === false) ? '本地向量嵌入引擎' : '云端嵌入额度'}</div>
        <div class="kpi-value" style="font-size: 20px; color: ${eq.circuit_open ? 'var(--warn)' : 'var(--brand-text)'};">${
          !eq.enabled
            ? 'BM25'
            : eq.unlimited || eq.quota_guarded === false
              ? eq.circuit_open ? '降级 BM25' : '无限额度'
              : `${eq.calls_used}/${eq.calls_limit}`
        }</div>
        <div class="kpi-sub">${
          !eq.enabled
            ? '纯 BM25 本地词法'
            : eq.unlimited || eq.quota_guarded === false
              ? `${escapeHtml(eq.model || 'Local ONNX')}（零云端费用）`
              : `今日字符 ${eq.chars_used}/${eq.chars_limit}`
        }</div>
      </div>
    `;

    const series = a.daily_usage_series || [];
    const maxTok = Math.max(1, ...series.map((x) => Number(x.total_tokens) || 0));
    document.getElementById('analyticsTokenChart').innerHTML = series.length
      ? series
          .map((x) => {
            const pct = Math.min(100, Math.round(((Number(x.total_tokens) || 0) / maxTok) * 100));
            return `
              <div class="bar-row">
                <span class="bar-label">${escapeHtml(x.day)}</span>
                <div class="bar-track"><div class="bar-fill" style="width: ${pct}%;"></div></div>
                <span class="bar-val">${Number(x.total_tokens || 0).toLocaleString()} tok</span>
              </div>
            `;
          })
          .join('')
      : '<div class="empty-state">暂无每日 Token 记录</div>';

    const tools = a.tools_top || [];
    const maxCalls = Math.max(1, ...tools.map((t) => Number(t.calls) || 0));
    document.getElementById('analyticsToolsChart').innerHTML = tools.length
      ? tools
          .map((t) => {
            const pct = Math.min(100, Math.round(((Number(t.calls) || 0) / maxCalls) * 100));
            return `
              <div class="bar-row">
                <span class="bar-label" title="${escapeHtml(t.tool)}">${escapeHtml(t.tool)}</span>
                <div class="bar-track"><div class="bar-fill purple" style="width: ${pct}%;"></div></div>
                <span class="bar-val">${t.calls}次 · ${fmtSec(t.avg_ms)}</span>
              </div>
            `;
          })
          .join('')
      : '<div class="empty-state">暂无工具调用统计</div>';

    const nt = data.notify || {};
    const fa = nt.feishu_app || {};
    const feishuBadge = fa.enabled
      ? fa.bound
        ? `<span class="badge ok"><span class="status-dot"></span>已绑定「${escapeHtml(fa.bot_name || '飞书应用')}」· ${fa.ws_connected ? '长连接在线' : '长连接断开'}</span>`
        : `<span class="badge warn"><span class="status-dot"></span>已接入待绑定 · ${fa.ws_connected ? '在线' : '断开'}</span>`
      : '<span class="badge">未配置 FEISHU_APP_ID</span>';

    document.getElementById('notifyStatusBox').innerHTML = `
      <div class="sub-card">
        <div class="row-between"><span>本机 macOS 强提醒</span><span class="badge ${nt.local_os_notify ? 'ok' : ''}">${nt.local_os_notify ? '已启用' : '关闭'}</span></div>
        <div class="row-between"><span>飞书自研应用</span>${feishuBadge}</div>
        <div class="row-between"><span>群 Webhook 通道</span><span class="badge ${nt.webhook_configured ? 'ok' : ''}">${nt.webhook_configured ? `${escapeHtml(nt.webhook_channel)} · ${escapeHtml(nt.webhook_host)}` : '未配置'}</span></div>
      </div>
    `;

    const ef = data.eval_flywheel || {};
    const le = ef.latest_offline_eval;
    document.getElementById('evalBaselineTag').textContent = le
      ? `基准 ${le.passed_cases}/${le.total_cases} (${le.pass_rate_pct}%)`
      : '尚未运行离线基准';

    const bcs = bcData.badcases || [];
    document.getElementById('badcaseList').innerHTML = bcs.length
      ? bcs
          .map((c) => `
            <div class="sub-card">
              <div class="row-between">
                <strong style="min-width: 0; flex: 1;">${escapeHtml(c.id)}：${escapeHtml(c.input)}</strong>
                <button type="button" class="btn btn-xs btn-danger" data-del-badcase="${escapeHtml(c.id)}">删除</button>
              </div>
              <div class="hint">${escapeHtml(c.note || '无备注')} · ${escapeHtml(c.created_at || '')}</div>
            </div>
          `)
          .join('')
      : '<div class="empty-state">暂无从线上沉淀的 Badcase 用例</div>';

    await loadMutedAlerts();
  } catch (err) {
    showToast('加载运营数据看板失败：' + err.message, 'error');
  }
}

let currentAlertPolicy = null;

async function loadAlertPolicy() {
  const box = document.getElementById('alertPolicySummary');
  if (!box) return;
  try {
    const res = await apiFetch('/api/staff/ops/alert-policy');
    const data = await res.json();
    const p = data.policy || {};
    currentAlertPolicy = p;
    const quiet = p.quiet_hours_start && p.quiet_hours_end ? `${p.quiet_hours_start}–${p.quiet_hours_end}` : '未开启';
    box.textContent =
      `巡检推送：${p.patrol_notify_enabled ? '开' : '关'} ｜ ` +
      `冷却：${p.patrol_cooldown_hours ?? 6}h ｜ ` +
      `仅推紧急：${p.urgent_only ? '是' : '否'} ｜ ` +
      `每日早报：${p.daily_brief_enabled ? '开' : '关'} ｜ ` +
      `免打扰：${quiet}`;
  } catch (err) {
    box.textContent = `策略加载失败：${err.message}`;
  }
}

async function loadMutedAlerts() {
  const box = document.getElementById('mutedAlertsList');
  if (!box) return;
  try {
    const res = await apiFetch('/api/staff/ops/muted-alerts');
    const data = await res.json();
    const items = data.muted || [];
    if (!items.length) {
      box.innerHTML = '<div class="hint">当前没有已静默的商品预警。</div>';
      return;
    }
    box.innerHTML = items
      .map((m) => `
        <div class="sub-card">
          <div class="row-between">
            <div>
              <strong class="mono">${escapeHtml(m.product_id)}</strong>
              <span class="hint"> · ${escapeHtml(m.reason || '已静默')} (${escapeHtml(m.muted_at || '')})</span>
            </div>
            <button type="button" class="btn btn-xs btn-primary" data-unmute="${escapeHtml(m.product_id)}">恢复预警</button>
          </div>
        </div>
      `)
      .join('');
  } catch {}
}

async function runBiPatrol() {
  const box = document.getElementById('biPatrolOutput');
  if (!box) return;
  box.innerHTML = '<div class="hint">正在执行履约、低库存与审核失败巡检...</div>';
  try {
    const res = await apiFetch('/api/staff/ops/patrol', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ notify: false }),
    });
    const d = await res.json();
    const overdue = d.overdue_orders || [];
    const lowStock = d.low_stock_items || [];
    const auditFailed = d.audit_failed_products || [];

    box.innerHTML = `
      <div class="sub-card">
        <div class="row-between"><strong>超时未发货订单</strong><span class="badge ${overdue.length ? 'danger' : 'ok'}">${d.overdue_orders_count || 0}</span></div>
        ${overdue.length
          ? overdue.map((o) => `<div class="hint mono">${escapeHtml(o.order_id)} · 等待 ${o.age_hours}h · ¥${o.order_price_yuan}</div>`).join('')
          : '<div class="hint">暂无超时未发货订单</div>'}
      </div>
      <div class="sub-card">
        <div class="row-between"><strong>低库存预警 (≤${d.low_stock_threshold ?? 5})</strong><span class="badge ${lowStock.length ? 'warn' : 'ok'}">${d.low_stock_count || 0}</span></div>
        ${lowStock.length
          ? lowStock.map((p) => `<div class="row-between"><span class="hint">${escapeHtml(p.name)} (<code>${escapeHtml(p.product_id)}</code>)</span><button type="button" class="btn btn-xs" data-patrol-mute="${escapeHtml(p.product_id)}">静音</button></div>`).join('')
          : '<div class="hint">库存健康</div>'}
      </div>
      <div class="sub-card">
        <div class="row-between"><strong>审核失败商品</strong><span class="badge ${auditFailed.length ? 'danger' : 'ok'}">${d.audit_failed_count || 0}</span></div>
        ${auditFailed.length
          ? auditFailed.map((p) => `
            <div class="row-between">
              <span class="hint">${escapeHtml(p.name)} (<code>${escapeHtml(p.product_id)}</code>)</span>
              <div class="row">
                <button type="button" class="btn btn-xs btn-warn" data-patrol-diag="${escapeHtml(p.product_id)}">诊断</button>
                <button type="button" class="btn btn-xs" data-patrol-mute="${escapeHtml(p.product_id)}">静音</button>
              </div>
            </div>`).join('')
          : '<div class="hint">无审核失败草稿</div>'}
      </div>
    `;
    await loadMutedAlerts();
  } catch (err) {
    box.innerHTML = `<div class="empty-state" style="color: var(--danger);">巡检失败：${escapeHtml(err.message)}</div>`;
  }
}

export function initAnalyticsView() {
  document.getElementById('refreshAnalyticsBtn')?.addEventListener('click', loadAnalytics);

  document.getElementById('biSubTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-bitab]');
    if (!btn) return;
    const key = btn.dataset.bitab;
    document.querySelectorAll('#biSubTabs .seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    ['brief', 'diagnosis', 'patrol', 'sql'].forEach((k) => {
      const el = document.getElementById(`bitab-${k}`);
      if (el) el.hidden = k !== key;
    });
    if (key === 'patrol') {
      loadAlertPolicy();
      loadMutedAlerts();
    }
  });

  document.getElementById('loadBiBriefBtn')?.addEventListener('click', async () => {
    const box = document.getElementById('biBriefOutput');
    box.innerHTML = '<div class="hint">正在生成今日经营简报...</div>';
    try {
      const res = await apiFetch('/api/staff/bi/brief');
      const data = await res.json();
      box.innerHTML = renderSafeMarkdown(data.brief_markdown || JSON.stringify(data, null, 2));
    } catch (err) {
      box.innerHTML = `<div style="color: var(--danger);">生成失败：${escapeHtml(err.message)}</div>`;
    }
  });

  document.getElementById('loadBiDiagnosisBtn')?.addEventListener('click', async () => {
    const box = document.getElementById('biDiagnosisOutput');
    box.innerHTML = '<div class="hint">正在执行店铺健康诊断...</div>';
    try {
      const res = await apiFetch('/api/staff/bi/diagnosis');
      const data = await res.json();
      const findings = data.findings || [];
      box.innerHTML = `<div class="sub-card"><strong>${escapeHtml(data.summary || '诊断完成')}</strong></div>` +
        (findings.length
          ? findings.map((f) => {
              const sev = String(f.severity || '').toUpperCase();
              const cls = sev === 'HIGH' || sev === 'CRITICAL' ? 'danger' : sev === 'WARN' || sev === 'MEDIUM' ? 'warn' : 'info';
              return `
                <div class="sub-card">
                  <div class="row-between">
                    <strong>${escapeHtml(f.title)} (${escapeHtml(f.product_id || '-')})</strong>
                    <span class="badge ${cls}">${escapeHtml(f.severity || 'INFO')}</span>
                  </div>
                  <div class="hint">${escapeHtml(f.metric || '')}</div>
                  <div style="color: var(--brand-text);">建议：${escapeHtml(f.proposal || '')}</div>
                </div>
              `;
            }).join('')
          : '<div class="empty-state">当前全店指标健康，无异常发现。</div>');
    } catch (err) {
      box.innerHTML = `<div class="empty-state" style="color: var(--danger);">诊断失败：${escapeHtml(err.message)}</div>`;
    }
  });

  document.getElementById('runBiPatrolBtn')?.addEventListener('click', runBiPatrol);

  document.getElementById('editAlertPolicyBtn')?.addEventListener('click', async () => {
    if (!currentAlertPolicy) await loadAlertPolicy();
    const p = currentAlertPolicy || {};
    const val = await openFormDialog({
      title: '编辑后台告警硬策略',
      fields: [
        { name: 'patrol_cooldown_hours', label: '巡检告警冷却小时数 (1-168)', value: String(p.patrol_cooldown_hours ?? 24), required: true },
        { name: 'urgent_only', label: '仅推紧急履约预警 (true/false)', value: String(Boolean(p.urgent_only)), presets: ['true', 'false'] },
        { name: 'patrol_notify_enabled', label: '巡检主动推送 (true/false)', value: String(p.patrol_notify_enabled !== false), presets: ['true', 'false'] },
        { name: 'daily_brief_enabled', label: '每日经营早报 (true/false)', value: String(p.daily_brief_enabled !== false), presets: ['true', 'false'] },
        { name: 'quiet_hours_start', label: '免打扰开始 (HH:MM，留空关闭)', value: String(p.quiet_hours_start || '') },
        { name: 'quiet_hours_end', label: '免打扰结束 (HH:MM，留空关闭)', value: String(p.quiet_hours_end || '') },
      ],
    });
    if (!val) return;
    const toBool = (s) => String(s || '').trim().toLowerCase() === 'true';
    try {
      await apiFetch('/api/staff/ops/alert-policy', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patrol_cooldown_hours: Number(val.patrol_cooldown_hours),
          urgent_only: toBool(val.urgent_only),
          patrol_notify_enabled: toBool(val.patrol_notify_enabled),
          daily_brief_enabled: toBool(val.daily_brief_enabled),
          quiet_hours_start: val.quiet_hours_start.trim(),
          quiet_hours_end: val.quiet_hours_end.trim(),
        }),
      });
      showToast('后台告警硬策略已更新并立即生效', 'success');
      await loadAlertPolicy();
    } catch (err) {
      showToast('更新告警策略失败：' + err.message, 'error');
    }
  });

  document.getElementById('addMutedAlertBtn')?.addEventListener('click', async () => {
    const val = await openFormDialog({
      title: '手动静默巡检预警商品',
      fields: [
        { name: 'product_id', label: '商品 ID', required: true },
        { name: 'reason', label: '静默原因', value: '手动静默', presets: ['测试草稿暂不处理', '等待资质办理中'] },
      ],
    });
    if (!val) return;
    try {
      await apiFetch('/api/staff/ops/muted-alerts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ product_id: val.product_id.trim(), reason: val.reason.trim() }),
      });
      showToast('已添加巡检静音', 'success');
      await loadMutedAlerts();
    } catch (err) {
      showToast('静音失败：' + err.message, 'error');
    }
  });

  document.getElementById('biPatrolOutput')?.addEventListener('click', async (e) => {
    const diagBtn = e.target.closest('[data-patrol-diag]');
    if (diagBtn) return openAuditDiagnosisDialog(diagBtn.dataset.patrolDiag, runBiPatrol);

    const muteBtn = e.target.closest('[data-patrol-mute]');
    if (muteBtn) {
      const pid = muteBtn.dataset.patrolMute;
      try {
        await apiFetch('/api/staff/ops/muted-alerts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ product_id: pid, reason: '看板巡检一键静音' }),
        });
        showToast(`已静音商品 ${pid}`, 'success');
        await runBiPatrol();
      } catch (err) {
        showToast('静音失败：' + err.message, 'error');
      }
    }
  });

  document.getElementById('mutedAlertsList')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-unmute]');
    if (!btn) return;
    const pid = btn.dataset.unmute;
    try {
      await apiFetch(`/api/staff/ops/muted-alerts/${encodeURIComponent(pid)}`, { method: 'DELETE' });
      showToast(`已恢复商品 ${pid} 巡检预警`, 'success');
      await loadMutedAlerts();
    } catch (err) {
      showToast('恢复失败：' + err.message, 'error');
    }
  });

  document.querySelectorAll('.bi-sql-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      const inp = document.getElementById('biSqlInput');
      if (inp) inp.value = btn.dataset.sql || '';
    });
  });

  const runSql = async () => {
    const sql = document.getElementById('biSqlInput').value.trim();
    const out = document.getElementById('biSqlResult');
    if (!sql || !out) return;
    out.innerHTML = '<div class="hint">正在执行只读 SQL...</div>';
    try {
      const res = await apiFetch('/api/staff/bi/sql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sql }),
      });
      const data = await res.json();
      const cols = data.columns || [];
      const rows = data.rows || [];
      if (!cols.length) {
        out.innerHTML = '<div class="empty-state">查询完成，无返回列。</div>';
        return;
      }
      out.innerHTML = `
        <div class="table-wrap" role="region" aria-label="BI SQL 结果" tabindex="0">
          <table class="data-table">
            <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join('')}</tr></thead>
            <tbody>
              ${rows.length
                ? rows.map((r) => `<tr>${cols.map((c) => `<td class="mono">${escapeHtml(r[c] ?? '')}</td>`).join('')}</tr>`).join('')
                : `<tr><td colspan="${cols.length}" class="hint">0 条记录</td></tr>`}
            </tbody>
          </table>
        </div>
      `;
    } catch (err) {
      out.innerHTML = `<div class="empty-state" style="color: var(--danger);">SQL 执行失败：${escapeHtml(err.message)}</div>`;
    }
  };

  document.getElementById('runBiSqlBtn')?.addEventListener('click', runSql);
  document.getElementById('biSqlInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) runSql();
  });

  document.getElementById('notifyTestBtn')?.addEventListener('click', async () => {
    const btn = document.getElementById('notifyTestBtn');
    btn.disabled = true;
    try {
      const res = await apiFetch('/api/staff/notify/test', { method: 'POST' });
      const data = await res.json();
      const parts = [];
      if (data.local_os_sent) parts.push('macOS 提示音已触发');
      if (data.feishu_app_configured) parts.push(data.feishu_app_ok ? '飞书卡片发送成功' : `飞书发送失败: ${data.feishu_app_error || ''}`);
      if (data.webhook_configured) parts.push(data.webhook_ok ? `Webhook(${data.webhook_channel}) 成功` : 'Webhook 失败');
      showToast(parts.join(' ｜ ') || '测试提醒完成', 'success');
      await loadAnalytics();
    } catch (err) {
      showToast('测试提醒失败：' + err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById('badcaseList')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-del-badcase]');
    if (!btn) return;
    const cid = btn.dataset.delBadcase;
    const ok = await confirmDialog({ title: '删除沉淀用例', message: `确定删除沉淀用例「${cid}」吗？` });
    if (!ok) return;
    try {
      await apiFetch(`/api/staff/eval/badcases/${encodeURIComponent(cid)}`, { method: 'DELETE' });
      showToast('已删除评测用例', 'success');
      await loadAnalytics();
    } catch (err) {
      showToast('删除评测用例失败：' + err.message, 'error');
    }
  });
}
