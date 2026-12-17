import {
  apiFetch,
  BASE_TITLE,
  escapeHtml,
  isSoundEnabled,
  playApprovalTone,
  playHandoffTone,
  renderSig,
  safeStateClass,
  sendDesktopNotify,
  showToast,
  stateLabel,
} from '../api.js';
import { copyTextOrOpenModal, openFormDialog } from '../dialogs.js';
import { bindMessageContainerActions, renderMessages, resetSessionFlow } from './messages.js';

let selectedStaffBuyer = 'buyer_demo_001';
let sessionFilter = 'all';
let sessionQuery = '';
let sessionsById = {};
let bookingsById = {};
let lastAlertSignature = '';
let lastPendingApprovalIds = '';
let acknowledgedAlertSig = '';
let repeatReminderTimer = null;
let firstAlertBuyerId = '';
let latestSessionsData = null;

export function getSelectedStaffBuyer() {
  return selectedStaffBuyer;
}

export function setSelectedStaffBuyer(buyerId) {
  if (buyerId) selectedStaffBuyer = buyerId;
}

export function acknowledgeCurrentAlert() {
  acknowledgedAlertSig = lastAlertSignature || 'ack';
  if (repeatReminderTimer) {
    clearTimeout(repeatReminderTimer);
    repeatReminderTimer = null;
  }
}

export function jumpToFirstAlert(switchViewFn) {
  acknowledgeCurrentAlert();
  if (firstAlertBuyerId) selectedStaffBuyer = firstAlertBuyerId;
  if (switchViewFn) switchViewFn('staff');
  loadStaffOverview(true);
}

function bookingStatusLabel(st) {
  if (st === 'DRAFT') return '待确认报价';
  if (st === 'CONFIRMED') return '已确认排期';
  if (st === 'COMPLETED') return '已完成';
  if (st === 'CANCELLED') return '已取消';
  return st;
}

function renderSessionList(sessions, force = false) {
  const listEl = document.getElementById('sessionList');
  if (!listEl) return;

  const filtered = (sessions || []).filter((s) => {
    if (sessionFilter === 'attention' && s.state === 'AI_ACTIVE' && !(s.unread_count > 0)) return false;
    if (sessionFilter === 'ai' && s.state !== 'AI_ACTIVE') return false;
    if (sessionQuery) {
      const hay = `${s.remark || ''} ${s.buyer_id || ''} ${s.last_message || ''}`.toLowerCase();
      if (!hay.includes(sessionQuery)) return false;
    }
    return true;
  });

  const sig = `${selectedStaffBuyer}|${sessionFilter}|${sessionQuery}|` + JSON.stringify(
    filtered.map((s) => [s.buyer_id, s.state, s.unread_count, s.remark, s.thread_epoch, s.last_message]),
  );
  if (!force && renderSig['sessions'] === sig) return;
  renderSig['sessions'] = sig;

  const countBadge = document.getElementById('sessionCountBadge');
  if (countBadge) countBadge.textContent = String(filtered.length);

  if (!filtered.length) {
    listEl.innerHTML = '<div class="empty-state">暂无匹配会话</div>';
    return;
  }

  listEl.innerHTML = filtered
    .map((s) => {
      const needs = s.state !== 'AI_ACTIVE' || s.unread_count > 0;
      const unreadHtml = s.unread_count > 0 ? `<span class="nav-badge">${Number(s.unread_count) || 0}</span>` : '';
      const title = s.remark ? escapeHtml(s.remark) : escapeHtml(s.buyer_id);
      const subId = s.remark
        ? `ID: ${escapeHtml(s.buyer_id.slice(0, 12))} · e${Number(s.thread_epoch) || 1}`
        : `线程 e${Number(s.thread_epoch) || 1}`;
      const stCls = safeStateClass(s.state);
      return `
        <div class="session-item ${s.buyer_id === selectedStaffBuyer ? 'active' : ''} ${needs ? 'needs-human' : ''}" data-buyer-id="${escapeHtml(s.buyer_id)}">
          <div class="row-between" style="flex-wrap: nowrap;">
            <strong style="font-size: 13px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${title}</strong>
            <div class="row" style="gap: 4px; flex-wrap: nowrap;">
              ${unreadHtml}
              <span class="badge ${stCls}" style="padding: 1px 6px; font-size: 11px;"><span class="status-dot"></span>${escapeHtml(stateLabel(s.state))}</span>
            </div>
          </div>
          <div class="hint" style="font-size: 11px;">${subId}</div>
          <div class="session-preview">${escapeHtml(s.last_message || '暂无消息')}</div>
        </div>
      `;
    })
    .join('');
}

function renderApprovals(approvals, force = false) {
  const el = document.getElementById('approvalList');
  if (!el) return;
  const sig = JSON.stringify((approvals || []).map((a) => [a.id, a.status, a.decision_note, a.decided_at]));
  if (!force && renderSig['approvals'] === sig) return;
  renderSig['approvals'] = sig;

  if (!approvals || !approvals.length) {
    el.innerHTML = '<div class="empty-state">暂无审批记录（在买家沙盒点击「触发HITL审批」可体验）</div>';
    return;
  }

  el.innerHTML = approvals
    .map((a) => {
      const safeAid = Number(a.id) || 0;
      const p = a.payload || {};
      const metaLine = [
        p.aftersale_order_id ? `售后单: ${escapeHtml(p.aftersale_order_id)}` : '',
        p.order_id ? `订单: ${escapeHtml(p.order_id)}` : '',
        p.amount ? `金额: ¥${Number(p.amount).toFixed(2)}` : '',
      ].filter(Boolean).join(' ｜ ');

      const stBadge = a.status === 'PENDING' ? 'WAITING_APPROVAL' : a.status === 'ESCALATED' || a.status === 'FAILED' ? 'HUMAN_HANDOFF' : 'AI_ACTIVE';
      return `
        <div class="sub-card ${a.status === 'PENDING' ? 'pending' : ''}">
          <div class="row-between">
            <strong>工单 #${safeAid} · ${escapeHtml(a.action_type)}</strong>
            <span class="badge ${stBadge}"><span class="status-dot"></span>${escapeHtml(a.status)}</span>
          </div>
          <div>${escapeHtml(a.summary)}</div>
          ${metaLine ? `<div class="hint" style="color: var(--warn);">${metaLine}</div>` : ''}
          ${a.status === 'PENDING'
            ? `<div class="row">
                <button type="button" class="btn btn-xs btn-primary" data-approve="${safeAid}">同意并执行</button>
                <button type="button" class="btn btn-xs btn-danger" data-reject="${safeAid}">拒绝</button>
                <button type="button" class="btn btn-xs btn-warn" data-escalate="${safeAid}">转人工</button>
              </div>`
            : `<div class="hint">处理结果：${escapeHtml(a.decision_note)} (${escapeHtml(a.decided_at || '')})</div>`}
        </div>
      `;
    })
    .join('');
}

function renderBookings(bookings, force = false) {
  const el = document.getElementById('bookingList');
  if (!el) return;
  const sig = JSON.stringify(
    (bookings || []).map((b) => [b.id, b.status, b.house_area, b.house_type, b.district, b.preferred_time, b.special_notes, b.staff_quote, b.updated_at]),
  );
  if (!force && renderSig['bookings'] === sig) return;
  renderSig['bookings'] = sig;

  bookingsById = {};
  (bookings || []).forEach((b) => { bookingsById[b.id] = b; });

  const cntEl = document.getElementById('inspectorBookingCount');
  if (cntEl) cntEl.textContent = String((bookings || []).filter((b) => b.status === 'DRAFT' || b.status === 'CONFIRMED').length);

  if (!bookings || !bookings.length) {
    el.innerHTML = '<div class="empty-state">暂无上门预约草稿</div>';
    return;
  }

  el.innerHTML = bookings
    .map((b) => {
      const safeBid = Number(b.id) || 0;
      const who = b.buyer_remark ? `${b.buyer_remark} (${String(b.buyer_id).slice(0, 8)}…)` : b.buyer_id;
      const details = [
        b.district ? `区域：${b.district}` : '',
        b.house_type ? `房型：${b.house_type}` : '',
        b.house_area ? `面积：${b.house_area}` : '',
        b.preferred_time ? `时间：${b.preferred_time}` : '',
      ].filter(Boolean).join(' ｜ ');
      const tagCls = b.status === 'DRAFT' ? 'WAITING_APPROVAL' : b.status === 'CONFIRMED' ? 'AI_ACTIVE' : 'HUMAN_HANDOFF';
      return `
        <div class="sub-card">
          <div class="row-between">
            <strong>预约 #${safeBid} · ${escapeHtml(b.service_type)}</strong>
            <span class="badge ${tagCls}"><span class="status-dot"></span>${escapeHtml(bookingStatusLabel(b.status))}</span>
          </div>
          <div class="hint" style="color: var(--info);">客户：${escapeHtml(who)}</div>
          ${details ? `<div>${escapeHtml(details)}</div>` : ''}
          ${b.special_notes ? `<div class="hint" style="color: var(--warn);">附加项：${escapeHtml(b.special_notes)}</div>` : ''}
          ${b.staff_quote ? `<div class="hint" style="color: var(--brand-text);">报价：${escapeHtml(b.staff_quote)} ${b.staff_note ? '· ' + escapeHtml(b.staff_note) : ''}</div>` : ''}
          <div class="row">
            ${b.status === 'DRAFT' ? `<button type="button" class="btn btn-xs btn-primary" data-booking-confirm="${safeBid}">报价并确认</button>` : ''}
            ${b.status === 'CONFIRMED' ? `<button type="button" class="btn btn-xs btn-info" data-booking-status="${safeBid}:COMPLETED">标记完成</button>` : ''}
            ${b.status !== 'CANCELLED' && b.status !== 'COMPLETED' ? `<button type="button" class="btn btn-xs" data-booking-status="${safeBid}:CANCELLED">取消</button>` : ''}
          </div>
        </div>
      `;
    })
    .join('');
}

function renderMemories(memories, force = false) {
  const el = document.getElementById('memoryList');
  if (!el) return;
  const sig = JSON.stringify((memories || []).map((m) => [m.slot_key, m.value, m.updated_at, m.source]));
  if (!force && renderSig['memories'] === sig) return;
  renderSig['memories'] = sig;

  const cntEl = document.getElementById('inspectorMemoryCount');
  if (cntEl) cntEl.textContent = String((memories || []).length);

  if (!memories || !memories.length) {
    el.innerHTML = '<div class="empty-state">暂无长期业务槽位（30 天自动过期）</div>';
    return;
  }

  el.innerHTML = memories
    .map((m) => `
      <div class="sub-card">
        <div class="row-between">
          <div>
            <strong>${escapeHtml(m.slot_label)}</strong>：${escapeHtml(m.value)}
            <div class="hint" style="font-size: 11px;">更新 ${escapeHtml(String(m.updated_at).slice(0, 10))} · 来源 ${escapeHtml(m.source)}</div>
          </div>
          <button type="button" class="btn btn-xs btn-danger" data-del-slot="${escapeHtml(m.slot_key)}">删除</button>
        </div>
      </div>
    `)
    .join('');
}

function updateGlobalStatusChrome(data, switchViewFn) {
  const isLive = data.channel_mode === 'wechat_live';
  const modeBadge = document.getElementById('modeBadge');
  if (modeBadge) {
    modeBadge.className = `badge ${isLive ? 'live' : 'mock'}`;
    modeBadge.innerHTML = `<span class="status-dot"></span><span>${isLive ? '微信小店 LIVE' : '本地 MOCK'}</span>`;
  }
  const sMode = document.getElementById('sidebarModeText');
  if (sMode) sMode.textContent = isLive ? 'LIVE' : 'MOCK';

  const llmBadge = document.getElementById('llmBadge');
  if (llmBadge) {
    llmBadge.className = `badge ${data.llm_configured ? 'live' : 'mock'}`;
    llmBadge.innerHTML = `<span class="status-dot"></span><span>${data.llm_configured ? escapeHtml(data.llm_model) : '规则降级'}</span>`;
  }
  const sLlm = document.getElementById('sidebarLlmText');
  if (sLlm) sLlm.textContent = data.llm_configured ? data.llm_model : '规则';

  const used = (data.daily_usage && data.daily_usage.total_tokens) || 0;
  const budget = data.daily_token_budget || 0;
  const sTok = document.getElementById('sidebarTokenText');
  const sFill = document.getElementById('sidebarTokenFill');
  if (sTok) sTok.textContent = budget ? `${used.toLocaleString()} / ${(budget / 1000).toFixed(0)}k` : String(used);
  if (sFill) {
    const pct = budget ? Math.min(100, Math.round((used / budget) * 100)) : 0;
    sFill.style.width = `${pct}%`;
    sFill.style.background = data.budget_exceeded ? 'var(--warn)' : 'var(--brand)';
  }

  const pendingCount = (data.pending_approvals || []).length;
  const handoffSessions = (data.sessions || []).filter((s) => s.state === 'HUMAN_HANDOFF');
  const unreadAlertSessions = (data.sessions || []).filter((s) => s.state !== 'AI_ACTIVE' || s.unread_count > 0);
  const totalAlertCount = handoffSessions.length + pendingCount;

  const pendingBadge = document.getElementById('pendingBadge');
  if (pendingBadge) {
    pendingBadge.textContent = `待审批: ${pendingCount}`;
    pendingBadge.className = `badge ${pendingCount > 0 ? 'WAITING_APPROVAL' : ''}`;
  }
  const handoffBadge = document.getElementById('handoffBadge');
  if (handoffBadge) {
    handoffBadge.textContent = `待人工: ${handoffSessions.length}`;
    handoffBadge.className = `badge ${handoffSessions.length > 0 ? 'HUMAN_HANDOFF' : ''}`;
  }
  const navBadge = document.getElementById('staffNavBadge');
  if (navBadge) {
    navBadge.textContent = String(totalAlertCount);
    navBadge.hidden = totalAlertCount <= 0;
  }
  const appCnt = document.getElementById('inspectorApprovalCount');
  if (appCnt) appCnt.textContent = String(pendingCount);

  const banner = document.getElementById('alertBanner');
  const pendingIdsStr = (data.pending_approvals || []).map((a) => a.id).join(',');

  if (totalAlertCount > 0) {
    const parts = [];
    if (pendingCount > 0) parts.push(`💰 ${pendingCount} 笔高危退款等待审批`);
    if (handoffSessions.length > 0) {
      const who = handoffSessions[0].remark || handoffSessions[0].buyer_id;
      parts.push(`🙋 ${handoffSessions.length} 个会话人工接管中（${who}：${handoffSessions[0].handoff_reason || '待回复'}）`);
    }
    const textEl = document.getElementById('alertBannerText');
    if (textEl) textEl.textContent = '🔔 ' + parts.join(' ｜ ');
    if (banner) banner.hidden = false;

    firstAlertBuyerId =
      (data.pending_approvals[0] && data.pending_approvals[0].buyer_id) ||
      (handoffSessions[0] && handoffSessions[0].buyer_id) ||
      '';
    document.title = pendingCount > 0 ? `【待审批(${pendingCount})】${BASE_TITLE}` : `【待人工(${handoffSessions.length})】${BASE_TITLE}`;

    const sig = unreadAlertSessions.map((s) => `${s.buyer_id}:${s.state}:${s.unread_count}`).join('|') + '#' + pendingIdsStr;
    const isFirstLoad = !lastAlertSignature;
    if (!isFirstLoad && sig !== lastAlertSignature && sig !== acknowledgedAlertSig) {
      if (pendingIdsStr && pendingIdsStr !== lastPendingApprovalIds) {
        playApprovalTone();
        sendDesktopNotify('高危退款待人工审批', parts.join('；'), () => jumpToFirstAlert(switchViewFn));
        if (repeatReminderTimer) clearTimeout(repeatReminderTimer);
        const expectedIds = pendingIdsStr;
        repeatReminderTimer = setTimeout(() => {
          repeatReminderTimer = null;
          if (isSoundEnabled() && lastPendingApprovalIds === expectedIds && acknowledgedAlertSig !== sig) {
            playApprovalTone();
          }
        }, 60000);
      } else {
        playHandoffTone();
        sendDesktopNotify('微信小店人工客服提醒', parts.join('；'), () => jumpToFirstAlert(switchViewFn));
      }
    }
    lastAlertSignature = sig;
    lastPendingApprovalIds = pendingIdsStr;
  } else {
    if (banner) banner.hidden = true;
    document.title = BASE_TITLE;
    lastAlertSignature = 'none';
    lastPendingApprovalIds = '';
    acknowledgedAlertSig = '';
    if (repeatReminderTimer) {
      clearTimeout(repeatReminderTimer);
      repeatReminderTimer = null;
    }
  }
}

export async function loadStaffOverview(force = false, switchViewFn = null) {
  const res = await apiFetch('/api/staff/sessions');
  const data = await res.json();
  latestSessionsData = data;

  updateGlobalStatusChrome(data, switchViewFn);

  sessionsById = {};
  (data.sessions || []).forEach((s) => { sessionsById[s.buyer_id] = s; });

  const sortedSessions = [...(data.sessions || [])].sort((a, b) => {
    const pa = (a.state === 'WAITING_APPROVAL' ? 4 : a.state === 'HUMAN_HANDOFF' ? 2 : 0) + (a.unread_count > 0 ? 1 : 0);
    const pb = (b.state === 'WAITING_APPROVAL' ? 4 : b.state === 'HUMAN_HANDOFF' ? 2 : 0) + (b.unread_count > 0 ? 1 : 0);
    if (pa !== pb) return pb - pa;
    return String(b.updated_at || '').localeCompare(String(a.updated_at || ''));
  });

  renderSessionList(sortedSessions, force);
  renderApprovals(data.all_approvals || [], force);
  renderBookings(data.bookings || [], force);

  if (selectedStaffBuyer) {
    try {
      const msgRes = await apiFetch(`/api/staff/sessions/${encodeURIComponent(selectedStaffBuyer)}/messages`);
      const msgData = await msgRes.json();
      const s = msgData.session;
      const label = s.remark ? `${s.remark} (${selectedStaffBuyer.slice(0, 10)}…)` : selectedStaffBuyer;
      const headerEl = document.getElementById('staffHeader');
      if (headerEl) headerEl.textContent = `${label} · ${stateLabel(s.state)}`;
      const reasonPart = s.handoff_reason ? `触发原因：${s.handoff_reason}` : '当前由 AI 正常托管';
      const notePart = s.note ? ` ｜ 备忘：${s.note}` : '';
      const reasonEl = document.getElementById('staffReason');
      if (reasonEl) reasonEl.textContent = reasonPart + notePart;
      renderMessages(document.getElementById('staffChat'), msgData.messages, force);
      renderMemories(msgData.memories || [], force);
    } catch {}
  }
}

async function decideApproval(id, decision, note = '', btn = null) {
  const card = btn ? btn.closest('.sub-card') : null;
  const buttons = card ? Array.from(card.querySelectorAll('button')) : [];
  buttons.forEach((b) => { b.disabled = true; });
  try {
    await apiFetch(`/api/staff/approvals/${id}/decide`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision, note }),
    });
    showToast(`审批单 #${id} 已处理 (${decision})`, 'success');
    await loadStaffOverview(true);
  } catch (err) {
    showToast('审批执行失败：' + err.message, 'error');
    buttons.forEach((b) => { b.disabled = false; });
  }
}

export function initStaffView() {
  const staffChat = document.getElementById('staffChat');
  bindMessageContainerActions(staffChat);

  document.getElementById('sessionSearchInput')?.addEventListener('input', (e) => {
    sessionQuery = e.target.value.trim().toLowerCase();
    if (latestSessionsData) renderSessionList(latestSessionsData.sessions, true);
  });

  document.getElementById('sessionFilterTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-filter]');
    if (!btn) return;
    sessionFilter = btn.dataset.filter;
    document.querySelectorAll('#sessionFilterTabs .seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    if (latestSessionsData) renderSessionList(latestSessionsData.sessions, true);
  });

  document.getElementById('sessionList')?.addEventListener('click', (e) => {
    const item = e.target.closest('[data-buyer-id]');
    if (!item) return;
    selectedStaffBuyer = item.dataset.buyerId;
    loadStaffOverview(true);
  });

  document.getElementById('inspectorTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-inspector]');
    if (!btn) return;
    const key = btn.dataset.inspector;
    document.querySelectorAll('#inspectorTabs .seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    ['approvals', 'bookings', 'memories'].forEach((k) => {
      const panel = document.getElementById(`inspector-${k}`);
      if (panel) panel.hidden = k !== key;
    });
  });

  const sendReply = async () => {
    const input = document.getElementById('staffReplyInput');
    const btn = document.getElementById('staffSendBtn');
    const text = input.value.trim();
    if (!text || !selectedStaffBuyer) return;
    const autoPause = document.getElementById('autoPauseChk').checked;
    btn.disabled = true;
    try {
      await apiFetch(`/api/staff/sessions/${encodeURIComponent(selectedStaffBuyer)}/reply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text, auto_pause_ai: autoPause }),
      });
      input.value = '';
      await loadStaffOverview(true);
    } catch (err) {
      showToast('人工发送失败：' + err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  };

  document.getElementById('staffSendBtn')?.addEventListener('click', sendReply);
  document.getElementById('staffReplyInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) sendReply();
  });

  const changeState = async (state) => {
    if (!selectedStaffBuyer) return;
    const notifyBuyer = document.getElementById('notifyResumeChk').checked;
    try {
      await apiFetch(`/api/staff/sessions/${encodeURIComponent(selectedStaffBuyer)}/state`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          state,
          reason: state === 'HUMAN_HANDOFF' ? '人工主动接管' : '',
          notify_buyer: notifyBuyer,
        }),
      });
      showToast(`已切换为 ${stateLabel(state)}`, 'success');
      await loadStaffOverview(true);
    } catch (err) {
      showToast('切换状态失败：' + err.message, 'error');
    }
  };

  document.getElementById('handoffBtn')?.addEventListener('click', () => changeState('HUMAN_HANDOFF'));
  document.getElementById('resumeAiBtn')?.addEventListener('click', () => changeState('AI_ACTIVE'));

  document.getElementById('copySessionDebugBtn')?.addEventListener('click', async (e) => {
    if (!selectedStaffBuyer) return;
    try {
      const res = await apiFetch(`/api/debug/session/${encodeURIComponent(selectedStaffBuyer)}/snapshot?limit=12`);
      const data = await res.json();
      await copyTextOrOpenModal(data.copy_text, `会话「${data.remark || data.buyer_id_masked}」排错快照`, e.currentTarget);
    } catch (err) {
      showToast('导出快照失败：' + err.message, 'error');
    }
  });

  document.getElementById('editRemarkBtn')?.addEventListener('click', async () => {
    if (!selectedStaffBuyer) return;
    const cur = sessionsById[selectedStaffBuyer] || {};
    const val = await openFormDialog({
      title: `客户备注 · ${selectedStaffBuyer}`,
      fields: [
        { name: 'remark', label: '备注名称（留空可清除）', value: cur.remark || '', placeholder: '例如：张先生 / 别墅VIP' },
        { name: 'note', label: '客户备忘（需求或身份说明）', type: 'textarea', value: cur.note || '' },
      ],
    });
    if (!val) return;
    try {
      await apiFetch(`/api/staff/sessions/${encodeURIComponent(selectedStaffBuyer)}/remark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ remark: val.remark.trim(), note: val.note.trim() }),
      });
      showToast('客户备注已更新', 'success');
      await loadStaffOverview(true);
    } catch (err) {
      showToast('更新备注失败：' + err.message, 'error');
    }
  });

  document.getElementById('resetStaffSessionBtn')?.addEventListener('click', () => {
    resetSessionFlow(selectedStaffBuyer, () => loadStaffOverview(true));
  });

  document.getElementById('approvalList')?.addEventListener('click', async (e) => {
    const appBtn = e.target.closest('[data-approve]');
    if (appBtn) return decideApproval(Number(appBtn.dataset.approve), 'APPROVE', '', appBtn);
    const escBtn = e.target.closest('[data-escalate]');
    if (escBtn) return decideApproval(Number(escBtn.dataset.escalate), 'ESCALATE', '', escBtn);
    const rejBtn = e.target.closest('[data-reject]');
    if (rejBtn) {
      const aid = Number(rejBtn.dataset.reject);
      const val = await openFormDialog({
        title: `拒绝审批工单 #${aid}`,
        submitText: '确认拒绝',
        submitVariant: 'btn-danger-solid',
        fields: [
          {
            name: 'note',
            label: '拒绝原因（会反馈给买家或客服）',
            type: 'textarea',
            value: '商品已发出，建议签收拒收或联系人工进一步核实',
            presets: ['商品已发出，建议签收拒收', '超过退换货保障时效，需人工核实', '缺少开箱破损凭证图片'],
          },
        ],
      });
      if (val) await decideApproval(aid, 'REJECT', val.note.trim(), rejBtn);
    }
  });

  document.getElementById('bookingList')?.addEventListener('click', async (e) => {
    const confBtn = e.target.closest('[data-booking-confirm]');
    if (confBtn) {
      const bid = Number(confBtn.dataset.bookingConfirm);
      const b = bookingsById[bid] || {};
      const val = await openFormDialog({
        title: `确认预约报价 · #${bid}`,
        submitText: '确认并保存',
        fields: [
          { name: 'staff_quote', label: '人工核算报价', value: b.staff_quote || '¥199 基础价（现场复核报价）', required: true },
          { name: 'preferred_time', label: '确认上门时间', value: b.preferred_time || '待进一步确认', required: true },
          { name: 'staff_note', label: '服务备注', value: b.staff_note || '', placeholder: '例如：安排 2 名保洁师携带除胶工具' },
          { name: 'notify_buyer', label: '立即将确认报价与排期发送给买家（并同步 AI 记忆）', type: 'checkbox', checked: true },
        ],
      });
      if (!val) return;
      try {
        await apiFetch(`/api/staff/bookings/${bid}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            status: 'CONFIRMED',
            staff_quote: val.staff_quote.trim(),
            preferred_time: val.preferred_time.trim(),
            staff_note: val.staff_note.trim(),
            notify_buyer: Boolean(val.notify_buyer),
          }),
        });
        showToast(`预约 #${bid} 已确认`, 'success');
        await loadStaffOverview(true);
      } catch (err) {
        showToast('确认预约失败：' + err.message, 'error');
      }
      return;
    }

    const stBtn = e.target.closest('[data-booking-status]');
    if (stBtn) {
      const [bid, status] = stBtn.dataset.bookingStatus.split(':');
      try {
        await apiFetch(`/api/staff/bookings/${bid}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ status, notify_buyer: false }),
        });
        await loadStaffOverview(true);
      } catch (err) {
        showToast('更新预约状态失败：' + err.message, 'error');
      }
    }
  });

  document.getElementById('createManualBookingBtn')?.addEventListener('click', async () => {
    const buyerId = selectedStaffBuyer || 'buyer_demo_001';
    const val = await openFormDialog({
      title: `新建上门预约单 · ${buyerId}`,
      submitText: '创建预约',
      fields: [
        { name: 'house_area', label: '房屋面积', value: '约 120 ㎡', required: true },
        { name: 'house_type', label: '房型', type: 'select', value: '普通住宅', options: [
          { value: '普通住宅', label: '普通住宅' },
          { value: '别墅', label: '别墅' },
          { value: '复式', label: '复式' },
          { value: '商铺办公', label: '商铺办公' },
        ] },
        { name: 'district', label: '所在区县（不填具体门牌号）', placeholder: '例如：朝阳区' },
        { name: 'preferred_time', label: '期望上门时间', value: '周末上午' },
      ],
    });
    if (!val) return;
    try {
      await apiFetch(`/api/staff/sessions/${encodeURIComponent(buyerId)}/bookings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          service_type: '开荒保洁',
          house_area: val.house_area.trim(),
          house_type: val.house_type.trim(),
          district: val.district.trim(),
          preferred_time: val.preferred_time.trim(),
        }),
      });
      showToast('已创建上门预约单', 'success');
      await loadStaffOverview(true);
    } catch (err) {
      showToast('新建预约单失败：' + err.message, 'error');
    }
  });

  document.getElementById('addMemorySlotBtn')?.addEventListener('click', async () => {
    if (!selectedStaffBuyer) return;
    const val = await openFormDialog({
      title: `添加 / 更新长期记忆 · ${selectedStaffBuyer}`,
      subtitle: '仅存客观业务偏好（严禁输入手机号/门牌号等敏感隐私）',
      fields: [
        {
          name: 'slot_key',
          label: '业务槽位',
          type: 'select',
          value: 'house_area',
          options: [
            { value: 'house_area', label: 'house_area（房屋面积）' },
            { value: 'preferred_size', label: 'preferred_size（偏好尺码）' },
            { value: 'booking_time_pref', label: 'booking_time_pref（预约时间偏好）' },
            { value: 'invoice_pref', label: 'invoice_pref（发票偏好）' },
            { value: 'interested_product', label: 'interested_product（意向商品）' },
            { value: 'service_requirement', label: 'service_requirement（服务附加需求）' },
          ],
        },
        { name: 'value', label: '偏好值', required: true, placeholder: '例如：约 180 平' },
      ],
    });
    if (!val) return;
    try {
      await apiFetch(`/api/staff/sessions/${encodeURIComponent(selectedStaffBuyer)}/memories`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ slot_key: val.slot_key, value: val.value.trim() }),
      });
      showToast('长期记忆槽位已保存', 'success');
      await loadStaffOverview(true);
    } catch (err) {
      showToast('保存记忆失败：' + err.message, 'error');
    }
  });

  document.getElementById('memoryList')?.addEventListener('click', async (e) => {
    const delBtn = e.target.closest('[data-del-slot]');
    if (!delBtn || !selectedStaffBuyer) return;
    const slotKey = delBtn.dataset.delSlot;
    try {
      await apiFetch(`/api/staff/sessions/${encodeURIComponent(selectedStaffBuyer)}/memories/${encodeURIComponent(slotKey)}`, {
        method: 'DELETE',
      });
      await loadStaffOverview(true);
    } catch (err) {
      showToast('删除记忆失败：' + err.message, 'error');
    }
  });
}
