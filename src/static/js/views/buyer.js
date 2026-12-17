import { apiFetch, escapeHtml, renderSig, safeStateClass, showToast, stateLabel } from '../api.js';
import { openMermaidDialog } from '../dialogs.js';
import { bindMessageContainerActions, renderMessages, resetSessionFlow } from './messages.js';

let eventKindFilter = 'all';
let latestEvents = [];

function currentBuyerId() {
  return document.getElementById('buyerIdInput')?.value.trim() || 'buyer_demo_001';
}

export async function loadBuyerMessages(force = false) {
  const buyerId = currentBuyerId();
  const res = await apiFetch(`/api/staff/sessions/${encodeURIComponent(buyerId)}/messages`);
  const data = await res.json();
  const tag = document.getElementById('buyerStateTag');
  if (tag) {
    const stCls = safeStateClass(data.session.state);
    tag.className = `badge ${stCls}`;
    tag.innerHTML = `<span class="status-dot"></span><span>${escapeHtml(stateLabel(data.session.state))}</span>`;
  }
  renderMessages(document.getElementById('buyerChat'), data.messages, force);
}

function renderEvents(events, force = false) {
  const box = document.getElementById('eventsBox');
  const sel = document.getElementById('eventsFilterSelect');
  if (!box) return;

  if (sel) {
    const kinds = Array.from(new Set((events || []).map((e) => e.kind).filter(Boolean))).sort();
    const curVal = sel.value || 'all';
    const opts = ['<option value="all">全部事件</option>']
      .concat(kinds.map((k) => `<option value="${escapeHtml(k)}">${escapeHtml(k)}</option>`))
      .join('');
    if (sel.dataset.kindsSig !== kinds.join(',')) {
      sel.dataset.kindsSig = kinds.join(',');
      sel.innerHTML = opts;
      sel.value = kinds.includes(curVal) ? curVal : 'all';
      eventKindFilter = sel.value;
    }
  }

  const filtered = (events || []).filter((e) => eventKindFilter === 'all' || e.kind === eventKindFilter);
  const sig = `${eventKindFilter}|` + JSON.stringify(filtered.map((e) => [e.id, e.kind, e.created_at]));
  if (!force && renderSig['events'] === sig) return;
  renderSig['events'] = sig;

  if (!filtered.length) {
    box.innerHTML = '<div class="empty-state">暂无匹配事件日志</div>';
    return;
  }

  box.innerHTML = filtered
    .map((e) => `
      <div class="event-card">
        <div class="row-between">
          <span class="badge info">${escapeHtml(e.kind)}</span>
          <span class="hint">${escapeHtml(e.source || '')} · ${escapeHtml(String(e.created_at || '').slice(11, 19))}</span>
        </div>
        <div class="event-detail">${escapeHtml(JSON.stringify(e.detail))}</div>
      </div>
    `)
    .join('');
}

export async function loadEvents(force = false) {
  const res = await apiFetch('/api/events');
  const data = await res.json();
  latestEvents = data.events || [];
  renderEvents(latestEvents, force);
}

export async function sendBuyerMsg(textOverride = null, extra = {}) {
  const buyerId = currentBuyerId();
  const input = document.getElementById('buyerMsgInput');
  const btn = document.getElementById('buyerSendBtn');
  const text = (textOverride !== null ? textOverride : input.value).trim();
  if (!text && !extra.card_type) return;
  if (btn) btn.disabled = true;
  try {
    await apiFetch('/api/buyer/send', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ buyer_id: buyerId, message: text, ...extra }),
    });
    if (textOverride === null && !extra.card_type) input.value = '';
    await Promise.all([loadBuyerMessages(true), loadEvents(true)]);
  } catch (err) {
    showToast('发送失败：' + err.message, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

export function initBuyerView() {
  const buyerChat = document.getElementById('buyerChat');
  bindMessageContainerActions(buyerChat);

  document.getElementById('buyerSendBtn')?.addEventListener('click', () => sendBuyerMsg());
  document.getElementById('buyerMsgInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) sendBuyerMsg();
  });

  document.getElementById('loadBuyerBtn')?.addEventListener('click', () => loadBuyerMessages(true));
  document.getElementById('buyerIdInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) loadBuyerMessages(true);
  });

  document.getElementById('resetBuyerSessionBtn')?.addEventListener('click', () => {
    resetSessionFlow(currentBuyerId(), () => loadBuyerMessages(true));
  });

  document.getElementById('openMermaidBtn')?.addEventListener('click', openMermaidDialog);

  document.getElementById('eventsFilterSelect')?.addEventListener('change', (e) => {
    eventKindFilter = e.target.value;
    renderEvents(latestEvents, true);
  });

  document.getElementById('quickScenarioBar')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    if (btn.dataset.quick) {
      await sendBuyerMsg(btn.dataset.quick);
      return;
    }
    const act = btn.dataset.action;
    if (act === 'burst') {
      await sendBuyerMsg('在吗？');
      setTimeout(() => sendBuyerMsg('帮我查一下我昨天买的衣服发货了没有'), 600);
    } else if (act === 'product-card') {
      await sendBuyerMsg('', { card_type: 'product', product_id: 'P002', card_title: 'UPF50+ 冰丝防晒外套' });
    } else if (act === 'order-card') {
      await sendBuyerMsg('', { card_type: 'order', order_id: 'ORD20261206001', card_title: '重磅 280g 纯棉短袖 T 恤' });
    } else if (act === 'image-card') {
      await sendBuyerMsg('收到的包装边角有点破损，帮我看看怎么处理', {
        card_type: 'image',
        vision_summary: '快递外包装纸箱右下角有明显压扁破损，内部防晒外套塑料袋完好未见污渍',
      });
    }
  });
}
