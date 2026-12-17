import { apiFetch, escapeHtml, showToast } from '../api.js';
import { confirmDialog, openFormDialog } from '../dialogs.js';

let activeCommerceTab = 'orders';

export async function loadCommerceTab(tab = activeCommerceTab) {
  activeCommerceTab = tab;
  if (tab === 'orders') await loadOrders();
  else if (tab === 'coupons') await loadCoupons();
  else if (tab === 'flash') await loadFlashSales();
  else if (tab === 'costs') await loadCosts();
}

async function loadOrders() {
  const tbody = document.getElementById('ordersTableBody');
  const status = document.getElementById('orderStatusSelect')?.value || '20';
  const days = document.getElementById('orderDaysSelect')?.value || '7';
  if (!tbody) return;
  tbody.innerHTML = '<tr><td colspan="6" class="hint">正在拉取订单...</td></tr>';
  try {
    const res = await apiFetch(`/api/staff/orders/pending?status=${encodeURIComponent(status)}&days=${encodeURIComponent(days)}`);
    const data = await res.json();
    const orders = data.orders || [];
    if (!orders.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="hint">当前筛选条件下暂无订单。</td></tr>';
      return;
    }
    tbody.innerHTML = orders
      .map((o) => {
        const oid = escapeHtml(o.order_id);
        const title = escapeHtml(o.product_title || o.summary || '商品订单');
        const price = Number(o.order_price_yuan ?? o.amount ?? 0).toFixed(2);
        const area = escapeHtml(o.delivery_area || '-');
        const stText = escapeHtml(o.status_text || `状态 ${o.status_code || status}`);
        return `
          <tr>
            <td class="mono">${oid}</td>
            <td>${title}</td>
            <td class="num">¥${price}</td>
            <td>${area}</td>
            <td><span class="badge ${Number(status) === 20 ? 'warn' : 'ok'}"><span class="status-dot"></span>${stText}</span></td>
            <td>
              <div class="row">
                ${Number(status) === 20 ? `<button type="button" class="btn btn-xs btn-primary" data-ship-order="${oid}">发货</button>` : ''}
                <button type="button" class="btn btn-xs" data-note-order="${oid}">备注</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" style="color: var(--danger);">加载失败：${escapeHtml(err.message)}</td></tr>`;
  }
}

async function loadCoupons() {
  const box = document.getElementById('couponsList');
  const status = document.getElementById('couponStatusSelect')?.value || '2';
  if (!box) return;
  box.innerHTML = '<div class="hint">正在拉取优惠券...</div>';
  try {
    const res = await apiFetch(`/api/staff/coupons?status=${encodeURIComponent(status)}`);
    const data = await res.json();
    const items = data.coupons || [];
    if (!items.length) {
      box.innerHTML = '<div class="empty-state">当前状态下暂无优惠券</div>';
      return;
    }
    box.innerHTML = items
      .map((c) => {
        const cid = escapeHtml(c.coupon_id);
        const si = c.stock_info || {};
        return `
          <div class="sub-card">
            <div class="row-between">
              <strong>${escapeHtml(c.name || cid)}</strong>
              <span class="badge ${Number(c.status) === 2 ? 'ok' : 'warn'}">${escapeHtml(c.status_text || c.status)}</span>
            </div>
            <div class="hint mono">ID: ${cid}</div>
            <div class="hint num">发行: ${si.issued_num ?? 0} ｜ 领取: ${si.receive_num ?? 0} ｜ 核销: ${si.used_num ?? 0}</div>
            <div class="row">
              ${Number(c.status) !== 2 ? `<button type="button" class="btn btn-xs btn-primary" data-coupon-status="${cid}:2">生效</button>` : ''}
              ${Number(c.status) !== 4 ? `<button type="button" class="btn btn-xs btn-danger" data-coupon-status="${cid}:4">作废</button>` : ''}
            </div>
          </div>
        `;
      })
      .join('');
  } catch (err) {
    box.innerHTML = `<div class="empty-state" style="color: var(--danger);">加载失败：${escapeHtml(err.message)}</div>`;
  }
}

async function loadFlashSales() {
  const box = document.getElementById('flashSalesList');
  if (!box) return;
  box.innerHTML = '<div class="hint">正在拉取限时抢购...</div>';
  try {
    const res = await apiFetch('/api/staff/flash-sales');
    const data = await res.json();
    const tasks = data.tasks || [];
    if (!tasks.length) {
      box.innerHTML = '<div class="empty-state">暂无限时抢购活动</div>';
      return;
    }
    box.innerHTML = tasks
      .map((t) => {
        const tid = escapeHtml(t.task_id);
        const active = Number(t.status) === 1;
        return `
          <div class="sub-card">
            <div class="row-between">
              <strong>${escapeHtml(t.title || tid)}</strong>
              <span class="badge ${active ? 'ok' : 'warn'}">${active ? '进行中' : '已结束'}</span>
            </div>
            <div class="hint mono">任务: ${tid} ｜ 商品: ${escapeHtml(t.product_id || '')}</div>
            ${active ? `<div><button type="button" class="btn btn-xs btn-danger" data-stop-flash="${tid}">停止活动</button></div>` : ''}
          </div>
        `;
      })
      .join('');
  } catch (err) {
    box.innerHTML = `<div class="empty-state" style="color: var(--danger);">加载失败：${escapeHtml(err.message)}</div>`;
  }
}

async function loadCosts() {
  const tbody = document.getElementById('costsTableBody');
  if (!tbody) return;
  tbody.innerHTML = '<tr><td colspan="6" class="hint">加载中...</td></tr>';
  try {
    const res = await apiFetch('/api/staff/costs');
    const data = await res.json();
    const costs = data.costs || [];
    if (!costs.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="hint">尚未配置 SKU 成本，点击右上角「+ 新增 / 更新成本」添加。</td></tr>';
      return;
    }
    tbody.innerHTML = costs
      .map((c) => `
        <tr>
          <td class="mono">${escapeHtml(c.product_id)}</td>
          <td class="mono">${escapeHtml(c.sku_id || '默认')}</td>
          <td class="num">¥${Number(c.cost_yuan || 0).toFixed(2)}</td>
          <td class="num">${Number(c.min_margin_pct || 0).toFixed(1)}%</td>
          <td>${escapeHtml(c.note || '-')}</td>
          <td>
            <button type="button" class="btn btn-xs btn-danger" data-del-cost="${escapeHtml(c.product_id)}::${escapeHtml(c.sku_id || '')}">删除</button>
          </td>
        </tr>
      `)
      .join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" style="color: var(--danger);">加载失败：${escapeHtml(err.message)}</td></tr>`;
  }
}

export function initCommerceView() {
  document.getElementById('commerceSubTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ctab]');
    if (!btn) return;
    const tab = btn.dataset.ctab;
    document.querySelectorAll('#commerceSubTabs .seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    ['orders', 'coupons', 'flash', 'costs'].forEach((k) => {
      const el = document.getElementById(`ctab-${k}`);
      if (el) el.hidden = k !== tab;
    });
    loadCommerceTab(tab);
  });

  document.getElementById('refreshCommerceBtn')?.addEventListener('click', () => loadCommerceTab(activeCommerceTab));
  document.getElementById('orderStatusSelect')?.addEventListener('change', loadOrders);
  document.getElementById('orderDaysSelect')?.addEventListener('change', loadOrders);
  document.getElementById('couponStatusSelect')?.addEventListener('change', loadCoupons);

  document.getElementById('ordersTableBody')?.addEventListener('click', async (e) => {
    const shipBtn = e.target.closest('[data-ship-order]');
    if (shipBtn) {
      const oid = shipBtn.dataset.shipOrder;
      const val = await openFormDialog({
        title: `订单发货 · ${oid}`,
        submitText: '确认发货',
        fields: [
          {
            name: 'deliver_type',
            label: '发货方式',
            type: 'select',
            value: '1',
            options: [
              { value: '1', label: '自寄快递 (1)' },
              { value: '3', label: '无需物流 / 虚拟服务 (3)' },
            ],
          },
          {
            name: 'delivery_id',
            label: '快递公司编码',
            value: 'SF',
            presets: ['SF', 'ZTO', 'YTO', 'JD'],
          },
          { name: 'waybill_id', label: '运单号（自寄快递必填）', placeholder: '例如：SF1234567890' },
        ],
      });
      if (!val) return;
      try {
        await apiFetch(`/api/staff/orders/${encodeURIComponent(oid)}/ship`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            deliver_type: Number(val.deliver_type),
            delivery_id: val.delivery_id.trim(),
            waybill_id: val.waybill_id.trim(),
          }),
        });
        showToast(`订单 ${oid} 已发货`, 'success');
        await loadOrders();
      } catch (err) {
        showToast('发货失败：' + err.message, 'error');
      }
      return;
    }

    const noteBtn = e.target.closest('[data-note-order]');
    if (noteBtn) {
      const oid = noteBtn.dataset.noteOrder;
      const val = await openFormDialog({
        title: `商家备注 · ${oid}`,
        fields: [{ name: 'merchant_notes', label: '备注内容', required: true, placeholder: '例如：VIP客户优先安排顺丰' }],
      });
      if (!val) return;
      try {
        await apiFetch(`/api/staff/orders/${encodeURIComponent(oid)}/note`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ merchant_notes: val.merchant_notes.trim() }),
        });
        showToast('订单备注已更新', 'success');
      } catch (err) {
        showToast('更新备注失败：' + err.message, 'error');
      }
    }
  });

  document.getElementById('couponsList')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-coupon-status]');
    if (!btn) return;
    const [cid, st] = btn.dataset.couponStatus.split(':');
    try {
      await apiFetch(`/api/staff/coupons/${encodeURIComponent(cid)}/status`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: Number(st) }),
      });
      showToast('优惠券状态已更新', 'success');
      await loadCoupons();
    } catch (err) {
      showToast('更新失败：' + err.message, 'error');
    }
  });

  document.getElementById('flashSalesList')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-stop-flash]');
    if (!btn) return;
    const tid = btn.dataset.stopFlash;
    const ok = await confirmDialog({ title: '停止限时抢购', message: `确定立即停止抢购任务 ${tid} 吗？` });
    if (!ok) return;
    try {
      await apiFetch(`/api/staff/flash-sales/${encodeURIComponent(tid)}/stop`, { method: 'POST' });
      showToast('已停止限时抢购', 'success');
      await loadFlashSales();
    } catch (err) {
      showToast('停止失败：' + err.message, 'error');
    }
  });

  document.getElementById('addSkuCostBtn')?.addEventListener('click', async () => {
    const val = await openFormDialog({
      title: '新增 / 更新 SKU 成本与毛利底线',
      fields: [
        { name: 'product_id', label: '商品 ID', required: true, placeholder: '例如：10002085213167' },
        { name: 'sku_id', label: 'SKU ID（留空表示默认全商品）', placeholder: '' },
        { name: 'cost_yuan', label: '采购成本价（¥）', type: 'number', required: true, value: '20' },
        { name: 'min_margin_pct', label: '最低毛利率红线（%）', type: 'number', required: true, value: '15' },
        { name: 'note', label: '备注', placeholder: '例如：含包装运费' },
      ],
    });
    if (!val) return;
    try {
      await apiFetch('/api/staff/costs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          product_id: val.product_id.trim(),
          sku_id: val.sku_id.trim(),
          cost_yuan: Number(val.cost_yuan),
          min_margin_pct: Number(val.min_margin_pct),
          note: val.note.trim(),
        }),
      });
      showToast('SKU 成本底线已保存', 'success');
      await loadCosts();
    } catch (err) {
      showToast('保存成本失败：' + err.message, 'error');
    }
  });

  document.getElementById('costsTableBody')?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-del-cost]');
    if (!btn) return;
    const [pid, sku] = btn.dataset.delCost.split('::');
    const ok = await confirmDialog({ title: '删除成本配置', message: `确定删除商品 ${pid} 的成本底线记录吗？` });
    if (!ok) return;
    try {
      await apiFetch(`/api/staff/costs?product_id=${encodeURIComponent(pid)}&sku_id=${encodeURIComponent(sku)}`, {
        method: 'DELETE',
      });
      showToast('已删除成本记录', 'success');
      await loadCosts();
    } catch (err) {
      showToast('删除失败：' + err.message, 'error');
    }
  });
}
