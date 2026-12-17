import { apiFetch, escapeHtml, renderSafeMarkdown, showToast } from '../api.js';
import { confirmDialog, openAuditDiagnosisDialog, openFormDialog } from '../dialogs.js';

let allProducts = [];
let productFilter = 'all';
let productSearch = '';

function renderProductsList() {
  const box = document.getElementById('staffProductsList');
  if (!box) return;

  const filtered = allProducts.filter((p) => {
    const isOnline = Number(p.status) === 5;
    const isAuditFailed = Number(p.edit_status) === 3;
    if (productFilter === 'online' && !isOnline) return false;
    if (productFilter === 'audit_failed' && !isAuditFailed) return false;
    if (productFilter === 'offline' && isOnline) return false;
    if (productSearch) {
      const hay = `${p.name || ''} ${p.product_id || ''}`.toLowerCase();
      if (!hay.includes(productSearch)) return false;
    }
    return true;
  });

  if (!filtered.length) {
    box.innerHTML = '<div class="empty-state">暂无匹配商品</div>';
    return;
  }

  box.innerHTML = filtered
    .map((p) => {
      const isOnline = Number(p.status) === 5;
      const isAuditFailed = Number(p.edit_status) === 3;
      const isAuditing = Number(p.edit_status) === 2;
      const badgeClass = isAuditFailed ? 'danger' : isOnline ? 'AI_ACTIVE' : 'warn';
      const editText = p.edit_status_text ? ` · ${escapeHtml(p.edit_status_text)}` : '';
      const pid = escapeHtml(p.product_id);
      const pname = escapeHtml(p.name || p.product_id);

      return `
        <div class="product-card ${isAuditFailed ? 'audit-failed' : ''}">
          <div class="row-between" style="align-items: flex-start;">
            <div style="min-width: 0; flex: 1;">
              <strong style="font-size: 13.5px;">${pname}</strong>
              <div class="hint num">ID: <code>${pid}</code> ｜ 售价: ¥${escapeHtml(p.price_yuan ?? p.price ?? 0)} ｜ 总库存: ${escapeHtml(p.total_stock ?? 0)}</div>
            </div>
            <span class="badge ${badgeClass}"><span class="status-dot"></span>${escapeHtml(p.sale_status || '未知')}${editText}</span>
          </div>
          <div class="row">
            ${isOnline
              ? `<button type="button" class="btn btn-xs btn-danger" data-shelf="${pid}:delisting">下架</button>`
              : `<button type="button" class="btn btn-xs btn-primary" data-shelf="${pid}:listing">上架</button>`}
            <button type="button" class="btn btn-xs" data-stock="${pid}:${Number(p.total_stock ?? 0)}">改库存</button>
            <button type="button" class="btn btn-xs ${isAuditFailed ? 'btn-warn' : ''}" data-diagnose="${pid}">${isAuditFailed ? '审核诊断' : '诊断'}</button>
            <button type="button" class="btn btn-xs" data-mute="${pid}">巡检静音</button>
            ${isAuditing ? `<button type="button" class="btn btn-xs" data-cancel-audit="${pid}">撤回审核</button>` : ''}
            <button type="button" class="btn btn-xs btn-danger" data-del-prod="${pid}" data-del-name="${pname}">删除</button>
          </div>
        </div>
      `;
    })
    .join('');
}

export async function loadStaffProducts() {
  const box = document.getElementById('staffProductsList');
  if (!box) return;
  box.innerHTML = '<div class="hint">正在拉取店铺全状态商品...</div>';
  try {
    const res = await apiFetch('/api/staff/products?status=all');
    const data = await res.json();
    allProducts = data.products || [];
    renderProductsList();
  } catch (err) {
    box.innerHTML = `<div class="empty-state" style="color: var(--danger);">加载失败：${escapeHtml(err.message)}</div>`;
  }
}

function renderStagedStaffImages(imgs) {
  const cntEl = document.getElementById('stagedImgCount');
  const thumbsEl = document.getElementById('stagedImgThumbs');
  const listEl = document.getElementById('stagedImgList');
  const list = imgs || [];
  if (cntEl) cntEl.textContent = String(list.length);
  if (thumbsEl) {
    thumbsEl.innerHTML = list
      .map((u, i) => `<div class="staged-thumb" title="${escapeHtml(u)}"><img src="${escapeHtml(u)}" alt="主图${i + 1}" onerror="this.remove();" /><span>#${i + 1}</span></div>`)
      .join('');
  }
  if (listEl) {
    listEl.innerHTML = list.length
      ? list.map((u, i) => `<div>#${i + 1} <code>${escapeHtml(u)}</code></div>`).join('')
      : '支持拖拽或点击选择至少 3 张商品主图上传至微信图床';
  }
}

export async function loadStagedStaffImages() {
  try {
    const res = await apiFetch('/api/staff/products/staged-images?staff_id=web_admin');
    const data = await res.json();
    renderStagedStaffImages(data.images || []);
  } catch {}
}

function appendStaffOpsBubble(role, text, tools = []) {
  const box = document.getElementById('staffOpsChatBox');
  if (!box) return;
  const div = document.createElement('div');
  div.className = `msg-bubble ${role === 'staff' ? 'buyer' : 'ai'}`;
  let html = role === 'staff' ? `<div class="msg-content">${escapeHtml(text)}</div>` : `<div class="md-prose">${renderSafeMarkdown(text)}</div>`;
  if (tools && tools.length) {
    html += `<div class="msg-meta">${tools.map((t) => `<span class="badge purple">${escapeHtml(t)}</span>`).join('')}</div>`;
  }
  div.innerHTML = html;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function uploadFiles(files) {
  for (const file of files) {
    try {
      const b64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ''));
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      const res = await apiFetch('/api/staff/products/upload-image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, data_base64: b64, staff_id: 'web_admin' }),
      });
      const data = await res.json();
      renderStagedStaffImages(data.staged_images || []);
      showToast(`已上传主图：${file.name}`, 'success');
    } catch (err) {
      showToast(`上传 ${file.name} 失败: ${err.message}`, 'error');
    }
  }
}

export function initProductsView() {
  document.getElementById('refreshProductsBtn')?.addEventListener('click', loadStaffProducts);

  document.getElementById('productFilterTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-pfilter]');
    if (!btn) return;
    productFilter = btn.dataset.pfilter;
    document.querySelectorAll('#productFilterTabs .seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    renderProductsList();
  });

  document.getElementById('productSearchInput')?.addEventListener('input', (e) => {
    productSearch = e.target.value.trim().toLowerCase();
    renderProductsList();
  });

  document.getElementById('loadCategoriesBtn')?.addEventListener('click', async () => {
    const box = document.getElementById('staffCategoriesBox');
    if (!box) return;
    if (!box.hidden) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    box.innerHTML = '<div class="hint">正在查询本店已开通类目...</div>';
    try {
      const res = await apiFetch('/api/staff/products/categories');
      const data = await res.json();
      const cats = data.categories || [];
      box.innerHTML = `<strong>已开通类目 (${cats.length})：</strong><div class="row" style="margin-top: 6px;">` +
        cats.map((c) => `<span class="pill-tag">${escapeHtml(c.cat_id)} ${escapeHtml(c.name)}</span>`).join('') + '</div>';
    } catch (err) {
      box.innerHTML = `<span style="color: var(--danger);">查询失败：${escapeHtml(err.message)}</span>`;
    }
  });

  document.getElementById('staffProductsList')?.addEventListener('click', async (e) => {
    const shelfBtn = e.target.closest('[data-shelf]');
    if (shelfBtn) {
      const [pid, action] = shelfBtn.dataset.shelf.split(':');
      const label = action === 'listing' ? '上架' : '下架';
      try {
        const res = await apiFetch(`/api/staff/products/${encodeURIComponent(pid)}/${action}`, { method: 'POST' });
        const data = await res.json();
        showToast(data.message || `已完成${label}`, 'success');
        await loadStaffProducts();
      } catch (err) {
        showToast(`${label}失败：${err.message}`, 'error');
      }
      return;
    }

    const stockBtn = e.target.closest('[data-stock]');
    if (stockBtn) {
      const [pid, cur] = stockBtn.dataset.stock.split(':');
      const val = await openFormDialog({
        title: `调整商品库存 · ${pid}`,
        submitText: '更新库存',
        fields: [
          {
            name: 'mode',
            label: '调整方式',
            type: 'select',
            value: 'set',
            options: [
              { value: 'set', label: '直接设为目标库存 (set)' },
              { value: 'add', label: '增加库存 (add)' },
              { value: 'sub', label: '扣减库存 (sub)' },
            ],
          },
          { name: 'num', label: `数量（当前总库存：${cur}）`, type: 'number', value: cur, required: true },
        ],
      });
      if (!val) return;
      const num = parseInt(String(val.num).trim(), 10);
      if (Number.isNaN(num) || num < 0) {
        showToast('请输入有效的非负整数库存', 'error');
        return;
      }
      try {
        const res = await apiFetch(`/api/staff/products/${encodeURIComponent(pid)}/stock`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: val.mode, num }),
        });
        const data = await res.json();
        showToast(data.message || `库存已更新`, 'success');
        await loadStaffProducts();
      } catch (err) {
        showToast('改库存失败：' + err.message, 'error');
      }
      return;
    }

    const diagBtn = e.target.closest('[data-diagnose]');
    if (diagBtn) {
      await openAuditDiagnosisDialog(diagBtn.dataset.diagnose, loadStaffProducts);
      return;
    }

    const muteBtn = e.target.closest('[data-mute]');
    if (muteBtn) {
      const pid = muteBtn.dataset.mute;
      const val = await openFormDialog({
        title: `静默巡检预警 · ${pid}`,
        subtitle: '静默后该商品将不再触发低库存或审核失败飞书巡检推送（可在看板恢复）。',
        submitText: '确认静音',
        fields: [
          {
            name: 'reason',
            label: '静音原因（可选）',
            value: '测试草稿暂不处理',
            presets: ['测试草稿暂不处理', '等待资质办理中', '季节性停售商品'],
          },
        ],
      });
      if (!val) return;
      try {
        await apiFetch('/api/staff/ops/muted-alerts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ product_id: pid, reason: val.reason.trim() }),
        });
        showToast(`商品 ${pid} 已加入巡检静音列表`, 'success');
      } catch (err) {
        showToast('静音失败：' + err.message, 'error');
      }
      return;
    }

    const cancelBtn = e.target.closest('[data-cancel-audit]');
    if (cancelBtn) {
      const pid = cancelBtn.dataset.cancelAudit;
      try {
        const res = await apiFetch(`/api/staff/products/${encodeURIComponent(pid)}/audit/cancel`, { method: 'POST' });
        const data = await res.json();
        showToast(data.message || '已撤回审核', 'success');
        await loadStaffProducts();
      } catch (err) {
        showToast('撤回审核失败：' + err.message, 'error');
      }
      return;
    }

    const delBtn = e.target.closest('[data-del-prod]');
    if (delBtn) {
      const pid = delBtn.dataset.delProd;
      const name = delBtn.dataset.delName || pid;
      const ok = await confirmDialog({
        title: '删除商品',
        message: `确定永久删除商品「${name}」（${pid}）吗？此操作不可恢复。`,
        confirmText: '确认删除',
      });
      if (!ok) return;
      try {
        const res = await apiFetch(`/api/staff/products/${encodeURIComponent(pid)}`, { method: 'DELETE' });
        const data = await res.json();
        showToast(data.message || '已删除商品', 'success');
        await loadStaffProducts();
      } catch (err) {
        showToast('删除商品失败：' + err.message, 'error');
      }
    }
  });

  const fileInput = document.getElementById('staffImgFileInput');
  fileInput?.addEventListener('change', async () => {
    if (!fileInput.files?.length) return;
    await uploadFiles(Array.from(fileInput.files));
    fileInput.value = '';
  });

  const dropZone = document.getElementById('stagedDropZone');
  if (dropZone) {
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', async (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer?.files?.length) await uploadFiles(Array.from(e.dataTransfer.files));
    });
  }

  document.getElementById('clearStagedImgBtn')?.addEventListener('click', async () => {
    try {
      await apiFetch('/api/staff/products/staged-images?staff_id=web_admin', { method: 'DELETE' });
      renderStagedStaffImages([]);
      showToast('已清空暂存主图', 'info');
    } catch (err) {
      showToast('清空失败：' + err.message, 'error');
    }
  });

  const sendOpsMsg = async () => {
    const inp = document.getElementById('staffOpsInput');
    const btn = document.getElementById('staffOpsSendBtn');
    const text = inp.value.trim();
    if (!text) return;
    inp.value = '';
    appendStaffOpsBubble('staff', text);
    btn.disabled = true;
    btn.textContent = '执行中...';
    try {
      const res = await apiFetch('/api/staff/assistant/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, staff_id: 'web_admin' }),
      });
      const data = await res.json();
      const tools = (data.tool_calls || []).map((t) => t.tool).filter(Boolean);
      appendStaffOpsBubble('ai', data.reply || '操作已完成', tools);
      renderStagedStaffImages(data.staged_images || []);
      if (tools.some((t) => t.startsWith('staff_'))) {
        loadStaffProducts();
      }
    } catch (err) {
      appendStaffOpsBubble('ai', '⚠️ 执行失败：' + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = '发送指令';
    }
  };

  document.getElementById('staffOpsSendBtn')?.addEventListener('click', sendOpsMsg);
  document.getElementById('staffOpsInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) sendOpsMsg();
  });

  document.querySelectorAll('.quick-ops-btn').forEach((b) => {
    b.addEventListener('click', () => {
      const inp = document.getElementById('staffOpsInput');
      if (inp) inp.value = b.dataset.prompt || '';
      sendOpsMsg();
    });
  });

  document.getElementById('resetStaffOpsBtn')?.addEventListener('click', async () => {
    try {
      await apiFetch('/api/staff/assistant/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ staff_id: 'web_admin', clear_images: true }),
      });
      const box = document.getElementById('staffOpsChatBox');
      if (box) box.innerHTML = '<div class="hint">已重置运营会话与暂存图片，可以开始上架或整改商品。</div>';
      renderStagedStaffImages([]);
      showToast('运营助手会话已重置', 'info');
    } catch (err) {
      showToast('重置失败：' + err.message, 'error');
    }
  });
}
