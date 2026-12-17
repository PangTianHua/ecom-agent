import { apiFetch, escapeHtml, showToast } from './api.js';

export function initDialogs() {
  document.querySelectorAll('dialog[data-dialog-close-bound]').forEach(() => {});
  document.querySelectorAll('[data-dialog-close]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const dlg = btn.closest('dialog');
      if (dlg) dlg.close('');
    });
  });

  // Safari fallback for closedby="any"
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e, dialog); });
      dialog.addEventListener('pointerup', (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(''); });
    }
  }
}

export function confirmDialog({ title = '确认操作', message = '', confirmText = '确认', confirmVariant = 'btn-danger-solid' }) {
  const dlg = document.getElementById('confirmDialog');
  const titleEl = document.getElementById('confirmDialogTitle');
  const msgEl = document.getElementById('confirmDialogMsg');
  const okBtn = document.getElementById('confirmOkBtn');
  const cancelBtn = document.getElementById('confirmCancelBtn');

  titleEl.textContent = title;
  msgEl.textContent = message;
  okBtn.textContent = confirmText;
  okBtn.className = `btn ${confirmVariant}`;

  return new Promise((resolve) => {
    const cleanup = () => {
      okBtn.removeEventListener('click', onOk);
      cancelBtn.removeEventListener('click', onCancel);
      dlg.removeEventListener('close', onClose);
    };
    const onOk = () => { cleanup(); dlg.close('ok'); resolve(true); };
    const onCancel = () => { cleanup(); dlg.close(''); resolve(false); };
    const onClose = () => { cleanup(); dlg.returnValue = ''; resolve(false); };

    okBtn.addEventListener('click', onOk);
    cancelBtn.addEventListener('click', onCancel);
    dlg.addEventListener('close', onClose);
    dlg.showModal();
  });
}

export function openFormDialog({ title, subtitle = '', fields = [], submitText = '保存', submitVariant = 'btn-primary' }) {
  const dlg = document.getElementById('formDialog');
  const titleEl = document.getElementById('formDialogTitle');
  const subEl = document.getElementById('formDialogSubtitle');
  const fieldsEl = document.getElementById('formDialogFields');
  const form = document.getElementById('formDialogForm');
  const cancelBtn = document.getElementById('formCancelBtn');
  const submitBtn = document.getElementById('formSubmitBtn');

  titleEl.textContent = title;
  if (subtitle) {
    subEl.textContent = subtitle;
    subEl.hidden = false;
  } else {
    subEl.hidden = true;
  }
  submitBtn.textContent = submitText;
  submitBtn.className = `btn ${submitVariant}`;

  fieldsEl.innerHTML = fields
    .map((f, idx) => {
      const id = `ff_${f.name}`;
      const auto = idx === 0 ? 'autofocus' : '';
      const req = f.required ? 'required' : '';
      let control = '';
      if (f.type === 'select') {
        control = `<select id="${id}" name="${escapeHtml(f.name)}" class="select">${(f.options || [])
          .map((o) => `<option value="${escapeHtml(o.value)}" ${o.value === f.value ? 'selected' : ''}>${escapeHtml(o.label)}</option>`)
          .join('')}</select>`;
      } else if (f.type === 'textarea') {
        control = `<textarea id="${id}" name="${escapeHtml(f.name)}" class="textarea" placeholder="${escapeHtml(f.placeholder || '')}" ${req} ${auto}>${escapeHtml(f.value ?? '')}</textarea>`;
      } else if (f.type === 'checkbox') {
        return `<label class="row" style="gap: 8px; cursor: pointer; font-size: 13px;"><input id="${id}" type="checkbox" name="${escapeHtml(f.name)}" ${f.checked ? 'checked' : ''} /> <span>${escapeHtml(f.label)}</span></label>`;
      } else {
        control = `<input id="${id}" name="${escapeHtml(f.name)}" type="${escapeHtml(f.type || 'text')}" class="input" value="${escapeHtml(f.value ?? '')}" placeholder="${escapeHtml(f.placeholder || '')}" ${req} ${auto} />`;
      }
      const presets = (f.presets || []).length
        ? `<div class="preset-chips">${f.presets.map((p) => `<button type="button" class="chip-btn" data-target="${id}" data-val="${escapeHtml(p)}">${escapeHtml(p)}</button>`).join('')}</div>`
        : '';
      return `<div class="form-field"><label class="form-label" for="${id}">${escapeHtml(f.label)}</label>${control}${presets}</div>`;
    })
    .join('');

  fieldsEl.querySelectorAll('.chip-btn').forEach((chip) => {
    chip.addEventListener('click', () => {
      const target = document.getElementById(chip.dataset.target);
      if (target) {
        target.value = chip.dataset.val || '';
        target.focus();
      }
    });
  });

  return new Promise((resolve) => {
    const cleanup = () => {
      form.removeEventListener('submit', onSubmit);
      cancelBtn.removeEventListener('click', onCancel);
      dlg.removeEventListener('close', onClose);
    };
    const onSubmit = (e) => {
      e.preventDefault();
      const result = {};
      for (const f of fields) {
        const el = document.getElementById(`ff_${f.name}`);
        if (!el) continue;
        result[f.name] = f.type === 'checkbox' ? Boolean(el.checked) : el.value;
      }
      cleanup();
      dlg.close('ok');
      resolve(result);
    };
    const onCancel = () => { cleanup(); dlg.close(''); resolve(null); };
    const onClose = () => { cleanup(); dlg.returnValue = ''; resolve(null); };

    form.addEventListener('submit', onSubmit);
    cancelBtn.addEventListener('click', onCancel);
    dlg.addEventListener('close', onClose);
    dlg.showModal();
  });
}

export function openDebugDialog(title, text) {
  const dlg = document.getElementById('debugDialog');
  document.getElementById('debugDialogTitle').textContent = title || '排错定位快照';
  const ta = document.getElementById('debugDialogText');
  ta.value = text || '';
  const copyBtn = document.getElementById('copyDebugDialogBtn');
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(ta.value);
      showToast('已复制到剪贴板', 'success');
      dlg.close('');
    } catch {
      ta.select();
      document.execCommand('copy');
      showToast('已复制', 'success');
    }
  };
  dlg.showModal();
  ta.focus();
}

export async function copyTextOrOpenModal(text, title, triggerBtn = null) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      if (triggerBtn) {
        const old = triggerBtn.textContent;
        triggerBtn.textContent = '已复制';
        setTimeout(() => { triggerBtn.textContent = old; }, 1600);
      }
      showToast('排错快照已复制到剪贴板', 'success');
      return;
    }
  } catch {}
  openDebugDialog(title, text);
}

export async function openMermaidDialog() {
  const dlg = document.getElementById('mermaidDialog');
  const ta = document.getElementById('mermaidSourceText');
  const copyBtn = document.getElementById('copyMermaidBtn');
  ta.value = '正在加载 LangGraph StateGraph 拓扑...';
  dlg.showModal();
  try {
    const res = await apiFetch('/api/graph/mermaid');
    ta.value = await res.text();
  } catch (err) {
    ta.value = `加载失败：${err.message}`;
  }
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(ta.value);
      showToast('Mermaid 拓扑源码已复制', 'success');
    } catch {
      ta.select();
      document.execCommand('copy');
    }
  };
}

export async function openAuditDiagnosisDialog(productId, onMutated = null) {
  const dlg = document.getElementById('auditDiagnosisDialog');
  const titleEl = document.getElementById('auditDiagTitle');
  const bodyEl = document.getElementById('auditDiagBody');
  titleEl.textContent = `商品审核诊断 · ${productId}`;
  bodyEl.innerHTML = '<div class="hint">正在聚合微信审核记录、类目校验、受限场景与合规质检...</div>';
  dlg.showModal();

  async function renderDiagnosis() {
    try {
      const res = await apiFetch(`/api/staff/products/${encodeURIComponent(productId)}/audit-diagnosis`);
      const d = await res.json();
      const wh = d.webhook_health || {};
      const causes = d.suspected_causes || [];
      const actions = d.recommended_actions || [];
      const hist = d.audit_history || [];

      const confBadge = (c) => {
        if (c === 'high') return '<span class="badge danger"><span class="status-dot"></span>高置信度</span>';
        if (c === 'medium') return '<span class="badge warn"><span class="status-dot"></span>中置信度</span>';
        return '<span class="badge info"><span class="status-dot"></span>提示</span>';
      };

      bodyEl.innerHTML = `
        <div class="sub-card">
          <div class="row-between">
            <strong>${escapeHtml(d.title || productId)}</strong>
            <span class="badge ${Number(d.edit_status) === 3 ? 'danger' : 'ok'}">${escapeHtml(d.sale_status || '')} · ${escapeHtml(d.edit_status_text || '')}</span>
          </div>
          <div class="hint">类目 ID: <code>${escapeHtml(d.cat_id || '-')}</code> ｜ 主图: ${Number(d.head_imgs_count || 0)} 张</div>
        </div>
        ${wh.webhook_warning ? `<div class="alert-banner"><span>⚠️ ${escapeHtml(wh.webhook_warning)}</span></div>` : ''}
        <div class="stack" style="gap: 6px;">
          <strong style="font-size: 13px;">疑似原因分析 (${causes.length})</strong>
          ${causes.length
            ? causes.map((c) => `
              <div class="sub-card">
                <div class="row-between">
                  <strong>${escapeHtml(c.source || '')}</strong>
                  ${confBadge(c.confidence)}
                </div>
                <div>${escapeHtml(c.detail || '')}</div>
                <div class="hint" style="color: var(--brand-text);">建议：${escapeHtml(c.suggestion || '')}</div>
              </div>
            `).join('')
            : '<div class="empty-state">暂未命中自动原因，建议核对微信后台驳回原文并在下方补录。</div>'}
        </div>
        ${actions.length ? `
          <div class="stack" style="gap: 4px;">
            <strong style="font-size: 13px;">推荐整改动作</strong>
            <ul style="margin: 0; padding-inline-start: 18px; font-size: 12.5px;">
              ${actions.map((a) => `<li>${escapeHtml(a)}</li>`).join('')}
            </ul>
          </div>
        ` : ''}
        ${hist.length ? `
          <div class="stack" style="gap: 4px;">
            <strong style="font-size: 13px;">历史审核记录 (${hist.length})</strong>
            ${hist.map((h) => `<div class="sub-card"><div class="row-between"><span>${escapeHtml(h.event_type)}</span><span class="hint">${escapeHtml(h.created_at || '')}</span></div><div>${escapeHtml(h.reason || '')}</div></div>`).join('')}
          </div>
        ` : ''}
        <form id="manualAuditNoteForm" class="sub-card" style="gap: 8px;">
          <strong style="font-size: 12.5px;">手动补录微信后台驳回原因（立即生成针对性修复建议）</strong>
          <div class="input-row">
            <input id="manualAuditNoteInput" class="input" placeholder="粘贴微信小店后台审核失败原文，如：缺少CCC认证..." required />
            <button type="submit" class="btn btn-sm btn-primary">补录并重诊</button>
          </div>
        </form>
      `;

      const noteForm = document.getElementById('manualAuditNoteForm');
      if (noteForm) {
        noteForm.addEventListener('submit', async (e) => {
          e.preventDefault();
          const reason = document.getElementById('manualAuditNoteInput').value.trim();
          if (!reason) return;
          try {
            await apiFetch(`/api/staff/products/${encodeURIComponent(productId)}/audit-note`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ reason }),
            });
            showToast('已记录审核原因并刷新诊断', 'success');
            await renderDiagnosis();
            if (onMutated) onMutated();
          } catch (err) {
            showToast('补录失败：' + err.message, 'error');
          }
        });
      }
    } catch (err) {
      bodyEl.innerHTML = `<div class="empty-state" style="color: var(--danger);">诊断失败：${escapeHtml(err.message)}</div>`;
    }
  }

  await renderDiagnosis();
}
