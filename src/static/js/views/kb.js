import { apiFetch, escapeHtml, fmtSec, showToast } from '../api.js';
import { confirmDialog } from '../dialogs.js';

let kbDocsById = {};
let allKbDocs = [];
let editingKbId = '';
let kbQuery = '';
let kbCategory = 'all';

function renderKbList() {
  const el = document.getElementById('kbList');
  if (!el) return;

  const filtered = allKbDocs.filter((d) => {
    if (kbCategory !== 'all' && (d.category || '通用') !== kbCategory) return false;
    if (kbQuery) {
      const hay = `${d.id || ''} ${d.title || ''} ${d.content || ''} ${(d.tags || []).join(' ')}`.toLowerCase();
      if (!hay.includes(kbQuery)) return false;
    }
    return true;
  });

  if (!filtered.length) {
    el.innerHTML = '<div class="empty-state">暂无匹配知识库条目</div>';
    return;
  }

  el.innerHTML = filtered
    .map((d) => {
      const tagsHtml = (d.tags || []).map((t) => `<span class="pill-tag">${escapeHtml(t)}</span>`).join('');
      const did = escapeHtml(d.id);
      return `
        <div class="kb-card ${d.id === editingKbId ? 'active' : ''}">
          <div class="row-between">
            <strong style="font-size: 13.5px;">${escapeHtml(d.title)}</strong>
            <div class="row" style="gap: 5px;">
              <span class="badge info">${escapeHtml(d.category || '通用')}</span>
              <button type="button" class="btn btn-xs" data-kb-edit="${did}">编辑</button>
              <button type="button" class="btn btn-xs btn-danger" data-kb-del="${did}">删除</button>
            </div>
          </div>
          <div class="hint mono" style="font-size: 11px;">ID: ${did}</div>
          <div style="font-size: 12.5px; color: var(--text-secondary); line-height: 1.5;">${escapeHtml(d.content)}</div>
          ${tagsHtml ? `<div class="row" style="gap: 4px;">${tagsHtml}</div>` : ''}
        </div>
      `;
    })
    .join('');
}

export async function loadKbDocs() {
  try {
    const res = await apiFetch('/api/staff/kb');
    const data = await res.json();
    const modeTag = document.getElementById('kbModeTag');
    if (modeTag) modeTag.textContent = data.rag_mode || 'bm25';

    const quotaTag = document.getElementById('kbQuotaTag');
    const q = data.embed_quota || {};
    if (quotaTag) {
      if (!q.enabled) quotaTag.textContent = '纯 BM25 本地模式';
      else if (q.unlimited || q.quota_guarded === false) {
        quotaTag.textContent = q.circuit_open ? '本地向量 · 熔断降级中' : '本地向量 · 无限额度';
      } else {
        quotaTag.textContent = `云端额度: ${q.calls_used}/${q.calls_limit} 次/日`;
      }
    }

    allKbDocs = data.docs || [];
    kbDocsById = {};
    allKbDocs.forEach((d) => { kbDocsById[d.id] = d; });

    const catSel = document.getElementById('kbCategoryFilter');
    if (catSel) {
      const cats = Array.from(new Set(allKbDocs.map((d) => d.category || '通用'))).sort();
      const cur = catSel.value || 'all';
      catSel.innerHTML = '<option value="all">全部分类</option>' +
        cats.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');
      catSel.value = cats.includes(cur) ? cur : 'all';
      kbCategory = catSel.value;
    }

    renderKbList();
  } catch (err) {
    showToast('加载知识库失败：' + err.message, 'error');
  }
}

function resetKbForm() {
  editingKbId = '';
  document.getElementById('kbFormTitle').textContent = '新增知识库条目';
  const idEl = document.getElementById('kbDocId');
  idEl.value = '';
  idEl.disabled = false;
  document.getElementById('kbDocCategory').value = '服务说明';
  document.getElementById('kbDocTitle').value = '';
  document.getElementById('kbDocTags').value = '';
  document.getElementById('kbDocContent').value = '';
  document.getElementById('kbSaveHint').textContent = '';
  renderKbList();
}

export function initKbView() {
  document.getElementById('newKbBtn')?.addEventListener('click', resetKbForm);
  document.getElementById('resetKbFormBtn')?.addEventListener('click', resetKbForm);

  document.getElementById('kbSearchInput')?.addEventListener('input', (e) => {
    kbQuery = e.target.value.trim().toLowerCase();
    renderKbList();
  });

  document.getElementById('kbCategoryFilter')?.addEventListener('change', (e) => {
    kbCategory = e.target.value;
    renderKbList();
  });

  document.getElementById('kbList')?.addEventListener('click', async (e) => {
    const editBtn = e.target.closest('[data-kb-edit]');
    if (editBtn) {
      const id = editBtn.dataset.kbEdit;
      const doc = kbDocsById[id];
      if (!doc) return;
      editingKbId = id;
      document.getElementById('kbFormTitle').textContent = `编辑条目：${id}`;
      const idEl = document.getElementById('kbDocId');
      idEl.value = doc.id || '';
      idEl.disabled = true;
      document.getElementById('kbDocCategory').value = doc.category || '';
      document.getElementById('kbDocTitle').value = doc.title || '';
      document.getElementById('kbDocTags').value = (doc.tags || []).join(', ');
      document.getElementById('kbDocContent').value = doc.content || '';
      document.getElementById('kbSaveHint').textContent = '';
      renderKbList();
      return;
    }

    const delBtn = e.target.closest('[data-kb-del]');
    if (delBtn) {
      const id = delBtn.dataset.kbDel;
      const ok = await confirmDialog({
        title: '删除知识库条目',
        message: `确定删除知识库条目「${id}」吗？`,
        confirmText: '确认删除',
      });
      if (!ok) return;
      try {
        await apiFetch(`/api/staff/kb/${encodeURIComponent(id)}`, { method: 'DELETE' });
        showToast(`已删除条目 ${id}`, 'success');
        if (editingKbId === id) resetKbForm();
        await loadKbDocs();
      } catch (err) {
        showToast('删除失败：' + err.message, 'error');
      }
    }
  });

  document.getElementById('kbSaveBtn')?.addEventListener('click', async () => {
    const btn = document.getElementById('kbSaveBtn');
    const id = document.getElementById('kbDocId').value.trim();
    const title = document.getElementById('kbDocTitle').value.trim();
    const category = document.getElementById('kbDocCategory').value.trim() || '通用政策';
    const tags = document.getElementById('kbDocTags').value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
    const content = document.getElementById('kbDocContent').value.trim();
    if (!title || !content) {
      showToast('请填写知识库标题和正文内容', 'warn');
      return;
    }
    btn.disabled = true;
    try {
      const res = await apiFetch('/api/staff/kb', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id, title, category, tags, content }),
      });
      const data = await res.json();
      editingKbId = data.doc.id;
      const idEl = document.getElementById('kbDocId');
      idEl.value = data.doc.id;
      idEl.disabled = true;
      const sync = data.sync || {};
      let syncMsg = '已保存（BM25 实时生效）';
      if (sync.enabled) {
        if (sync.quota_exceeded) syncMsg = '已保存（云端配额已满，自动降级 BM25）';
        else if (sync.error) syncMsg = `已保存，向量同步失败（已降级 BM25）：${sync.error}`;
        else syncMsg = `已保存，增量同步 ${sync.synced} 条向量`;
      }
      document.getElementById('kbSaveHint').textContent = syncMsg;
      showToast(syncMsg, sync.error ? 'warn' : 'success');
      await loadKbDocs();
    } catch (err) {
      showToast('保存知识库失败：' + err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  });

  const runSearch = async () => {
    const q = document.getElementById('kbTestQuery').value.trim();
    const btn = document.getElementById('kbTestBtn');
    const box = document.getElementById('kbTestResults');
    if (!q) return;
    btn.disabled = true;
    try {
      const res = await apiFetch('/api/staff/kb/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, top_k: 3 }),
      });
      const data = await res.json();
      const hits = data.hits || [];
      if (!hits.length) {
        box.innerHTML = '<div class="empty-state">未召回匹配条目</div>';
        return;
      }
      box.innerHTML = `<div class="hint">检索模式：<strong>${escapeHtml(data.rag_mode)}</strong> ｜ 耗时：<strong class="num">${fmtSec(data.latency_ms)}</strong></div>` +
        hits.map((h, idx) => `
          <div class="sub-card">
            <div class="row-between">
              <strong>#${idx + 1} ${escapeHtml(h.title)}</strong>
              <span class="badge ok num">${escapeHtml(h.retrieval)} · score=${escapeHtml(h.score)}</span>
            </div>
            <div style="font-size: 12px; color: var(--text-secondary);">${escapeHtml(h.content)}</div>
          </div>
        `).join('');
      await loadKbDocs();
    } catch (err) {
      showToast('检索试测失败：' + err.message, 'error');
    } finally {
      btn.disabled = false;
    }
  };

  document.getElementById('kbTestBtn')?.addEventListener('click', runSearch);
  document.getElementById('kbTestQuery')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) runSearch();
  });
}
