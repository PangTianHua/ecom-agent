import { apiFetch, escapeHtml, fmtSec, renderSig, safeRoleClass, showToast } from '../api.js';
import { confirmDialog, copyTextOrOpenModal, openFormDialog } from '../dialogs.js';

export function renderMessages(container, messages, force = false) {
  if (!container) return;
  const sigKey = 'msg_' + container.id;
  const sig = JSON.stringify(
    (messages || []).map((m) => [
      m.id,
      m.role,
      m.content,
      m.latency_ms,
      (m.tool_calls || []).length,
      (m.graph_trace || []).length,
    ]),
  );
  if (!force && renderSig[sigKey] === sig) return;
  renderSig[sigKey] = sig;

  const wasAtBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 48;
  if (!messages || !messages.length) {
    container.innerHTML = '<div class="empty-state">暂无对话记录，发一条消息试试吧。</div>';
    return;
  }

  container.innerHTML = messages
    .map((m) => {
      const roleCls = safeRoleClass(m.role);
      const roleName = roleCls === 'buyer' ? '买家' : roleCls === 'human_staff' ? '人工客服' : 'AI 客服';
      const safeId = Number(m.id) || 0;
      const timeStr = escapeHtml(String(m.created_at || '').slice(11, 19));
      const toolsHtml = (m.tool_calls || [])
        .map((t) => {
          const perm = t.permission ? ` [${String(t.permission).split('_')[0]}]` : '';
          return `<span class="badge purple">${escapeHtml(t.tool)}${escapeHtml(perm)}</span>`;
        })
        .join('');
      const durHtml = m.latency_ms ? `<span class="num">${fmtSec(m.latency_ms)}</span>` : '';
      const traceHtml =
        m.graph_trace && m.graph_trace.length
          ? `<details class="msg-trace"><summary>轨迹 (${m.graph_trace.length} 步)</summary><div class="msg-trace-body">${escapeHtml(m.graph_trace.join(' → '))}</div></details>`
          : '';

      return `
        <div class="msg-bubble ${roleCls}">
          <div>${escapeHtml(m.content)}</div>
          <div class="msg-meta">
            <span>#${safeId} · ${roleName} · ${timeStr}</span>
            ${durHtml}
            ${toolsHtml}
            <button type="button" class="msg-action-btn" data-msg-debug="${safeId}" title="导出排错快照">排错快照</button>
            <button type="button" class="msg-action-btn" data-msg-eval="${safeId}" title="脱敏沉淀为 Eval 回归用例">沉淀评测</button>
          </div>
          ${traceHtml}
        </div>
      `;
    })
    .join('');

  if (wasAtBottom) container.scrollTop = container.scrollHeight;
}

export function bindMessageContainerActions(container) {
  if (!container || container.dataset.actionsBound) return;
  container.dataset.actionsBound = '1';
  container.addEventListener('click', async (e) => {
    const debugBtn = e.target.closest('[data-msg-debug]');
    if (debugBtn) {
      const msgId = Number(debugBtn.dataset.msgDebug);
      try {
        const res = await apiFetch(`/api/debug/message/${msgId}`);
        const data = await res.json();
        await copyTextOrOpenModal(data.copy_text, `消息 #${msgId} 排错定位快照`, debugBtn);
      } catch (err) {
        showToast('导出排错快照失败：' + err.message, 'error');
      }
      return;
    }

    const evalBtn = e.target.closest('[data-msg-eval]');
    if (evalBtn) {
      const msgId = Number(evalBtn.dataset.msgEval);
      const formVal = await openFormDialog({
        title: `沉淀消息 #${msgId} 为 Eval 回归用例`,
        subtitle: '将自动脱敏并写入 data/custom_badcases.json。',
        submitText: '保存用例',
        fields: [
          { name: 'note', label: '期望备注（可选）', placeholder: '例如：大面积别墅报价不能直接转人工' },
          { name: 'must', label: '回复必须包含的关键词（逗号分隔，可选）', placeholder: '例如：上门勘察,按次' },
          { name: 'mustNot', label: '回复严禁出现的词（逗号分隔，可选）', placeholder: '例如：已转人工,99500' },
        ],
      });
      if (!formVal) return;
      try {
        await apiFetch(`/api/debug/message/${msgId}/promote-eval`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            category: 'presales_and_card',
            expected_must_contain: formVal.must.split(/[,，]/).map((s) => s.trim()).filter(Boolean),
            expected_must_not_contain: formVal.mustNot.split(/[,，]/).map((s) => s.trim()).filter(Boolean),
            note: formVal.note.trim(),
          }),
        });
        showToast(`消息 #${msgId} 已沉淀至 Eval 回归库`, 'success');
      } catch (err) {
        showToast('沉淀评测用例失败：' + err.message, 'error');
      }
    }
  });
}

export async function resetSessionFlow(buyerId, onDone) {
  if (!buyerId) return;
  const formVal = await openFormDialog({
    title: `归档并重置会话「${buyerId}」`,
    subtitle: '原消息将自动备份至 data/archives/，并切换到全新的 LangGraph 线程。',
    submitText: '确认归档重置',
    submitVariant: 'btn-danger-solid',
    fields: [
      {
        name: 'clear_long_term',
        label: '同时清空该客户的「长期业务偏好记忆」（彻底模拟全新客户）',
        type: 'checkbox',
        checked: false,
      },
    ],
  });
  if (!formVal) return;
  try {
    const res = await apiFetch(`/api/staff/sessions/${encodeURIComponent(buyerId)}/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clear_long_term: Boolean(formVal.clear_long_term) }),
    });
    const data = await res.json();
    showToast(
      `已归档 ${data.deleted_messages} 条消息，切换至线程 e${data.session.thread_epoch}`,
      'success',
    );
    if (onDone) await onDone();
  } catch (err) {
    showToast('归档重置失败：' + err.message, 'error');
  }
}

export { confirmDialog };
