const ADMIN_TOKEN = new URLSearchParams(window.location.search).get('token') || '';
export const BASE_TITLE = '微信小店智能客服与运营工作台 · v1.2.1';
let _reloadingOn401 = false;

export const renderSig = {};
let sharedAudioCtx = null;
let soundEnabled = true;

export function isSoundEnabled() {
  return soundEnabled;
}

export function setSoundEnabled(val) {
  soundEnabled = Boolean(val);
}

export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function safeRoleClass(role) {
  return role === 'buyer' || role === 'human_staff' || role === 'ai' ? role : 'ai';
}

export function safeStateClass(state) {
  return state === 'AI_ACTIVE' || state === 'WAITING_APPROVAL' || state === 'HUMAN_HANDOFF'
    ? state
    : 'AI_ACTIVE';
}

export function stateLabel(state) {
  if (state === 'AI_ACTIVE') return 'AI托管中';
  if (state === 'WAITING_APPROVAL') return '等待审批';
  if (state === 'HUMAN_HANDOFF') return '人工接管';
  return state || '未知';
}

export function fmtSec(ms) {
  return `${((Number(ms) || 0) / 1000).toFixed(2)}s`;
}

export function renderSafeMarkdown(md) {
  const escaped = escapeHtml(md || '');
  const lines = escaped.split(/\r?\n/);
  const out = [];
  let inList = false;

  const formatInline = (text) =>
    text
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) {
        out.push('</ul>');
        inList = false;
      }
      continue;
    }
    if (line.startsWith('### ')) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<h4>${formatInline(line.slice(4))}</h4>`);
    } else if (line.startsWith('## ')) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<h3>${formatInline(line.slice(3))}</h3>`);
    } else if (line.startsWith('# ')) {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<h2>${formatInline(line.slice(2))}</h2>`);
    } else if (/^[-•*]\s+/.test(line)) {
      if (!inList) {
        out.push('<ul>');
        inList = true;
      }
      out.push(`<li>${formatInline(line.replace(/^[-•*]\s+/, ''))}</li>`);
    } else {
      if (inList) { out.push('</ul>'); inList = false; }
      out.push(`<p>${formatInline(line)}</p>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('');
}

export function showToast(message, type = 'info', duration = 4200) {
  const stack = document.getElementById('toastStack');
  if (!stack) return;
  const item = document.createElement('div');
  item.className = `toast-item ${type}`;
  const iconMap = { error: '⚠️', warn: '🔔', success: '✅', info: 'ℹ️' };
  const icon = iconMap[type] || 'ℹ️';
  item.innerHTML = `
    <span aria-hidden="true">${icon}</span>
    <span class="toast-msg">${escapeHtml(message)}</span>
    <button type="button" class="btn btn-xs btn-ghost" aria-label="关闭通知">✕</button>
  `;
  const closeBtn = item.querySelector('button');
  const remove = () => item.remove();
  if (closeBtn) closeBtn.addEventListener('click', remove);
  stack.appendChild(item);
  if (duration > 0) setTimeout(remove, duration);
}

function parseErrorDetail(detail) {
  if (!detail) return '';
  if (typeof detail === 'string') return detail;
  if (typeof detail === 'object') {
    const parts = [];
    if (detail.errmsg) parts.push(detail.errmsg);
    if (detail.reason) parts.push(detail.reason);
    if (Array.isArray(detail.issues) && detail.issues.length) {
      parts.push(detail.issues.map((i) => i.suggestion || i.matched || i.rule).filter(Boolean).join('；'));
    }
    return parts.join('：') || JSON.stringify(detail);
  }
  return String(detail);
}

export async function apiFetch(url, options = {}) {
  const headers = Object.assign({}, options.headers || {});
  if (ADMIN_TOKEN) headers['X-Admin-Token'] = ADMIN_TOKEN;
  const res = await fetch(url, Object.assign({}, options, { headers }));
  if (!res.ok) {
    if (res.status === 401 && !_reloadingOn401) {
      _reloadingOn401 = true;
      window.location.reload();
      throw new Error('登录已过期，正在跳转登录页...');
    }
    let detail = `HTTP ${res.status}`;
    try {
      const errJson = await res.json();
      if (errJson && errJson.detail) detail = parseErrorDetail(errJson.detail) || detail;
    } catch {}
    throw new Error(detail);
  }
  return res;
}

export function ensureAudioCtx() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!sharedAudioCtx) sharedAudioCtx = new AudioCtx();
  if (sharedAudioCtx.state === 'suspended') {
    sharedAudioCtx.resume().catch(() => {});
  }
  return sharedAudioCtx;
}

document.addEventListener('click', () => { ensureAudioCtx(); }, { once: true });

export function playToneSequence(freqs, type = 'sine', peak = 0.14, step = 0.14) {
  if (!soundEnabled) return;
  try {
    const ctx = ensureAudioCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    freqs.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now + i * step);
      gain.gain.setValueAtTime(0.001, now + i * step);
      gain.gain.exponentialRampToValueAtTime(peak, now + i * step + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + i * step + 0.28);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + i * step);
      osc.stop(now + i * step + 0.31);
    });
  } catch {}
}

export function playHandoffTone() {
  playToneSequence([880, 1174.66], 'sine', 0.14, 0.14);
}

export function playApprovalTone() {
  playToneSequence([880, 1174.66, 1567.98], 'triangle', 0.18, 0.13);
}

export function sendDesktopNotify(title, body, onClick) {
  try {
    if ('Notification' in window && Notification.permission === 'granted') {
      const n = new Notification(title, { body });
      n.onclick = () => {
        window.focus();
        if (onClick) onClick();
        n.close();
      };
    }
  } catch {}
}
