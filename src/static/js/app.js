import { isSoundEnabled, playApprovalTone, playHandoffTone, setSoundEnabled } from './api.js';
import { initDialogs } from './dialogs.js';
import { initTheme } from './theme.js';
import { initAnalyticsView, loadAnalytics } from './views/analytics.js';
import { initBuyerView, loadBuyerMessages, loadEvents } from './views/buyer.js';
import { initCommerceView, loadCommerceTab } from './views/commerce.js';
import { initKbView, loadKbDocs } from './views/kb.js';
import { initProductsView, loadStaffProducts, loadStagedStaffImages } from './views/products.js';
import { acknowledgeCurrentAlert, initStaffView, jumpToFirstAlert, loadStaffOverview } from './views/staff.js';

const VIEW_META = {
  staff: { title: '人工接管与审批台', subtitle: '会话接管、高危退款 HITL 审批、上门预约与长期记忆' },
  buyer: { title: '模拟买家沙盒', subtitle: '防抖合并、AST 算价、商品/订单/图片多模态与实时 LangGraph 审计流' },
  products: { title: '商品与审核中心', subtitle: '全状态商品管理、审核失败一键诊断与 AI 自然语言发品' },
  commerce: { title: '订单履约与营销', subtitle: '待发货订单、优惠券、限时抢购与 SKU 成本毛利底线' },
  kb: { title: '在线知识库 RAG', subtitle: 'FAQ 政策在线维护、增量向量同步与 Hybrid RRF / BM25 召回试测' },
  analytics: { title: '运营看板与 BI 大脑', subtitle: '核心 KPI、Token 与工具耗时统计、BI 简报巡检与 Eval 飞轮' },
};

let currentView = 'staff';
let pollTimer = null;
let isRefreshing = false;

function switchView(viewName, updateHash = true) {
  if (!VIEW_META[viewName]) viewName = 'staff';
  currentView = viewName;

  document.querySelectorAll('.nav-item[data-view]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === viewName);
  });
  document.querySelectorAll('.view-panel').forEach((panel) => {
    const active = panel.id === `view-${viewName}`;
    panel.classList.toggle('active', active);
    panel.hidden = !active;
  });

  const meta = VIEW_META[viewName];
  const titleEl = document.getElementById('topbarTitle');
  const subEl = document.getElementById('topbarSubtitle');
  if (titleEl) titleEl.textContent = meta.title;
  if (subEl) subEl.textContent = meta.subtitle;

  document.body.classList.remove('mobile-nav-open');
  if (updateHash && window.location.hash !== `#${viewName}`) {
    history.replaceState(null, '', `#${viewName}`);
  }

  refreshCurrentView(true);
}

async function refreshCurrentView(force = false) {
  if (isRefreshing && !force) return;
  isRefreshing = true;
  try {
    const jobs = [loadStaffOverview(force, switchView)];
    if (currentView === 'buyer') {
      jobs.push(loadBuyerMessages(force), loadEvents(force));
    } else if (currentView === 'products' && force) {
      jobs.push(loadStaffProducts(), loadStagedStaffImages());
    } else if (currentView === 'commerce' && force) {
      jobs.push(loadCommerceTab());
    } else if (currentView === 'kb' && force) {
      jobs.push(loadKbDocs());
    } else if (currentView === 'analytics' && force) {
      jobs.push(loadAnalytics());
    }
    await Promise.all(jobs);
  } catch {}
  finally {
    isRefreshing = false;
  }
}

function getPollIntervalMs() {
  const host = (window.location.hostname || '').toLowerCase();
  const isLocal =
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    host.endsWith('.local') ||
    host.startsWith('192.168.') ||
    host.startsWith('10.') ||
    /^172\.(1[6-9]|2\d|3[0-1])\./.test(host);
  return isLocal ? 2500 : 6000;
}

function scheduleNextPoll() {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => {
    if (!document.hidden) {
      await refreshCurrentView(false);
    }
    scheduleNextPoll();
  }, getPollIntervalMs());
}

function initChromeControls() {
  // Sidebar collapse persistence
  try {
    if (localStorage.getItem('sidebar-collapsed') === '1') {
      document.body.classList.add('sidebar-collapsed');
    }
  } catch {}

  document.getElementById('sidebarCollapseBtn')?.addEventListener('click', () => {
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    try { localStorage.setItem('sidebar-collapsed', collapsed ? '1' : '0'); } catch {}
  });

  document.getElementById('mobileMenuBtn')?.addEventListener('click', () => {
    document.body.classList.toggle('mobile-nav-open');
  });
  document.getElementById('sidebarBackdrop')?.addEventListener('click', () => {
    document.body.classList.remove('mobile-nav-open');
  });

  document.querySelectorAll('.nav-item[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
  });

  const soundBtn = document.getElementById('soundToggleBtn');
  soundBtn?.addEventListener('click', () => {
    const next = !isSoundEnabled();
    setSoundEnabled(next);
    soundBtn.textContent = next ? '🔔 提示音: 开' : '🔕 提示音: 关';
    if (next) {
      playHandoffTone();
      if ('Notification' in window && Notification.permission === 'default') {
        Notification.requestPermission().catch(() => {});
      }
    }
  });

  document.getElementById('testSoundBtn')?.addEventListener('click', () => {
    setSoundEnabled(true);
    if (soundBtn) soundBtn.textContent = '🔔 提示音: 开';
    playApprovalTone();
    if ('Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission().catch(() => {});
    }
  });

  document.getElementById('ackAlertBtn')?.addEventListener('click', acknowledgeCurrentAlert);
  document.getElementById('jumpAlertBtn')?.addEventListener('click', () => jumpToFirstAlert(switchView));
  document.getElementById('logoutBtn')?.addEventListener('click', async () => {
    try { await fetch('/api/auth/logout', { method: 'POST' }); } catch {}
    window.location.replace('/');
  });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) refreshCurrentView(false);
  });

  window.addEventListener('hashchange', () => {
    const h = window.location.hash.replace(/^#/, '');
    if (VIEW_META[h] && h !== currentView) switchView(h, false);
  });
}

initTheme();
initDialogs();
initChromeControls();
initStaffView();
initBuyerView();
initProductsView();
initCommerceView();
initKbView();
initAnalyticsView();

const initialHash = window.location.hash.replace(/^#/, '');
switchView(VIEW_META[initialHash] ? initialHash : 'staff', false);
scheduleNextPoll();
