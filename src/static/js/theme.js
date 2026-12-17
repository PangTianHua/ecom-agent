const STORAGE_KEY = 'color-scheme';

function getSystemScheme() {
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function getEffectiveScheme() {
  let stored = null;
  try {
    stored = localStorage.getItem(STORAGE_KEY);
  } catch {}
  if (stored === 'light' || stored === 'dark') return stored;
  return getSystemScheme();
}

function applyMeta(content) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute('content', content);
}

function updateToggleButton() {
  const btn = document.getElementById('themeToggleBtn');
  if (!btn) return;
  const eff = getEffectiveScheme();
  btn.textContent = eff === 'dark' ? '🌙' : '☀️';
  btn.setAttribute('aria-label', eff === 'dark' ? '切换为浅色模式' : '切换为深色模式');
  btn.setAttribute('title', eff === 'dark' ? '当前：深色模式（点击切为浅色）' : '当前：浅色模式（点击切为深色）');
}

export function initTheme() {
  const btn = document.getElementById('themeToggleBtn');
  updateToggleButton();

  if (btn) {
    btn.addEventListener('click', () => {
      const current = getEffectiveScheme();
      const target = current === 'dark' ? 'light' : 'dark';
      const system = getSystemScheme();
      try {
        if (target === system) {
          localStorage.removeItem(STORAGE_KEY);
          applyMeta('light dark');
        } else {
          localStorage.setItem(STORAGE_KEY, target);
          applyMeta(target);
        }
      } catch {
        applyMeta(target);
      }
      updateToggleButton();
    });
  }

  window.addEventListener('storage', (e) => {
    if (e.key === STORAGE_KEY) {
      const next = e.newValue === 'light' || e.newValue === 'dark' ? e.newValue : 'light dark';
      applyMeta(next);
      updateToggleButton();
    }
  });

  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    updateToggleButton();
  });
}
