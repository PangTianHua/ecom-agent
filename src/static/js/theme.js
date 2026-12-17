const STORAGE_KEY = 'color-scheme';

function getStoredScheme() {
  try {
    const s = localStorage.getItem(STORAGE_KEY);
    return s === 'dark' ? 'dark' : 'light';
  } catch {
    return 'light';
  }
}

function applyScheme(scheme) {
  const next = scheme === 'dark' ? 'dark' : 'light';
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute('content', next);

  const sw = document.getElementById('themeSwitch');
  if (sw) {
    sw.querySelectorAll('[data-theme]').forEach((btn) => {
      const active = btn.dataset.theme === next;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', String(active));
    });
  }
}

export function initTheme() {
  applyScheme(getStoredScheme());

  const sw = document.getElementById('themeSwitch');
  if (sw) {
    sw.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-theme]');
      if (!btn) return;
      const target = btn.dataset.theme === 'dark' ? 'dark' : 'light';
      try {
        localStorage.setItem(STORAGE_KEY, target);
      } catch {}
      applyScheme(target);
    });
  }

  window.addEventListener('storage', (e) => {
    if (e.key === STORAGE_KEY) {
      applyScheme(e.newValue === 'dark' ? 'dark' : 'light');
    }
  });
}
