import { useSyncExternalStore } from 'react';

/**
 * HUD colour theme. The choice lives on <html data-theme>; index.html sets it before first paint
 * (stored choice, else the OS preference) so there is no flash. The 3D stage colour is a separate
 * choice (./stage.ts) whose 'auto' setting follows this theme.
 */
export type ThemeMode = 'dark' | 'light';

const KEY = 'lb-theme';
const listeners = new Set<() => void>();

function read(): ThemeMode {
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
}

export function setThemeMode(mode: ThemeMode): void {
  document.documentElement.dataset.theme = mode;
  // Browser chrome (mobile address bar) follows the HUD background.
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', mode === 'light' ? '#f0f0ee' : '#161c1a');
  try {
    localStorage.setItem(KEY, mode);
  } catch {
    /* private mode / blocked storage: the choice just doesn't persist */
  }
  listeners.forEach((l) => l());
}

export function useThemeMode(): ThemeMode {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    read,
    () => 'dark',
  );
}

/**
 * A data colour (THEME hex or module colour) adjusted for the current theme, for inline styles.
 * Identity in dark; darker and slightly richer in light (via --tone-l / --tone-c in index.css),
 * keeping the hue. CSS-only, so a theme switch needs no re-render.
 */
export function tone(hex: string): string {
  return `oklch(from ${hex} calc(l * var(--tone-l)) calc(c * var(--tone-c)) h)`;
}
