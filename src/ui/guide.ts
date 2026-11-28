import { useSyncExternalStore } from 'react';

/**
 * The field guide (controls card). Shown once on a first visit, then only on request: the top-bar
 * help button and the `?` key toggle it. The "seen" flag lives in localStorage; when storage is
 * blocked the guide simply shows on each load.
 */
const KEY = 'lb-guide-seen';
const listeners = new Set<() => void>();

function seen(): boolean {
  try {
    return localStorage.getItem(KEY) === '1';
  } catch {
    return false;
  }
}

let open = typeof window !== 'undefined' && !seen();

function emit() {
  listeners.forEach((l) => l());
}

export function setGuideOpen(next: boolean): void {
  if (next === open) return;
  open = next;
  if (!next) {
    try {
      localStorage.setItem(KEY, '1');
    } catch {
      /* storage blocked: the guide returns next visit */
    }
  }
  emit();
}

export function toggleGuide(): void {
  setGuideOpen(!open);
}

export function useGuideOpen(): boolean {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => open,
    () => false,
  );
}
