import { useSyncExternalStore } from 'react';

/**
 * `prefers-reduced-motion`, readable every frame without allocating (`reducedMotion()`) and as a
 * React hook. False where matchMedia is unavailable (tests, SSR).
 */
const mql: MediaQueryList | null = typeof window !== 'undefined' && typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;

export function reducedMotion(): boolean {
  return mql?.matches ?? false;
}

function subscribe(l: () => void): () => void {
  if (!mql) return () => {};
  mql.addEventListener('change', l);
  return () => mql.removeEventListener('change', l);
}

export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribe, reducedMotion, () => false);
}
