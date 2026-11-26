import type { Params } from '@/core/types';

/** Defensive numeric param read (finite check + optional clamp). */
export function num(p: Params | undefined | null, key: string, fallback: number, min = -Infinity, max = Infinity): number {
  const v = p ? p[key] : undefined;
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : NaN;
  const r = Number.isFinite(n) ? n : fallback;
  return Math.min(max, Math.max(min, r));
}

/** First present numeric key among several aliases. */
export function numAny(p: Params | undefined | null, keys: readonly string[], fallback: number, min = -Infinity, max = Infinity): number {
  if (p) {
    for (const k of keys) {
      const v = p[k];
      if (typeof v === 'number' && Number.isFinite(v)) return Math.min(max, Math.max(min, v));
    }
  }
  return Math.min(max, Math.max(min, fallback));
}

export function bool(p: Params | undefined | null, key: string, fallback: boolean): boolean {
  const v = p ? p[key] : undefined;
  if (typeof v === 'boolean') return v;
  if (typeof v === 'number') return v !== 0;
  if (v === 'true') return true;
  if (v === 'false') return false;
  return fallback;
}

export function str(p: Params | undefined | null, key: string, fallback: string): string {
  const v = p ? p[key] : undefined;
  return typeof v === 'string' && v.length > 0 ? v : fallback;
}

export const clamp = (x: number, a: number, b: number): number => (x < a ? a : x > b ? b : x);
export const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const smoothstep = (a: number, b: number, x: number): number => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
