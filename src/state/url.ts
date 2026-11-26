import type { ArchConfig, ZoomLevel } from '@/core/types';

export interface SharedState {
  a: ArchConfig;
  b?: ArchConfig;
  ab: 'off' | 'split' | 'ghost';
  zoom: ZoomLevel;
}

const ZOOMS: ZoomLevel[] = ['cluster', 'stack', 'layer', 'micro'];
const AB = ['off', 'split', 'ghost'] as const;

export function toBase64Url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]!);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function fromBase64Url(b64: string): string {
  const s = b64.replace(/-/g, '+').replace(/_/g, '/');
  const bin = atob(s + '='.repeat((4 - (s.length % 4)) % 4));
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

export function encodeShared(s: SharedState): string {
  return toBase64Url(JSON.stringify(s));
}

/** Returns the raw (unsanitised) shared state or null. Callers must sanitise configs. */
export function decodeShared(hash: string): { a: unknown; b?: unknown; ab: SharedState['ab']; zoom: ZoomLevel } | null {
  const h = hash.replace(/^#/, '').replace(/^s=/, '');
  if (!h) return null;
  try {
    const obj = JSON.parse(fromBase64Url(h)) as Record<string, unknown>;
    if (!obj || typeof obj !== 'object' || !obj.a) return null;
    return {
      a: obj.a,
      b: obj.b,
      ab: AB.includes(obj.ab as SharedState['ab']) ? (obj.ab as SharedState['ab']) : 'off',
      zoom: ZOOMS.includes(obj.zoom as ZoomLevel) ? (obj.zoom as ZoomLevel) : 'layer',
    };
  } catch {
    return null;
  }
}

/** Accepts either a bare ArchConfig or an exported {a, b?, ab, zoom} bundle. */
export function parseImported(text: string): { a: unknown; b?: unknown; ab?: SharedState['ab']; zoom?: ZoomLevel } | null {
  const trimmed = text.trim();
  try {
    const obj = JSON.parse(trimmed) as Record<string, unknown>;
    if (obj && typeof obj === 'object') {
      if ('a' in obj) {
        return {
          a: obj.a,
          b: obj.b,
          ab: AB.includes(obj.ab as SharedState['ab']) ? (obj.ab as SharedState['ab']) : undefined,
          zoom: ZOOMS.includes(obj.zoom as ZoomLevel) ? (obj.zoom as ZoomLevel) : undefined,
        };
      }
      if ('slots' in obj || 'model' in obj) return { a: obj };
    }
  } catch {
    // maybe a share URL / hash
    const idx = trimmed.indexOf('#');
    const d = decodeShared(idx >= 0 ? trimmed.slice(idx) : trimmed);
    if (d) return d;
  }
  return null;
}

export function downloadJson(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
