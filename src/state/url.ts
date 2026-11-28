import type { ArchConfig, Params, ParamValue, ZoomLevel } from '@/core/types';
import { registry } from '@/core/registry';

export interface SharedState {
  a: ArchConfig;
  b?: ArchConfig;
  ab: 'off' | 'split' | 'ghost';
  zoom: ZoomLevel;
  /** Micro-kernel close-up subject (omitted from links at the default, 'attention'). */
  micro?: MicroSlotId;
  /** Bottleneck heatmap on (omitted from links when off). */
  heat?: boolean;
}

/** Mirrors `MicroSlot` in the store (kept here so url.ts stays free of store imports). */
export type MicroSlotId = 'embedding' | 'posenc' | 'norm' | 'attention' | 'kernel' | 'ffn';
const MICROS: readonly MicroSlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn'];
const microOf = (v: unknown): MicroSlotId | undefined => (MICROS.includes(v as MicroSlotId) ? (v as MicroSlotId) : undefined);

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

/** Drop params equal to the module's schema default (sanitizeConfig refills them on decode). */
export function compactConfig(cfg: ArchConfig): unknown {
  const slots: Record<string, { moduleId: string; params?: Params }> = {};
  for (const [slot, sel] of Object.entries(cfg.slots)) {
    const schema = registry.get(sel.moduleId)?.schema;
    const params: Record<string, ParamValue> = {};
    for (const [k, v] of Object.entries(sel.params)) if (!schema || schema[k]?.default !== v) params[k] = v;
    slots[slot] = Object.keys(params).length ? { moduleId: sel.moduleId, params } : { moduleId: sel.moduleId };
  }
  return { ...cfg, slots };
}

/**
 * Compact share-link encoding: params at their defaults are stripped, `b` is only present while A/B
 * is on, and `ab` / `zoom` are omitted at their defaults ('off' / 'layer'). `decodeShared` reads both
 * this and the older full form, so existing links keep working.
 */
export function encodeSharedCompact(s: SharedState): string {
  const out: Record<string, unknown> = { a: compactConfig(s.a) };
  if (s.ab !== 'off' && s.b) out.b = compactConfig(s.b);
  if (s.ab !== 'off') out.ab = s.ab;
  if (s.zoom !== 'layer') out.zoom = s.zoom;
  if (s.micro && s.micro !== 'attention') out.micro = s.micro;
  if (s.heat === true) out.heat = true;
  return toBase64Url(JSON.stringify(out));
}

/** Returns the raw (unsanitised) shared state or null. Callers must sanitise configs. */
export function decodeShared(hash: string): { a: unknown; b?: unknown; ab: SharedState['ab']; zoom: ZoomLevel; micro?: MicroSlotId; heat?: boolean } | null {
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
      micro: microOf(obj.micro) ?? 'attention',
      heat: obj.heat === true,
    };
  } catch {
    return null;
  }
}

/** Accepts either a bare ArchConfig or an exported {a, b?, ab, zoom} bundle. */
export function parseImported(text: string): { a: unknown; b?: unknown; ab?: SharedState['ab']; zoom?: ZoomLevel; micro?: MicroSlotId; heat?: boolean } | null {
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
          micro: microOf(obj.micro),
          heat: typeof obj.heat === 'boolean' ? obj.heat : undefined,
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
