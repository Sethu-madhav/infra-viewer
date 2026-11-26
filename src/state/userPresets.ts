import type { Preset } from '@/data/presets';
import { sanitizeConfig } from './sanitize';

/** User-added presets (e.g. imported from Hugging Face), persisted per browser. */
const KEY = 'latentblocks.userPresets.v1';

export function loadUserPresets(): Preset[] {
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(KEY) ?? '[]');
    if (!Array.isArray(raw)) return [];
    return raw.flatMap((p): Preset[] => {
      if (typeof p !== 'object' || p === null) return [];
      const { id, name, description, config } = p as Record<string, unknown>;
      if (typeof id !== 'string' || typeof name !== 'string') return [];
      return [{ id, name, description: typeof description === 'string' ? description : '', config: sanitizeConfig(config).config }];
    });
  } catch {
    return [];
  }
}

export function saveUserPresets(presets: Preset[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(presets.map(({ id, name, description, config }) => ({ id, name, description, config }))));
  } catch {
    // Storage unavailable (private mode / quota) — presets live for this session only.
  }
}
