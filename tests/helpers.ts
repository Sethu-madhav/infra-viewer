import type { ArchConfig, Params, SlotId } from '@/core/types';
import { registry } from '@/core/registry';
import { carryOverParams } from '@/core/defineModule';
import { cloneConfig, presetById } from '@/data/presets';
import { simulate } from '@/engine/simulate';

export function presetConfig(id: string): ArchConfig {
  const p = presetById(id);
  if (!p) throw new Error(`missing preset ${id}`);
  return cloneConfig(p.config);
}

/** Hot-swap a slot the way the UI does: carry over params with matching key & type, then override. */
export function swap(config: ArchConfig, slot: SlotId, moduleId: string, overrides: Params = {}): ArchConfig {
  const next = cloneConfig(config);
  const mod = registry.require(moduleId);
  next.slots[slot] = { moduleId, params: { ...carryOverParams(mod.schema, config.slots[slot].params), ...overrides } };
  return next;
}

export function run(id: string) {
  return simulate(presetConfig(id));
}

/** Paths of every non-finite number reachable from `value` (skips the echoed config/context objects' functions). */
export function nonFinitePaths(value: unknown, path = '$', seen = new Set<object>()): string[] {
  if (typeof value === 'number') return Number.isFinite(value) ? [] : [path];
  if (value === null || typeof value !== 'object') return [];
  if (seen.has(value)) return [];
  seen.add(value);
  const out: string[] = [];
  for (const [k, v] of Object.entries(value)) out.push(...nonFinitePaths(v, `${path}.${k}`, seen));
  return out;
}

export const within = (actual: number, expected: number, relTol: number) => Math.abs(actual / expected - 1) <= relTol;
