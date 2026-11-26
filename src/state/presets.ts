import type { ArchConfig, ModuleSelection, SlotId } from '@/core/types';
import { SLOTS } from '@/core/slots';
import { registry } from '@/core/registry';
import { defaultsOf } from '@/core/defineModule';

export type { Preset as PresetLike } from '@/data/presets';
import type { Preset } from '@/data/presets';

import { PRESETS as DATA_PRESETS, DEFAULT_PRESET_ID as DATA_DEFAULT, AB_DEMO } from '@/data/presets';

export { AB_DEMO };

/** Module selection for a slot from registry defaults (slot default id, else first sibling). */
export function defaultSelection(slot: SlotId): ModuleSelection {
  const def = SLOTS.find((s) => s.id === slot)!;
  const m = registry.get(def.defaultModuleId) ?? registry.forSlot(slot)[0];
  if (!m) return { moduleId: def.defaultModuleId, params: {} };
  return { moduleId: m.meta.id, params: defaultsOf(m.schema) };
}

/** Llama-3-8B-ish config built purely from slot defaults — used only when presets are missing. */
export function fallbackConfig(): ArchConfig {
  const slots = {} as Record<SlotId, ModuleSelection>;
  for (const s of SLOTS) slots[s.id] = defaultSelection(s.id);
  return {
    version: 1,
    name: 'Default (8B-class)',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 15e12 },
    slots,
  };
}

export const PRESETS: Preset[] =
  DATA_PRESETS.length > 0
    ? DATA_PRESETS
    : [{ id: 'default', name: 'Default (8B-class)', description: 'Fallback configuration from slot defaults.', config: fallbackConfig() }];

export const DEFAULT_PRESET_ID: string = PRESETS.some((p) => p.id === DATA_DEFAULT) ? DATA_DEFAULT : PRESETS[0]!.id;

export function getPreset(id: string): Preset | undefined {
  return PRESETS.find((p) => p.id === id);
}
