import type { ArchConfig, ModelDims, ModuleSelection, Params, SlotId, TrainingConfig } from '@/core/types';
import { SLOTS } from '@/core/slots';
import { registry } from '@/core/registry';
import { normalizeParams } from '@/core/defineModule';
import { defaultSelection, fallbackConfig } from './presets';

function num(v: unknown, fallback: number, min: number, max: number, int = true): number {
  let n = typeof v === 'number' && Number.isFinite(v) ? v : fallback;
  n = Math.min(max, Math.max(min, n));
  return int ? Math.round(n) : n;
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/**
 * Validate an untrusted config (URL hash / imported JSON). Unknown module ids fall back to the
 * slot default (reported in `warnings`), params are normalised against the module schema.
 */
export function sanitizeConfig(raw: unknown): { config: ArchConfig; warnings: string[] } {
  const warnings: string[] = [];
  const base = fallbackConfig();
  if (!isObj(raw)) return { config: base, warnings: ['Config was not an object — using defaults.'] };

  const m = isObj(raw.model) ? raw.model : {};
  const model: ModelDims = {
    nLayers: num(m.nLayers, base.model.nLayers, 1, 512),
    dModel: num(m.dModel, base.model.dModel, 64, 65536),
    nHeads: num(m.nHeads, base.model.nHeads, 1, 1024),
    headDim: num(m.headDim, base.model.headDim, 8, 1024),
  };
  // Looped / recurrent-depth fields are attached only for a real loop, so plain configs keep exactly
  // the four base keys (no `undefined` properties) and round-trip unchanged.
  if (typeof m.loopPasses === 'number' && Number.isFinite(m.loopPasses) && Math.round(m.loopPasses) > 1) {
    const loopPasses = num(m.loopPasses, 2, 2, 64);
    const loopStart = num(m.loopStart, 0, 0, model.nLayers);
    model.loopStart = loopStart;
    model.loopEnd = num(m.loopEnd, model.nLayers, loopStart, model.nLayers);
    model.loopPasses = loopPasses;
    if (typeof m.backpropPasses === 'number' && Number.isFinite(m.backpropPasses)) model.backpropPasses = num(m.backpropPasses, loopPasses, 1, loopPasses);
    if (typeof m.shareLoopKv === 'boolean') model.shareLoopKv = m.shareLoopKv;
  }
  const t = isObj(raw.training) ? raw.training : {};
  const training: TrainingConfig = {
    seqLen: num(t.seqLen, base.training.seqLen, 128, 4_194_304),
    globalBatchSeqs: num(t.globalBatchSeqs, base.training.globalBatchSeqs, 1, 1_048_576),
    microBatchSeqs: num(t.microBatchSeqs, base.training.microBatchSeqs, 1, 4096),
    totalTokens: num(t.totalTokens, base.training.totalTokens, 1e6, 1e16, false),
  };

  const rawSlots = isObj(raw.slots) ? raw.slots : {};
  const slots = {} as Record<SlotId, ModuleSelection>;
  for (const s of SLOTS) {
    const sel = rawSlots[s.id];
    const siblings = registry.forSlot(s.id);
    const moduleId = isObj(sel) && typeof sel.moduleId === 'string' ? sel.moduleId : undefined;
    const params = (isObj(sel) && isObj(sel.params) ? sel.params : {}) as Params;
    const mod = moduleId ? registry.get(moduleId) : undefined;
    if (mod && mod.meta.slot === s.id) {
      slots[s.id] = { moduleId: mod.meta.id, params: normalizeParams(mod.schema, params) };
    } else if (siblings.length === 0) {
      // Registry not populated for this slot (dev) — keep whatever was given.
      slots[s.id] = { moduleId: moduleId ?? s.defaultModuleId, params };
    } else {
      if (moduleId) warnings.push(`Unknown ${s.label} module "${moduleId}" — using default.`);
      const d = defaultSelection(s.id);
      const dm = registry.get(d.moduleId);
      slots[s.id] = dm ? { moduleId: d.moduleId, params: normalizeParams(dm.schema, { ...d.params, ...params }) } : d;
    }
  }

  return {
    config: {
      version: 1,
      name: typeof raw.name === 'string' ? raw.name.slice(0, 80) : base.name,
      model,
      training,
      slots,
    },
    warnings,
  };
}
