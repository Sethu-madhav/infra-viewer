import type { LayerAnchors, SlotDef, SlotId } from './types';

/** Layer-dissection layout shared by the scene and every structural visual. */
export const LAYER_ANCHORS: LayerAnchors = {
  embeddingY: -8,
  posencY: -3.6,
  attentionY: 0,
  residual1Y: 3.7,
  ffnY: 7.4,
  residual2Y: 11.1,
  layerBottomY: -10,
  layerTopY: 13,
  blockHalfHeight: 2.6,
};

const A = LAYER_ANCHORS;
const DAIS_X = 12;

/**
 * Slot table. Policy slots resolve in `order` (hardware first so later policies can
 * read the accelerator; parallelism last so it can derive dp from gpuCount).
 */
export const SLOTS: readonly SlotDef[] = [
  { id: 'hardware', label: 'Accelerator', tier: 9, tierLabel: 'Hardware Cluster', phase: 'policy', order: 0, views: ['cluster'], layerAnchor: [0, 0, 0], defaultModuleId: 'h100' },
  { id: 'fabric', label: 'Scale-out Fabric', tier: 9, tierLabel: 'Hardware Cluster', phase: 'policy', order: 1, views: ['cluster'], layerAnchor: [0, 0, 0], defaultModuleId: 'ib-ndr' },
  { id: 'precision', label: 'Precision', tier: 6, tierLabel: 'Precision & Numerics', phase: 'policy', order: 2, views: ['layer'], layerAnchor: [DAIS_X, -6, 0], defaultModuleId: 'bf16' },
  { id: 'optimizer', label: 'Optimizer', tier: 7, tierLabel: 'Optimizer & Memory', phase: 'policy', order: 3, views: ['layer'], layerAnchor: [DAIS_X, -2, 0], defaultModuleId: 'adamw' },
  { id: 'recompute', label: 'Activation Checkpointing', tier: 7, tierLabel: 'Optimizer & Memory', phase: 'policy', order: 4, views: ['layer'], layerAnchor: [DAIS_X, 2, 0], defaultModuleId: 'recompute-selective' },
  { id: 'kernel', label: 'Attention Kernel', tier: 4, tierLabel: 'Attention Mechanism', phase: 'policy', order: 5, views: ['layer', 'micro'], layerAnchor: [0, A.attentionY, 0], defaultModuleId: 'flash-attention' },
  { id: 'parallelism', label: 'Parallelism', tier: 8, tierLabel: 'Parallelism Strategy', phase: 'policy', order: 6, views: ['layer'], layerAnchor: [DAIS_X, 6, 0], defaultModuleId: 'zero1' },
  { id: 'embedding', label: 'Embedding & LM Head', tier: 1, tierLabel: 'Input & Embedding', phase: 'structure', order: 10, views: ['layer'], layerAnchor: [0, A.embeddingY, 0], defaultModuleId: 'embedding' },
  { id: 'posenc', label: 'Positional Encoding', tier: 2, tierLabel: 'Positional Encoding', phase: 'structure', order: 11, views: ['layer', 'micro'], layerAnchor: [0, A.posencY, 0], defaultModuleId: 'rope' },
  { id: 'norm', label: 'Normalization', tier: 3, tierLabel: 'Normalization', phase: 'structure', order: 12, views: ['layer'], layerAnchor: [0, 0, 0], defaultModuleId: 'rmsnorm' },
  { id: 'attention', label: 'Attention', tier: 4, tierLabel: 'Attention Mechanism', phase: 'structure', order: 13, views: ['layer', 'micro'], layerAnchor: [0, A.attentionY, 0], defaultModuleId: 'gqa' },
  { id: 'ffn', label: 'FFN / MLP', tier: 5, tierLabel: 'FFN / MLP Layer', phase: 'structure', order: 14, views: ['layer', 'micro'], layerAnchor: [0, A.ffnY, 0], defaultModuleId: 'swiglu' },
] as const;

export const SLOT_IDS: readonly SlotId[] = SLOTS.map((s) => s.id);
export const POLICY_SLOTS = SLOTS.filter((s) => s.phase === 'policy').sort((a, b) => a.order - b.order);
export const STRUCTURE_SLOTS = SLOTS.filter((s) => s.phase === 'structure').sort((a, b) => a.order - b.order);

/** Slot order for UI (by taxonomy tier, then order). */
export const UI_SLOT_ORDER: readonly SlotDef[] = [...SLOTS].sort((a, b) => a.tier - b.tier || a.order - b.order);

export function slotDef(id: SlotId): SlotDef {
  const s = SLOTS.find((x) => x.id === id);
  if (!s) throw new Error(`Unknown slot ${id}`);
  return s;
}
