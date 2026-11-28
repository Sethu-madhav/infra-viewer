import type { LayerAnchors, SlotDef, SlotId, Vec3 } from './types';

/**
 * Layer-dissection layout shared by the scene and every structural visual. The hero block reads
 * bottom → top: Embedding (input bookend) → [Attention bay, ⊕, FFN bay, ⊕] × N → final norm → LM
 * head (output bookend). The FFN bay sits a little higher than the attention bay's mirror so the
 * FFN fork clears the first ⊕ (and its post-norm collar), and `layerTopY` leaves room for the
 * layer-boundary bar between the last ⊕ and the final norm under the LM head.
 */
export const LAYER_ANCHORS: LayerAnchors = {
  embeddingY: -8,
  /** Embedding-side posenc dock (learned absolute positions add to the token embedding). */
  posencY: -5.85,
  attentionY: 0,
  residual1Y: 3.7,
  ffnY: 8.2,
  residual2Y: 11.9,
  layerBottomY: -10,
  layerTopY: 15.6,
  blockHalfHeight: 2.6,
};

const A = LAYER_ANCHORS;

/**
 * Training-runtime bench: a low stepped terrace in front of the layer plinth carrying the four
 * cross-cutting policy instruments side by side (not a second tower). Plinth top is `layerBottomY`,
 * the stage floor sits 1 below it; the bench top is a step lower than the plinth.
 */
export const RUNTIME_BENCH = {
  /** Bench top (each station's pad stands on it). */
  topY: A.layerBottomY - 0.45,
  /** Back edge (the layer plinth's front face) and front edge of the bench. */
  z0: 4.6,
  z1: 10.0,
  /** Station centre z and pad (puck) radius / height. */
  stationZ: 7.4,
  padR: 1.5,
  padH: 0.18,
  /** Station centre x, left → right. */
  stations: { precision: -7.9, recompute: -3.3, optimizer: 1.3, parallelism: 5.9 },
} as const;

export type BenchSlot = keyof typeof RUNTIME_BENCH.stations;
export const BENCH_SLOTS: readonly BenchSlot[] = ['precision', 'recompute', 'optimizer', 'parallelism'];

/** Policy glyphs' base sits 1.15 below their anchor (GLYPH_HALO.y in visuals/builders/glyphs.ts). */
const GLYPH_BASE_DROP = 1.15;
/** Glyph anchor y on the bench: glyph base flush with the top of its pad. */
export const BENCH_GLYPH_Y = RUNTIME_BENCH.topY + RUNTIME_BENCH.padH + GLYPH_BASE_DROP;

const bench = (slot: BenchSlot): Vec3 => [RUNTIME_BENCH.stations[slot], BENCH_GLYPH_Y, RUNTIME_BENCH.stationZ];

/* ───────────────────────── Positional-encoding docking ───────────────────────── */

/** Where a positional encoding acts in the block, and so where its visual docks. */
export type PosencDockKind = 'qk-wing' | 'score-board' | 'embedding';

export interface PosencDock {
  kind: PosencDockKind;
  /** Visual origin (layer-local). */
  anchor: Vec3;
  /** Uniform scale applied to the visual. */
  scale: number;
  /** Scaled half extents of the visual (x, z) and its scaled height above / below the anchor. */
  halfW: number;
  halfD: number;
  below: number;
  above: number;
  /** Top of the cradle the visual stands on (its plinth bottom). */
  cradleTop: number;
}

/** Every posenc visual stands on a plinth whose bottom is 0.82 below its origin (posenc.ts FLOOR). */
const POSENC_FLOOR = 0.82;
/** Unscaled half width / half depth / height above origin per posenc visual (measured, with margin). */
const POSENC_SIZE: Record<string, [number, number, number]> = {
  rope: [2.81, 0.8, 1.0],
  yarn: [2.85, 0.82, 1.02],
  nope: [2.32, 1.12, 0.2],
  alibi: [2.17, 1.62, 0.9],
  'learned-absolute': [2.72, 0.92, 1.08],
};
/** Attention plinth: half extent ±3, top at attentionY − blockHalfHeight + 0.35. */
const ATTN_PLINTH_HALF = 3;
export const ATTN_PLINTH_TOP = A.attentionY - A.blockHalfHeight + 0.35;
/** Inner edge of the posenc wing cradle (leaves room for the arm off the attention plinth). */
export const QK_WING_X0 = ATTN_PLINTH_HALF + 0.55;
/** ALiBi cradle inner edge: right of the layer frame's service post. */
export const SCORE_DOCK_X0 = 4.75;
export const SCORE_DOCK_Z = -3.0;

/**
 * Dock for a posenc module, by where it acts in a real Transformer:
 * - RoPE / YaRN rotate Q and K inside attention, and NoPE is a pass-through on that same input:
 *   a wing cradle bolted to the attention bay's right side, feeding the Q/K input.
 * - ALiBi adds a per-head linear bias to the attention scores: docked beside the kernel's score
 *   board behind the attention bay.
 * - Learned absolute positions add to the token embedding before layer 0: right above the
 *   embedding output, below the layer-boundary bar.
 */
export function posencDock(moduleId: string): PosencDock {
  const [hw, hd, up] = POSENC_SIZE[moduleId] ?? POSENC_SIZE.rope;
  if (moduleId === 'learned-absolute') {
    const y = A.posencY;
    return { kind: 'embedding', anchor: [0, y, 0], scale: 1, halfW: hw, halfD: hd, below: POSENC_FLOOR, above: up, cradleTop: y - POSENC_FLOOR };
  }
  if (moduleId === 'alibi') {
    const s = 0.7;
    const y = ATTN_PLINTH_TOP + POSENC_FLOOR * s;
    return { kind: 'score-board', anchor: [SCORE_DOCK_X0 + 0.1 + hw * s, y, SCORE_DOCK_Z], scale: s, halfW: hw * s, halfD: hd * s, below: POSENC_FLOOR * s, above: up * s, cradleTop: ATTN_PLINTH_TOP };
  }
  const s = 0.72;
  const y = ATTN_PLINTH_TOP + POSENC_FLOOR * s;
  return { kind: 'qk-wing', anchor: [QK_WING_X0 + 0.15 + hw * s, y, 0], scale: s, halfW: hw * s, halfD: hd * s, below: POSENC_FLOOR * s, above: up * s, cradleTop: ATTN_PLINTH_TOP };
}

/**
 * Slot table. Policy slots resolve in `order` (hardware first so later policies can
 * read the accelerator; parallelism last so it can derive dp from gpuCount).
 * `posenc`'s layerAnchor is the default (RoPE) dock; the layer scene places it with `posencDock`.
 */
export const SLOTS: readonly SlotDef[] = [
  { id: 'hardware', label: 'Accelerator', tier: 9, tierLabel: 'Hardware cluster', phase: 'policy', order: 0, views: ['cluster'], layerAnchor: [0, 0, 0], defaultModuleId: 'h100' },
  { id: 'fabric', label: 'Scale-out fabric', tier: 9, tierLabel: 'Hardware cluster', phase: 'policy', order: 1, views: ['cluster'], layerAnchor: [0, 0, 0], defaultModuleId: 'ib-ndr' },
  { id: 'precision', label: 'Precision', tier: 6, tierLabel: 'Precision & numerics', phase: 'policy', order: 2, views: ['layer'], layerAnchor: bench('precision'), defaultModuleId: 'bf16' },
  { id: 'optimizer', label: 'Optimizer', tier: 7, tierLabel: 'Optimizer & memory', phase: 'policy', order: 3, views: ['layer'], layerAnchor: bench('optimizer'), defaultModuleId: 'adamw' },
  { id: 'recompute', label: 'Activation checkpointing', tier: 7, tierLabel: 'Optimizer & memory', phase: 'policy', order: 4, views: ['layer'], layerAnchor: bench('recompute'), defaultModuleId: 'recompute-selective' },
  { id: 'kernel', label: 'Attention kernel', tier: 4, tierLabel: 'Attention', phase: 'policy', order: 5, views: ['layer', 'micro'], layerAnchor: [0, A.attentionY, 0], defaultModuleId: 'flash-attention' },
  { id: 'parallelism', label: 'Parallelism', tier: 8, tierLabel: 'Parallelism', phase: 'policy', order: 6, views: ['layer'], layerAnchor: bench('parallelism'), defaultModuleId: 'zero1' },
  { id: 'embedding', label: 'Embedding & LM head', tier: 1, tierLabel: 'Input & embedding', phase: 'structure', order: 10, views: ['layer', 'micro'], layerAnchor: [0, A.embeddingY, 0], defaultModuleId: 'embedding' },
  { id: 'posenc', label: 'Positional encoding', tier: 2, tierLabel: 'Positional encoding', phase: 'structure', order: 11, views: ['layer', 'micro'], layerAnchor: posencDock('rope').anchor, defaultModuleId: 'rope' },
  { id: 'norm', label: 'Normalization', tier: 3, tierLabel: 'Normalization', phase: 'structure', order: 12, views: ['layer', 'micro'], layerAnchor: [0, 0, 0], defaultModuleId: 'rmsnorm' },
  { id: 'attention', label: 'Attention', tier: 4, tierLabel: 'Attention', phase: 'structure', order: 13, views: ['layer', 'micro'], layerAnchor: [0, A.attentionY, 0], defaultModuleId: 'gqa' },
  { id: 'ffn', label: 'FFN / MLP', tier: 5, tierLabel: 'FFN / MLP', phase: 'structure', order: 14, views: ['layer', 'micro'], layerAnchor: [0, A.ffnY, 0], defaultModuleId: 'swiglu' },
] as const;

export const SLOT_IDS: readonly SlotId[] = SLOTS.map((s) => s.id);
export const POLICY_SLOTS = SLOTS.filter((s) => s.phase === 'policy').sort((a, b) => a.order - b.order);
export const STRUCTURE_SLOTS = SLOTS.filter((s) => s.phase === 'structure').sort((a, b) => a.order - b.order);

/** Slot order for UI (by taxonomy tier, then order). */
export const UI_SLOT_ORDER: readonly SlotDef[] = [...SLOTS].sort((a, b) => a.tier - b.tier || a.order - b.order);

/** Layer-view placement of a slot's visual for a given module (only posenc moves with its module). */
export function layerPlacement(slot: SlotId, moduleId: string): { position: Vec3; scale: number } {
  if (slot === 'posenc') {
    const d = posencDock(moduleId);
    return { position: d.anchor, scale: d.scale };
  }
  return { position: slotDef(slot).layerAnchor, scale: 1 };
}

export function slotDef(id: SlotId): SlotDef {
  const s = SLOTS.find((x) => x.id === id);
  if (!s) throw new Error(`Unknown slot ${id}`);
  return s;
}
