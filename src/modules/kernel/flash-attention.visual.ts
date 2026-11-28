import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildFlash } from '@/visuals/builders/kernel';

/** FlashAttention: SRAM-resident tiles walking a clay causal tile board; FA2/FA3/FA4 and FP8 each have a signature. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFlash(params, theme, ctx, false);
}

/** Micro: tile walk with SRAM chip vs HBM tower, per-tile K/V loads, per-row stores and m / ℓ / O gauges. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFlash(params, theme, ctx, true);
}
