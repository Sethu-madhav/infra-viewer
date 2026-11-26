import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildFlash } from '@/visuals/builders/kernel';

/** FlashAttention overlay: SRAM shimmer tile sweeping a translucent causal attention matrix. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFlash(params, theme, ctx, false);
}

/** Micro: tile sweep with SRAM chip vs HBM banks and load/store beams. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFlash(params, theme, ctx, true);
}
