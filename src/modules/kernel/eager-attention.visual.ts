import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildEager } from '@/visuals/builders/kernel';

/** Eager attention: every tile of the L×L board raised, HBM pipes thickening toward coral with seqLen. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEager(params, theme, ctx, false);
}

/** Micro: S = QKᵀ and P = softmax(S) boards with the three-pass HBM round trip per query row. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEager(params, theme, ctx, true);
}
