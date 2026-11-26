import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildEager } from '@/visuals/builders/kernel';

/** Eager attention: heavy materialised L×L score slab with HBM read/write traffic. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEager(params, theme, ctx, false);
}

/** Micro: S = QKᵀ and P = softmax(S) both materialised, thick HBM traffic. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEager(params, theme, ctx, true);
}
