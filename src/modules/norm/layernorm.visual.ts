import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildNorm } from '@/visuals/builders/norm';

/** LayerNorm: dual mean + variance caliper rings placed per `placement` (+ QK-norm rings). Anchored at layer origin. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNorm(params, theme, ctx, 'layer');
}
