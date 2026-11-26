import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildNorm } from '@/visuals/builders/norm';

/** RMSNorm: thin cobalt collar rings placed per `placement` (+ QK-norm rings). Anchored at layer origin. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNorm(params, theme, ctx, 'rms');
}
