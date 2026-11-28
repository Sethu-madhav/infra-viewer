import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildDyt, buildNormMicro } from '@/visuals/builders/norm';

/** DyT: rose clay donuts per norm site, no reduction ball; they squash along tanh(α·…). Anchored at layer origin. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildDyt(params, theme, ctx);
}

/** Micro: raw channels → twin ±1 tanh plates and a tanh(α·x) plot → γ·tanh(α·x) + β. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNormMicro(params, theme, ctx, 'dyt');
}
