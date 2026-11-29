import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildNorm, buildNormMicro } from '@/visuals/builders/norm';

/** LayerNorm: stepped ice + teal clay collars per `placement`, two counter-orbiting balls (mean, variance), plus QK-norm rings. Anchored at layer origin. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNorm(params, theme, ctx, 'layer');
}

/** Micro: breathing raw channels → ice mean bar, teal variance caliper → (x − μ) / σ centred on 0, · γ + β. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNormMicro(params, theme, ctx, 'layer');
}
