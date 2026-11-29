import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildNorm, buildNormMicro } from '@/visuals/builders/norm';

/** RMSNorm: cobalt clay collars per `placement`, one cream ball each (the RMS), plus QK-norm rings. Anchored at layer origin. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNorm(params, theme, ctx, 'rms');
}

/** Micro: breathing raw channels → cobalt RMS caliper → x / RMS(x) held on the ±1 rails, then · γ. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNormMicro(params, theme, ctx, 'rms');
}
