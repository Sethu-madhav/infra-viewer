import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildGatedFfn } from '@/visuals/builders/ffn';
import { buildFfnMicro } from '@/visuals/builders/ffnMicro';

/** SwiGLU: coral W_up and gold W_gate slab towers under a ⊙ W_down bridge, with the true SiLU curve plotted in front. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildGatedFfn(params, theme, ctx, 'swiglu');
}

/** Micro: Up ⊙ SiLU(Gate) elementwise product → Down; channels with a negative gate pre-activation are shut (≈ 0). */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFfnMicro(params, theme, ctx, 'silu', true);
}
