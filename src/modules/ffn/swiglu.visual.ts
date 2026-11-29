import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildGatedFfn } from '@/visuals/builders/ffn';
import { buildFfnMicro } from '@/visuals/builders/ffnMicro';

/** SwiGLU: coral W_up and gold W_gate slab towers under a ⊙ cap and the narrow W_down slab, with the true SiLU plaque on the gate tower. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildGatedFfn(params, theme, ctx, 'swiglu');
}

/** Micro: Up ⊙ SiLU(Gate) elementwise product → Down; channels with a negative gate pre-activation are shut (≈ 0). */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFfnMicro(params, theme, ctx, 'silu', true);
}
