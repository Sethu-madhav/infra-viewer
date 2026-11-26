import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildGatedFfn } from '@/visuals/builders/ffn';
import { buildFfnMicro } from '@/visuals/builders/ffnMicro';

/** SwiGLU: twin interlocking Up / Gate wave-prisms with ⊙ rungs into a Down crown. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildGatedFfn(params, theme, ctx, 'swiglu');
}

/** Micro: Up ⊙ SiLU(Gate) elementwise product → Down. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFfnMicro(params, theme, ctx, 'silu');
}
