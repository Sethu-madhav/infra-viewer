import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildRotary } from '@/visuals/builders/posenc';
import { buildRotaryMicro } from '@/visuals/builders/posencMicro';

/** RoPE: interlocking rainbow phase rings (hue = θ_i·pos), speed from `theta`, wrapped in a double helix. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotary(params, theme, ctx, 1);
}

/** Micro: q/k rotation vectors on unit circles per frequency pair (constant relative angle). */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotaryMicro(params, theme, ctx, 1);
}
