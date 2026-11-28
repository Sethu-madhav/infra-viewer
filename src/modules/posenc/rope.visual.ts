import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildRotary } from '@/visuals/builders/posenc';
import { buildRotaryMicro } from '@/visuals/builders/posencMicro';

/**
 * RoPE: a row of clay dials, one per frequency band (fastest on the left), whose hands turn by θ_i·pos;
 * `rotaryPct` < 1 leaves the trailing bands idle grey.
 */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotary(params, theme, ctx);
}

/** Micro: q/k hands per frequency pair with a clay wedge for the constant relative angle θ_i·Δ. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotaryMicro(params, theme, ctx);
}
