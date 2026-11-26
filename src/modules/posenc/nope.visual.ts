import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildNope } from '@/visuals/builders/posenc';
import { buildNopeMicro } from '@/visuals/builders/posencMicro';

/** NoPE: clean refractive crystal waveguide — no positional signal. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNope(params, theme, ctx);
}

/** Micro: tokens flowing straight through a long waveguide. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNopeMicro(params, theme, ctx);
}
