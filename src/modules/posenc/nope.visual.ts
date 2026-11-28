import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildNope } from '@/visuals/builders/posenc';
import { buildNopeMicro } from '@/visuals/builders/posencMicro';

/** NoPE: a plain clay trough — no positional signal is added. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNope(params, theme, ctx);
}

/** Micro: tokens ride an open trough untouched; a causal-mask grate below is the only order signal. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildNopeMicro(params, theme, ctx);
}
