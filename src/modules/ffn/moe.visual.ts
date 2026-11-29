import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMoe } from '@/visuals/builders/ffn';
import { buildMoeMicro } from '@/visuals/builders/ffnMicro';

/**
 * MoE: terraced tray of expert beans (skewed router); dispatch beads arc from the router to the top-k and into the combine puck,
 * cobalt when they cross EP islands (all-to-all); backward lights only the picked experts; per-expert load meters with a
 * capacity tick (high quality); shared experts pulse on forward and backward.
 */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMoe(params, theme, ctx);
}

/** Micro: token × expert routing matrix (Zipf-skewed), per-micro-batch expert load against capacity, backward only through kept routes, shared-expert columns. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMoeMicro(params, theme, ctx);
}
