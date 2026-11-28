import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMoe } from '@/visuals/builders/ffn';
import { buildMoeMicro } from '@/visuals/builders/ffnMicro';

/** MoE: terraced tray of expert beans; dispatch beads arc from the router to the top-k and into the combine puck; shared experts pulse up front. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMoe(params, theme, ctx);
}

/** Micro: token × expert routing matrix (Zipf-skewed), expert load against capacity, shared-expert columns. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMoeMicro(params, theme, ctx);
}
