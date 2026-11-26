import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMoe } from '@/visuals/builders/ffn';
import { buildMoeMicro } from '@/visuals/builders/ffnMicro';

/** MoE: expert-pod constellation around a router orb; arcs fire only to the top-k active experts; shared-expert pillars. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMoe(params, theme, ctx);
}

/** Micro: token × expert routing matrix, expert load bars and capacity line. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMoeMicro(params, theme, ctx);
}
