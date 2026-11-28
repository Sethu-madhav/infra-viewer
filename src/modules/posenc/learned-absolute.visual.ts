import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildLearnedAbsolute } from '@/visuals/builders/posenc';
import { buildLearnedMicro } from '@/visuals/builders/posencMicro';

/** Learned absolute: a clay position-table track ending at a navy L_max stop (coral when seqLen overflows it). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildLearnedAbsolute(params, theme, ctx);
}

/** Micro: the position table as a pegboard (rows ∝ log₂ maxPositions), current row pulled out, L_max stop below. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildLearnedMicro(params, theme, ctx);
}
