import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildParallelism } from '@/visuals/builders/glyphs';

/** Parallelism bench glyph: TP×PP×DP rank lattice with ZeRO shard slices (stage 1). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildParallelism(params, theme, ctx, 1);
}
