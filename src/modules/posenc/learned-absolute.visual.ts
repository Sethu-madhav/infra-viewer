import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildLearnedAbsolute } from '@/visuals/builders/posenc';
import { buildLearnedMicro } from '@/visuals/builders/posencMicro';

/** Learned absolute: stacked prismatic position-embedding tiles at the input gate. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildLearnedAbsolute(params, theme, ctx);
}

/** Micro: the position table with the current position row lifting out. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildLearnedMicro(params, theme, ctx);
}
