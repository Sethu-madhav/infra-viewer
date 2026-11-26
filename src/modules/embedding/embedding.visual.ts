import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildEmbedding } from '@/visuals/builders/embedding';

/** Embedding: token-tile lattice gate; tied-weights loop ribbon to the LM head when `tied`. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEmbedding(params, theme, ctx);
}
