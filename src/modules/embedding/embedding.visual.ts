import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildEmbedding, buildEmbeddingMicro } from '@/visuals/builders/embedding';

/** Embedding: fanned, row-ruled vocab-sheet table whose looked-up rows slide out as strips, the LM head and its logit bars at the top; a tie rod behind the layer when `tied`. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEmbedding(params, theme, ctx);
}

/** Micro: token id → embedding row → d-vector → LM-head projection → softmax over the vocabulary. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildEmbeddingMicro(params, theme, ctx);
}
