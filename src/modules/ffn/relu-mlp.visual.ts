import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildReluMlp } from '@/visuals/builders/ffn';
import { buildFfnMicro } from '@/visuals/builders/ffnMicro';
import { str } from '@/visuals/lib/params';

/** Plain MLP: one wide coral slab stack with the ReLU / GELU plaque on its face and the narrow W_down slab on top; a gold bias collar when `bias`. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildReluMlp(params, theme, ctx);
}

/** Micro: Up → ReLU (negatives exactly zero, no gradient back) or GELU (Φ(u) passes; small gradient on negatives) → Down, with gold bias bars when `bias`. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const act = str(params, 'activation', 'relu') === 'gelu' ? 'gelu' : 'relu';
  return buildFfnMicro(params, theme, ctx, act, false);
}
