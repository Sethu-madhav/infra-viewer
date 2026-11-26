import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildReluMlp } from '@/visuals/builders/ffn';
import { buildFfnMicro } from '@/visuals/builders/ffnMicro';

/** ReLU MLP: up / down prism pair joined by a glowing hinge. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildReluMlp(params, theme, ctx);
}

/** Micro: Up → ReLU (negatives clipped) → Down. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildFfnMicro(params, theme, ctx, 'relu');
}
