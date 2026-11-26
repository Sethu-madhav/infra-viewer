import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildRotary } from '@/visuals/builders/posenc';
import { buildRotaryMicro } from '@/visuals/builders/posencMicro';
import { numAny } from '@/visuals/lib/params';

const scaleOf = (p: Params) => numAny(p, ['factor', 'scale', 'scaleFactor', 'yarnFactor', 'ropeScale'], 8, 1.01, 1024);

/** YaRN: stretched, slowed low-frequency rings + nested multi-frequency spirals. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotary(params, theme, ctx, scaleOf(params));
}

/** Micro: interpolated vs original (ghost) rotation vectors per frequency pair. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotaryMicro(params, theme, ctx, scaleOf(params));
}
