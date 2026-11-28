import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildOptimizer } from '@/visuals/builders/glyphs';

/** Optimizer bench glyph: parameter orb with orbiting optimizer-state moons. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildOptimizer(params, theme, ctx, 'adafactor');
}
