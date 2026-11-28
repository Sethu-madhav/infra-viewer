import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildPrecision } from '@/visuals/builders/glyphs';

/** Precision bench glyph: bit-crystal lattice (density = bit width, colours = sign/exponent/mantissa). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildPrecision(params, theme, ctx, 'nvfp4');
}
