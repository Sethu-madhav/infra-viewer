import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildRecompute } from '@/visuals/builders/glyphs';

/** Activation-checkpointing bench glyph: kept/dropped activation slabs, checkpoint flags, recompute hourglass. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRecompute(params, theme, ctx, 'selective');
}
