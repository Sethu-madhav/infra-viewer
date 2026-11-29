import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildSwa } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';
import { num } from '@/visuals/lib/params';

/**
 * SWA: a clay token track with a sliding window arc (window / seqLen); evicted tokens dip behind its
 * trailing edge. Interleaved stacks (localLayerFraction < 1) step through the local/global pattern:
 * the arc widens to the whole track on global layers.
 */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildSwa(params, theme, ctx);
}

/** Micro: KV head mapping + banded sliding-window matrix with stepped 2W / 3W reach plates (full causal on global layers). */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const frac = Math.min(1, Math.max(0.05, num(params, 'window', 4096, 1, 1e8) / Math.max(1, ctx.config.training.seqLen || 8192)));
  return buildHeadMapping(theme, ctx, num(params, 'numKvHeads', 8, 1, 1024), kvAccent(theme, 'swa'), frac, num(params, 'localLayerFraction', 1, 0, 1));
}
