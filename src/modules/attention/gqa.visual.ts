import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildGqa } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';
import { num } from '@/visuals/lib/params';

/** GQA: query balls grouped onto `numKvHeads` two-tone K/V clay drums, with a broadcast ripple per group. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildGqa(params, theme, ctx);
}

/** Micro: query heads → shared KV groups on a pegboard (active group sweeping), W_O rail, causal read of two groups × two heads. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildHeadMapping(theme, ctx, num(params, 'numKvHeads', 8, 1, 1024), kvAccent(theme, 'gqa'));
}
