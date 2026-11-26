import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildGqa } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';
import { num } from '@/visuals/lib/params';

/** GQA: braided fibre-optic conduits grouping query beams into `numKvHeads` emerald KV cores. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildGqa(params, theme, ctx);
}

/** Micro: query heads → shared KV groups mapping grid. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildHeadMapping(theme, ctx, num(params, 'numKvHeads', 8, 1, 1024), kvAccent(theme, 'gqa'));
}
