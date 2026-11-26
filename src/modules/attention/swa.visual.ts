import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildSwa } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';
import { num } from '@/visuals/lib/params';

/** SWA: striped token rings with a sliding luminous window arc (window / seqLen). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildSwa(params, theme, ctx);
}

/** Micro: KV head mapping + banded sliding-window attention matrix. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const frac = Math.min(1, Math.max(0.05, num(params, 'window', 4096, 1, 1e8) / Math.max(1, ctx.config.training.seqLen || 8192)));
  return buildHeadMapping(theme, ctx, num(params, 'numKvHeads', 8, 1, 1024), kvAccent(theme, 'swa'), frac);
}
