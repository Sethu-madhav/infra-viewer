import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMha } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';

/** MHA: one two-tone K/V clay drum per query head (height ∝ √headDim, gold bias ring with qkvBias). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMha(params, theme, ctx);
}

/** Micro: one KV head per query head (identity mapping grid) + causal per-head read, each head on its own K/V rail. */
export function createMicroVisual(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildHeadMapping(theme, ctx, ctx.config.model.nHeads || 16, kvAccent(theme, 'mha'));
}
