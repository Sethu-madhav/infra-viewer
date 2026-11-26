import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMha } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';

/** MHA: cathedral of cyan Q / magenta K / violet V crystal columns, one set per head. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMha(params, theme, ctx);
}

/** Micro: one KV head per query head (identity mapping grid). */
export function createMicroVisual(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildHeadMapping(theme, ctx, ctx.config.model.nHeads || 16, kvAccent(theme, 'mha'));
}
