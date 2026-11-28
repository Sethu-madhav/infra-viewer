import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildMqa } from '@/visuals/builders/attention';
import { buildHeadMapping, kvAccent } from '@/visuals/builders/attentionMicro';

/** MQA: one slim K/V core under a clay canopy holding every query ball, ripples running inward. */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildMqa(params, theme, ctx);
}

/** Micro: all query heads → one KV head. */
export function createMicroVisual(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildHeadMapping(theme, ctx, 1, kvAccent(theme, 'mqa'));
}
