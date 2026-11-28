import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildAlibi } from '@/visuals/builders/posenc';
import { buildAlibiMicro } from '@/visuals/builders/posencMicro';

/** ALiBi: stepped amber→coral clay slope fins, one per head (linear distance decay). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildAlibi(params, theme, ctx);
}

/** Micro: causal bias bar-fields for heads 1, ⌈H/2⌉ and H at m_h = 2^(−slopeBase·h/H), with horizon trims. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildAlibiMicro(params, theme, ctx);
}
