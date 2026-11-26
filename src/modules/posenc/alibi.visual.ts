import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildAlibi } from '@/visuals/builders/posenc';
import { buildAlibiMicro } from '@/visuals/builders/posencMicro';

/** ALiBi: cascading amber→coral stepped slope fins, one per head (linear distance decay). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildAlibi(params, theme, ctx);
}

/** Micro: causal bias bar-fields for steep / medium / shallow head slopes. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildAlibiMicro(params, theme, ctx);
}
