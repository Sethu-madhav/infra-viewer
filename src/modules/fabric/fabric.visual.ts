import type { FabricSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildFabric } from '@/visuals/builders/fabric';

/** Fibre highways between the node positions from clusterLayout (spine-leaf or ICI torus). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext, spec: FabricSpec): VisualHandle {
  return buildFabric(params, theme, ctx, spec);
}
