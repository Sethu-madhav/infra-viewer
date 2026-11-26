import type { AcceleratorSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildCluster } from '@/visuals/builders/cluster';

/** Builds the whole visible cluster for `spec` (clusterLayout grid, family-specific chassis + instanced blades). */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext, spec: AcceleratorSpec): VisualHandle {
  return buildCluster(params, theme, ctx, spec);
}
