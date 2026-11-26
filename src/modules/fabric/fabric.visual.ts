// STUB — replaced by the procedural visual library (Subagent B).
import type { FabricSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { placeholderVisual } from '@/visuals/placeholder';

/** Fiber highways between the node positions from clusterLayout('@/core/layout'). */
export function createVisual(_params: Params, theme: Theme, _ctx: VisualBuildContext, _spec: FabricSpec): VisualHandle {
  return placeholderVisual(theme.slot.fabric, 0.5);
}
