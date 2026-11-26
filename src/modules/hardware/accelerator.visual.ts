// STUB — replaced by the procedural visual library (Subagent B).
import type { AcceleratorSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { placeholderVisual } from '@/visuals/placeholder';

/** Builds the whole visible cluster for `spec` (use clusterLayout from '@/core/layout'). */
export function createVisual(_params: Params, theme: Theme, _ctx: VisualBuildContext, _spec: AcceleratorSpec): VisualHandle {
  return placeholderVisual(theme.slot.hardware, 3);
}
