// STUB — replaced by the procedural visual library (Subagent B).
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { placeholderVisual } from '@/visuals/placeholder';

export function createVisual(_params: Params, theme: Theme, _ctx: VisualBuildContext): VisualHandle {
  return placeholderVisual(theme.slot.attention, 1.5);
}

export function createMicroVisual(_params: Params, theme: Theme, _ctx: VisualBuildContext): VisualHandle {
  return placeholderVisual(theme.slot.attention, 2);
}
