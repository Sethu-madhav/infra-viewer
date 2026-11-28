import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { buildRotary } from '@/visuals/builders/posenc';
import { buildRotaryMicro } from '@/visuals/builders/posencMicro';
import { numAny } from '@/visuals/lib/params';

const scaleOf = (p: Params) => numAny(p, ['scaleFactor', 'factor', 'scale', 'yarnFactor', 'ropeScale'], 4, 1, 1024);

/**
 * YaRN: RoPE dials tinted by the NTK-by-parts ramp (rose = untouched, violet = interpolated by the
 * scale factor), with rim ticks and a gold attention-temperature collar sized by 0.1·ln s.
 */
export function createVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotary(params, theme, ctx, scaleOf(params));
}

/** Micro: interpolated hands vs the original-frequency (ghost) hands on the interpolated pairs. */
export function createMicroVisual(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  return buildRotaryMicro(params, theme, ctx, scaleOf(params));
}
