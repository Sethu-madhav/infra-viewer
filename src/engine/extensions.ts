import type { MetricContribution } from '@/core/types';

/**
 * Former home of engine-only contribution fields (`expertParamsPerLayer`,
 * `globalActivationBytesPerToken`), now part of `MetricContribution` in `src/core/types.ts`.
 * Kept as aliases so existing imports keep compiling.
 */
export type ExtendedContribution = MetricContribution;

export function ext(c: MetricContribution): ExtendedContribution {
  return c;
}
