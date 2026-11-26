import type { ArchConfig, ResolvedPolicies, SimContext } from '@/core/types';
import { ACCELERATORS } from '@/data/registries/accelerators';
import { FABRICS } from '@/data/registries/fabrics';

/**
 * Neutral policies used while policy slots resolve (a later slot's policy holds these
 * until its own module runs) and as a fallback when a slot yields nothing.
 */
export function neutralPolicies(): ResolvedPolicies {
  const accelerator = ACCELERATORS[0]!;
  return {
    cluster: { accelerator, gpuCount: 8, pricePerHour: accelerator.defaultPricePerHour },
    fabric: { fabric: FABRICS[0]! },
    numerics: {
      computeDtype: 'bf16',
      weightBytes: 2,
      gradBytes: 2,
      activationBytes: 2,
      masterWeightBytes: 4,
      commBytes: 2,
      kvBytes: 2,
      efficiency: 1,
    },
    optimizer: { stateBytesPerParam: 8, flopsPerParam: 12, bytesPerParam: 28 },
    recompute: { mode: 'none', extraForwardFraction: 0 },
    kernel: { fusedAttention: true, attentionEfficiency: 0.6, tileSize: 128 },
    parallel: { tp: 1, pp: 1, cp: 1, ep: 1, dp: 1, zeroStage: 0, virtualStages: 1 },
  };
}

/** Recompute `ctx.derived` from the current policies (called after each policy slot). */
export function deriveContext(config: ArchConfig, p: ResolvedPolicies): SimContext['derived'] {
  const t = config.training;
  const tokensPerStep = t.globalBatchSeqs * t.seqLen;
  const dp = Math.max(1, p.parallel.dp);
  return {
    tokensPerStep,
    microBatchesPerStep: t.globalBatchSeqs / (dp * Math.max(1, t.microBatchSeqs)),
    totalSteps: tokensPerStep > 0 ? t.totalTokens / tokensPerStep : 0,
    nodeCount: Math.ceil(p.cluster.gpuCount / Math.max(1, p.cluster.accelerator.devicesPerNode)),
  };
}
