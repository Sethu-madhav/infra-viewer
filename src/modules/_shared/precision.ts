import type { InspectInfo, NumericsPolicy, SimContext, SimulationResult } from '@/core/types';
import { fmtBytes, fmtPct } from '@/engine/format';
import { peakTflopsFor } from '@/engine/hardware';

/** Common inspect payload for precision policies. */
export function precisionInspect(n: NumericsPolicy, ctx: SimContext, r: SimulationResult, equations: string[], notes: string[]): InspectInfo {
  return {
    tensorIO: [
      { label: 'GEMM inputs', shape: `${n.computeDtype.toUpperCase()} × ${n.computeDtype.toUpperCase()} → FP32 accumulate` },
      { label: 'Weights / grads / master', shape: `${n.weightBytes} B / ${n.gradBytes} B / ${n.masterWeightBytes} B per param` },
      { label: 'Activations / comm / KV', shape: `${n.activationBytes} B / ${n.commBytes} B / ${n.kvBytes} B per element` },
    ],
    equations,
    notes,
    stats: [
      { label: 'Matmul peak', value: `${Math.round(peakTflopsFor(ctx.cluster.accelerator, n.computeDtype))} TFLOP/s` },
      { label: 'Recipe efficiency', value: fmtPct(n.efficiency) },
      { label: 'MFU (vs this dtype)', value: fmtPct(r.throughput.mfu) },
      { label: 'Weights + grads / GPU', value: fmtBytes(r.memory.weights + r.memory.gradients) },
    ],
  };
}
