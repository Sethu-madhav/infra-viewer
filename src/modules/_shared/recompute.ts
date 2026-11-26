import type { InspectInfo, SimulationResult } from '@/core/types';
import { fmtBytes, fmtFlops, fmtPct } from '@/engine/format';

export function recomputeStats(r: SimulationResult): NonNullable<InspectInfo['stats']> {
  return [
    { label: 'Activations / GPU', value: fmtBytes(r.memory.activations) },
    { label: 'HBM utilisation', value: fmtPct(r.memory.utilization) },
    { label: 'Recomputed FLOPs / step', value: fmtFlops(r.flops.hardwareFlopsPerStep - r.flops.modelFlopsPerStep) },
    { label: 'HFU / MFU', value: `${fmtPct(r.throughput.hfu)} / ${fmtPct(r.throughput.mfu)}` },
  ];
}
