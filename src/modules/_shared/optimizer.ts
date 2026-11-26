import type { InspectInfo, SimulationResult } from '@/core/types';
import { fmtBytes, fmtTime } from '@/engine/format';

export function optimizerInspect(r: SimulationResult, tensorIO: InspectInfo['tensorIO'], equations: string[], notes: string[]): InspectInfo {
  const o = r.context.optimizer;
  return {
    tensorIO,
    equations,
    notes,
    stats: [
      { label: 'State bytes / param', value: o.stateBytesPerParam.toFixed(2) },
      { label: 'States / GPU', value: fmtBytes(r.memory.optimizer) },
      { label: 'Master weights / GPU', value: fmtBytes(r.memory.masterWeights) },
      { label: 'Step time', value: fmtTime(r.timing.optimizerS) },
      { label: 'Total states (cluster)', value: fmtBytes(o.stateBytesPerParam * r.params.total) },
    ],
  };
}
