import { defineModule } from '@/core/defineModule';
import { recomputeStats } from '../_shared/recompute';
import { createVisual } from './recompute-full.visual';
import { recomputeKey } from '@/visuals/visualKeys';

/**
 * Full (layer-wise) checkpointing: only each checkpointed layer's input [b, s, d] is kept; the whole
 * layer forward is re-run in backward. `checkpointedPct` = share of layers checkpointed (Megatron
 * `--recompute-num-layers`), which is also the extra forward fraction.
 */
export default defineModule({
  meta: {
    id: 'recompute-full',
    name: 'Full Activation Checkpointing',
    shortName: 'Full',
    slot: 'recompute',
    category: 'Optimizer & Memory',
    tags: ['checkpointing', 'sqrt-memory', 'max-savings'],
    description: 'Keeps only layer inputs and re-runs the forward pass during backward — ~33% more compute for minimal activation memory.',
    paperCitation: { label: 'Chen et al. 2016 — Training Deep Nets with Sublinear Memory Cost (arXiv:1604.06174)', url: 'https://arxiv.org/abs/1604.06174' },
    color: '#65a30d',
    order: 2,
  },
  schema: {
    checkpointedPct: { type: 'int', label: 'Layers checkpointed (%)', default: 100, min: 0, max: 100, step: 5 },
  },
  computeMetrics: (_ctx, p) => ({ recompute: { mode: 'full', extraForwardFraction: p.checkpointedPct / 100 } }),
  compatibility: (_ctx, p) =>
    p.checkpointedPct === 0 ? [{ severity: 'info' as const, message: '0% checkpointed is equivalent to no recomputation' }] : [],
  inspect: (p, ctx, r) => ({
    tensorIO: [{ label: 'Saved / checkpointed layer', shape: '[b, s, d]  (layer input only)' }],
    equations: [
      `M_act = f·(2·s·b·h·L) + (1−f)·M_none (+ one layer's working set if f > 0),   f = ${(p.checkpointedPct / 100).toFixed(2)}`,
      `FLOPs/step = (6 + 2f)·N·D   (HFU counts the recomputed forward)`,
    ],
    notes: ['Paper: Chen et al. show √L memory with segment checkpointing; LLM stacks checkpoint every layer.'],
    stats: recomputeStats(r),
    visualKey: recomputeKey('full', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
