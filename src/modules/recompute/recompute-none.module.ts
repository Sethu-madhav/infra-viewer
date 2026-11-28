import { defineModule } from '@/core/defineModule';
import { recomputeStats } from '../_shared/recompute';
import { createVisual } from './recompute-none.visual';
import { recomputeKey } from '@/visuals/visualKeys';

/** No activation checkpointing: every intermediate is kept for backward (fastest, most memory). */
export default defineModule({
  meta: {
    id: 'recompute-none',
    name: 'No Recomputation',
    shortName: 'None',
    slot: 'recompute',
    category: 'Optimizer & Memory',
    tags: ['fastest', 'memory-hungry'],
    description: 'Stores every activation for the backward pass — zero extra FLOPs, maximal activation memory.',
    paperCitation: { label: 'Korthikanti et al. 2022 — Reducing Activation Recomputation (arXiv:2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
    color: '#22c55e',
    order: 0,
  },
  schema: {},
  computeMetrics: () => ({ recompute: { mode: 'none', extraForwardFraction: 0 } }),
  compatibility: (ctx) =>
    !ctx.kernel.fusedAttention && ctx.training.seqLen >= 8192
      ? [{ severity: 'warning' as const, message: 'Eager attention without recompute stores O(s²) softmax probabilities per layer' }]
      : [],
  inspect: (p, ctx, r) => ({
    tensorIO: [{ label: 'Saved / layer', shape: '[b, s, d]·34 + 5·a·s²·b bytes (eager)  (Korthikanti eq. 1)' }],
    equations: ['M_act = s·b·h·L·(34 + 5·a·s/h) / t   bytes  (no SP, eager attention)', 'HFU = MFU  (no recomputed FLOPs)'],
    notes: ['With FlashAttention the 5as/h term disappears: the kernel recomputes S on the fly in SRAM.'],
    stats: recomputeStats(r),
    visualKey: recomputeKey('none', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
