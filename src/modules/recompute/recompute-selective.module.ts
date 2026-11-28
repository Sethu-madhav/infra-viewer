import { defineModule } from '@/core/defineModule';
import { recomputeStats } from '../_shared/recompute';
import { createVisual } from './recompute-selective.visual';
import { recomputeKey } from '@/visuals/visualKeys';

/**
 * Selective recomputation (Korthikanti et al.): drop only the attention core (QKᵀ, softmax, dropout, AV)
 * and recompute it in backward. Memory loses the 5as/h term for ≈ 2.7% extra FLOPs on GPT-3 175B.
 */
export default defineModule({
  meta: {
    id: 'recompute-selective',
    name: 'Selective Recomputation',
    shortName: 'Selective',
    slot: 'recompute',
    category: 'Optimizer & Memory',
    tags: ['megatron', 'default', 'attention-core'],
    description: 'Recomputes only the cheap-but-large attention core during backward — removes quadratic activation memory for a few % of FLOPs.',
    paperCitation: { label: 'Korthikanti et al. 2022 — Reducing Activation Recomputation (arXiv:2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
    color: '#84cc16',
    order: 1,
  },
  schema: {},
  // The engine re-runs only the attention core (L·attn FLOPs), and nothing with a fused kernel:
  // matmuls, weight reads, TP all-reduces and EP all-to-alls are never repeated.
  computeMetrics: () => ({ recompute: { mode: 'selective', extraForwardFraction: 0 } }),
  inspect: (p, ctx, r) => ({
    tensorIO: [{ label: 'Saved / layer', shape: '[b, s, d]·34 / t  (sequence parallel)' }],
    equations: ['M_act = s·b·h·L·34 / t   bytes  (selective + SP)', 'extra FLOPs = attention core only: L·(QKᵀ + PV) fwd  ≈ 2.7% for GPT-3 175B (eager); 0 with FlashAttention'],
    notes: ['Megatron-LM default: --recompute-activations.', 'With FlashAttention the attention core is already recomputed inside the backward kernel, so selective ≈ none in memory and FLOPs.'],
    stats: recomputeStats(r),
    visualKey: recomputeKey('selective', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
