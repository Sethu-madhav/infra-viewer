import { defineModule } from '@/core/defineModule';
import { recomputeStats } from '../_shared/recompute';
import { createVisual } from './recompute-selective.visual';
import { recomputeKey } from '@/visuals/visualKeys';

/**
 * Selective recomputation. Korthikanti et al. drop the attention core (QKᵀ, softmax, dropout, AV) and
 * recompute it in backward — the 5as/h term for ≈ 2.7% extra FLOPs on GPT-3 175B (eager attention).
 * Modern stacks with FlashAttention (whose backward already recomputes S on-chip) instead drop cheap,
 * activation-heavy ops the modules mark as selective: norm outputs, FFN nonlinearities (SwiGLU act ⊙ up)
 * and MLA up-projections (Megatron `--recompute-modules`, DeepSeek-V3 §3.2.3).
 */
export default defineModule({
  meta: {
    id: 'recompute-selective',
    name: 'Selective Recomputation',
    shortName: 'Selective',
    slot: 'recompute',
    category: 'Optimizer & Memory',
    tags: ['megatron', 'default', 'attention-core'],
    description: 'Recomputes cheap-but-large ops in backward: norms, FFN nonlinearities and MLA up-projections (with FlashAttention), plus the O(L²) attention core with eager attention — big activation savings for a few % of FLOPs.',
    paperCitation: { label: 'Korthikanti et al. 2022 — Reducing Activation Recomputation (arXiv:2205.05198)', url: 'https://arxiv.org/abs/2205.05198' },
    color: '#84cc16',
    order: 1,
  },
  schema: {},
  // The engine drops the eager attention core plus each module's selectiveRecompute* elements and re-runs
  // their FLOPs; big matmuls, weight reads, TP all-reduces and EP all-to-alls are never repeated.
  computeMetrics: () => ({ recompute: { mode: 'selective', extraForwardFraction: 0 } }),
  inspect: (p, ctx, r) => {
    const fused = ctx.kernel.fusedAttention;
    const dropped = Object.values(r.contributions).reduce((a, c) => a + (c.selectiveRecomputeElemsPerTokenPerLayer ?? 0), 0);
    const kept = Object.values(r.contributions).reduce((a, c) => a + (c.activationElemsPerTokenPerLayer ?? 0), 0);
    return {
      tensorIO: [
        { label: 'Saved / layer', shape: `[b, s, ${Math.round(Math.max(ctx.model.dModel, kept - dropped)).toLocaleString()}] / t  (sequence parallel)` },
        { label: 'Dropped / layer', shape: `[b, s, ${Math.round(dropped).toLocaleString()}] → recomputed in backward` },
      ],
      equations: [
        'M_act = s·b·L·(Σ saved − Σ selective) / t   (norm outputs, FFN act ⊙ up, MLA K/V/Q up-proj dropped)',
        'extra FLOPs = Σ selective-recompute fwd FLOPs (MLA up-proj GEMMs; norms / activations ≈ 0)',
        fused ? 'attention core: kept on-chip by FlashAttention (its backward already recomputes S = QKᵀ)' : 'eager attention: also drop the O(L²) core, + L·(QKᵀ + PV) fwd ≈ 2.7% for GPT-3 175B',
      ],
      notes: [
        'Megatron-LM: --recompute-granularity selective --recompute-modules core_attn | layernorm | mlp_act | mla_up_proj.',
        'DeepSeek-V3 §3.2.3 recomputes all RMSNorms and MLA up-projections in backward instead of storing their outputs.',
        fused
          ? 'With FlashAttention the score matrix is never stored, so savings come from the cheap elementwise ops and up-projections.'
          : 'With eager attention the quadratic softmax/score activations dominate and are dropped first.',
      ],
      stats: recomputeStats(r),
      visualKey: recomputeKey('selective', p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
