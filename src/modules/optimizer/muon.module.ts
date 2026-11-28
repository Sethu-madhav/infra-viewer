import { defineModule } from '@/core/defineModule';
import type { SimContext } from '@/core/types';
import { optimizerInspect } from '../_shared/optimizer';
import { createVisual } from './muon.visual';
import { optimizerKey } from '@/visuals/visualKeys';

/**
 * Muon: momentum + Newton–Schulz orthogonalisation of each 2-D update. One momentum buffer (4 B/param);
 * embeddings / LM head / gains use AdamW (8 B/param). Each NS iteration on an m×n matrix (m ≤ n) costs
 * ≈ 4m²n + 2m³ FLOPs → ≈ 5·min(m, n) FLOPs per parameter per iteration (≈ 25·min(m,n) for 5 steps).
 * Dense matrices have min = d_model; fine-grained MoE experts (d × f_e) have min(d, f_e).
 */

/** Parameter-weighted mean of min(m, n) over the stack's weight matrices. */
function meanMinDim(ctx: SimContext): number {
  const { dModel: d, nLayers: L } = ctx.model;
  const ffn = ctx.config.slots.ffn;
  if (ffn?.moduleId !== 'moe') return d;
  const p = ffn.params;
  const num = (k: string, fb: number) => (typeof p[k] === 'number' && Number.isFinite(p[k]) ? (p[k] as number) : fb);
  const fe = num('expertDim', d);
  const dl = Math.min(L, num('denseLayers', 0));
  const expert = (L - dl) * (num('numExperts', 0) + num('numShared', 0)) * 3 * d * fe;
  const other = L * 4 * d * d + dl * 3 * d * num('denseFfnDim', 4 * d);
  return expert + other > 0 ? (expert * Math.min(d, fe) + other * d) / (expert + other) : d;
}
export default defineModule({
  meta: {
    id: 'muon',
    name: 'Muon (orthogonalised momentum)',
    shortName: 'Muon',
    slot: 'optimizer',
    category: 'Optimizer & Memory',
    tags: ['newton-schulz', 'kimi', 'half-memory'],
    description: 'Orthogonalises the momentum of every weight matrix with a few Newton–Schulz iterations; ~2× compute-efficient vs AdamW in Moonlight with half the state.',
    paperCitation: { label: 'Liu et al. 2025 — Muon is Scalable for LLM Training (arXiv:2502.16982); Jordan 2024 blog', url: 'https://arxiv.org/abs/2502.16982' },
    color: '#e11d48',
    order: 2,
  },
  schema: {
    nsSteps: { type: 'int', label: 'Newton–Schulz steps', default: 5, min: 1, max: 10 },
    adamwFraction: { type: 'float', label: 'Params on AdamW', description: 'Embeddings, LM head, norms', default: 0.03, min: 0, max: 0.5, step: 0.01, advanced: true },
  },
  computeMetrics: (ctx, p) => {
    const fa = p.adamwFraction;
    const state = 4 * (1 - fa) + 8 * fa;
    return {
      optimizer: {
        stateBytesPerParam: state,
        flopsPerParam: (1 - fa) * p.nsSteps * 5 * meanMinDim(ctx) + 14 * fa,
        bytesPerParam: 2 + 2 * state + 8 + 2 + (1 - fa) * p.nsSteps * 4,
      },
    };
  },
  compatibility: (ctx) =>
    ctx.parallel.zeroStage >= 1
      ? [{ severity: 'info' as const, message: 'Muon needs whole matrices for Newton–Schulz: ZeRO-sharded states are gathered per matrix (distributed Muon)' }]
      : [],
  inspect: (p, ctx, r) => ({
    ...optimizerInspect(r, [{ label: 'NS iterate', shape: `X ∈ ℝ^{${ctx.model.dModel}×d_out}, ${p.nsSteps} iterations` }], [
      'Bₜ = μBₜ₋₁ + Gₜ',
      'Oₜ = NewtonSchulz₅(Bₜ):  X ← aX + b(XXᵀ)X + c(XXᵀ)²X,  (a,b,c) = (3.4445, −4.7750, 2.0315)',
      'Wₜ = Wₜ₋₁ − η·0.2·√max(m,n)·Oₜ   (Moonlight update-RMS matching)',
      `NS cost ≈ 5·min(m,n) FLOPs / param / iteration → ${Math.round(5 * p.nsSteps * meanMinDim(ctx)).toLocaleString()} FLOPs / param`,
    ], ['Introduced by K. Jordan (2024, kellerjordan.github.io/posts/muon); scaled to 16B MoE in Moonlight.']),
    visualKey: optimizerKey('muon', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
