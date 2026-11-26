import { defineModule } from '@/core/defineModule';
import { optimizerInspect } from '../_shared/optimizer';
import { createVisual } from './muon.visual';

/**
 * Muon: momentum + Newton–Schulz orthogonalisation of each 2-D update. One momentum buffer (4 B/param);
 * embeddings / LM head / gains use AdamW (8 B/param). Each NS iteration on an m×n matrix (m ≤ n) costs
 * ≈ 4m²n + 2m³ FLOPs → ≈ 5·d FLOPs per parameter per iteration for transformer matrices.
 */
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
        flopsPerParam: (1 - fa) * p.nsSteps * 5 * ctx.model.dModel + 14 * fa,
        bytesPerParam: 2 + 2 * state + 8 + 2 + (1 - fa) * p.nsSteps * 4,
      },
    };
  },
  compatibility: (ctx) =>
    ctx.parallel.zeroStage >= 1
      ? [{ severity: 'info' as const, message: 'Muon needs whole matrices for Newton–Schulz: ZeRO-sharded states are gathered per matrix (distributed Muon)' }]
      : [],
  inspect: (p, ctx, r) =>
    optimizerInspect(r, [{ label: 'NS iterate', shape: `X ∈ ℝ^{${ctx.model.dModel}×d_out}, ${p.nsSteps} iterations` }], [
      'Bₜ = μBₜ₋₁ + Gₜ',
      'Oₜ = NewtonSchulz₅(Bₜ):  X ← aX + b(XXᵀ)X + c(XXᵀ)²X,  (a,b,c) = (3.4445, −4.7750, 2.0315)',
      'Wₜ = Wₜ₋₁ − η·0.2·√max(m,n)·Oₜ   (Moonlight update-RMS matching)',
    ], ['Introduced by K. Jordan (2024, kellerjordan.github.io/posts/muon); scaled to 16B MoE in Moonlight.']),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
