import { defineModule } from '@/core/defineModule';
import type { SimContext } from '@/core/types';
import { optimizerInspect } from '../_shared/optimizer';
import { createVisual } from './muon.visual';
import { optimizerKey } from '@/visuals/visualKeys';

/**
 * Muon: momentum + Newton–Schulz orthogonalisation of each 2-D update. One momentum buffer (4 B/param);
 * embeddings / LM head / gains use AdamW (8 B/param). Each NS iteration on an m×n matrix (m ≤ n):
 * A = XXᵀ (2m²n) + B = bA + cA² (2m³) + BX (2m²n) = 4m²n + 2m³ FLOPs → 4m + 2m²/n per parameter.
 * Square d×d attention matrices: 6d; d×f FFN matrices: 4d + 2d²/f; fine-grained MoE experts (d × f_e)
 * use m = min(d, f_e). Under ZeRO ≥ 1 the BF16 momentum shards are gathered across DP first (Moonlight §2.3).
 */

/** NS FLOPs per parameter per iteration of an m×n matrix: 4·min + 2·min²/max. */
function nsPerParam(m: number, n: number): number {
  const a = Math.max(1, Math.min(m, n));
  const b = Math.max(1, Math.max(m, n));
  return 4 * a + (2 * a * a) / b;
}

/** Parameter-weighted mean NS FLOPs per parameter per iteration over the stack's weight matrices. */
function nsFlopsPerParamPerIter(ctx: SimContext): number {
  const { dModel: d, nLayers: L } = ctx.model;
  const ffn = ctx.config.slots.ffn;
  const p = ffn?.params ?? {};
  const num = (k: string, fb: number) => (typeof p[k] === 'number' && Number.isFinite(p[k]) ? (p[k] as number) : fb);
  // [parameter count, FLOPs per parameter] per matrix family; attention ≈ four d×d projections.
  const parts: [number, number][] = [[L * 4 * d * d, nsPerParam(d, d)]];
  if (ffn?.moduleId === 'moe') {
    const fe = num('expertDim', d);
    const fd = num('denseFfnDim', 4 * d);
    const dl = Math.min(L, num('denseLayers', 0));
    parts.push([(L - dl) * (num('numExperts', 0) + num('numShared', 0)) * 3 * d * fe, nsPerParam(d, fe)]);
    parts.push([dl * 3 * d * fd, nsPerParam(d, fd)]);
  } else {
    const f = num('ffnDim', 4 * d);
    const mats = ffn?.moduleId === 'relu-mlp' ? 2 : 3;
    parts.push([L * mats * d * f, nsPerParam(d, f)]);
  }
  const w = parts.reduce((a, [n]) => a + n, 0);
  return w > 0 ? parts.reduce((a, [n, c]) => a + n * c, 0) / w : nsPerParam(d, d);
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
    const { weightBytes: wb, gradBytes: gb, masterWeightBytes: mb } = ctx.numerics;
    return {
      optimizer: {
        stateBytesPerParam: state,
        flopsPerParam: (1 - fa) * p.nsSteps * nsFlopsPerParamPerIter(ctx) + 14 * fa,
        // g, states, master + weights, plus the NS iterate (BF16 read + write per iteration).
        bytesPerParam: gb + 2 * state + (mb > 0 ? 2 * mb + wb : 2 * wb) + (1 - fa) * p.nsSteps * 4,
        // Distributed Muon: gather the BF16 momentum of whole matrices across DP before NS (Moonlight §2.3).
        dpGatherBytesPerParam: 2 * (1 - fa),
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
      `NS cost = (4m²n + 2m³)/(mn) = 4m + 2m²/n FLOPs / param / iteration (m ≤ n) → ${Math.round(p.nsSteps * nsFlopsPerParamPerIter(ctx)).toLocaleString()} FLOPs / param`,
    ], [
      'Introduced by K. Jordan (2024, kellerjordan.github.io/posts/muon); scaled to 16B MoE in Moonlight.',
      'Under ZeRO ≥ 1 each matrix’s BF16 momentum is gathered across DP before Newton–Schulz (2 B/param extra traffic).',
    ]),
    visualKey: optimizerKey('muon', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
