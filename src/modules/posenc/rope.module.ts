import { defineModule } from '@/core/defineModule';
import { createMicroVisual, createVisual } from './rope.visual';
import { ropeKey } from '@/visuals/visualKeys';

/** RoPE: rotate (q, k) pairs by position-dependent angles θ_i = base^(−2i/d). No parameters, ~free FLOPs. */
export default defineModule({
  meta: {
    id: 'rope',
    name: 'Rotary Position Embedding',
    shortName: 'RoPE',
    slot: 'posenc',
    category: 'Positional Encoding',
    tags: ['relative', 'rotary', 'llama'],
    description: 'Encodes position by rotating query/key feature pairs; dot products then depend only on relative offset.',
    paperCitation: { label: 'Su et al. 2021 — RoFormer (arXiv:2104.09864)', url: 'https://arxiv.org/abs/2104.09864' },
    color: '#6799f8',
    order: 0,
  },
  schema: {
    theta: { type: 'float', label: 'Base θ', description: 'Rotary base frequency (10k GPT-NeoX, 500k Llama 3)', default: 10000, min: 100, max: 100_000_000, scale: 'log' },
    rotaryPct: { type: 'float', label: 'Rotary fraction', description: 'Fraction of head dim rotated', default: 1, min: 0.1, max: 1, step: 0.05, advanced: true },
  },
  computeMetrics: () => ({}),
  compatibility: (ctx, p) => {
    const lambdaMax = 2 * Math.PI * p.theta;
    return ctx.training.seqLen > lambdaMax
      ? [{ severity: 'warning' as const, message: `seqLen ${ctx.training.seqLen} exceeds the longest RoPE wavelength 2πθ ≈ ${Math.round(lambdaMax)}; raise θ` }]
      : [];
  },
  inspect: (p, ctx) => {
    const hd = ctx.model.headDim;
    return {
      tensorIO: [
        { label: 'Q, K rotate', shape: `[B, L, n_h, ${hd}] → [B, L, n_h, ${hd}]` },
        { label: 'cos/sin cache', shape: `[L, ${Math.round((hd * p.rotaryPct) / 2)}]` },
      ],
      equations: [
        'θᵢ = base^(−2i / d_h),  i = 0 … d_h/2 − 1',
        'R(m)·[x₂ᵢ, x₂ᵢ₊₁] = [x₂ᵢ cos mθᵢ − x₂ᵢ₊₁ sin mθᵢ,  x₂ᵢ sin mθᵢ + x₂ᵢ₊₁ cos mθᵢ]',
        '⟨R(m)q, R(n)k⟩ = f(q, k, m − n)',
      ],
      notes: ['Zero parameters; fused into the QKV / attention kernel in practice.', `Longest wavelength 2πθ ≈ ${Math.round(2 * Math.PI * p.theta).toLocaleString()} tokens.`],
      stats: [
        { label: 'Base θ', value: p.theta.toLocaleString() },
        { label: 'Rotated dims / head', value: String(Math.round(hd * p.rotaryPct)) },
      ],
      visualKey: ropeKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
