import type { Issue } from '@/core/types';
import { defineModule } from '@/core/defineModule';
import { createMicroVisual, createVisual } from './yarn.visual';
import { yarnKey } from '@/visuals/visualKeys';

/** YaRN: NTK-by-parts interpolation of RoPE frequencies + attention temperature 0.1·ln(s) + 1. */
export default defineModule({
  meta: {
    id: 'yarn',
    name: 'YaRN (RoPE context extension)',
    shortName: 'YaRN',
    slot: 'posenc',
    category: 'Positional Encoding',
    tags: ['rotary', 'long-context', 'interpolation'],
    description: 'Extends a RoPE model’s context by interpolating low frequencies, keeping high frequencies, and rescaling attention temperature.',
    paperCitation: { label: 'Peng et al. 2023 — YaRN (arXiv:2309.00071)', url: 'https://arxiv.org/abs/2309.00071' },
    color: '#5fa8d3',
    order: 1,
  },
  schema: {
    theta: { type: 'float', label: 'Base θ', default: 10000, min: 100, max: 100_000_000, scale: 'log' },
    scaleFactor: { type: 'float', label: 'Scale factor s', description: 'Context extension ratio', default: 4, min: 1, max: 64, step: 0.5, scale: 'log' },
    originalContext: { type: 'int', label: 'Original context', default: 4096, min: 512, max: 262144, scale: 'pow2', unit: 'tokens' },
  },
  computeMetrics: () => ({}),
  compatibility: (ctx, p) => {
    const target = p.originalContext * p.scaleFactor;
    const out: Issue[] = [{ severity: 'info', message: `YaRN s=${p.scaleFactor}: ${p.originalContext.toLocaleString()} → ${Math.round(target).toLocaleString()} tokens, temperature √t = ${(0.1 * Math.log(p.scaleFactor) + 1).toFixed(3)}` }];
    if (ctx.training.seqLen > target) out.push({ severity: 'warning', message: `seqLen ${ctx.training.seqLen} exceeds the YaRN-extended context ${Math.round(target)}` });
    return out;
  },
  inspect: (p, ctx) => ({
    tensorIO: [{ label: 'Q, K rotate', shape: `[B, L, n_h, ${ctx.model.headDim}] → same` }],
    equations: [
      'r(d) = L_orig / λ_d   (wavelengths per original context)',
      'γ(r) = 0 if r < α;  1 if r > β;  (r − α)/(β − α) otherwise   (α = 1, β = 32)',
      "θ'_d = (1 − γ)·θ_d / s + γ·θ_d",
      '√(1/t) = 0.1·ln(s) + 1   (softmax temperature)',
    ],
    notes: [
      'Typically applied as a short fine-tune (≈0.1% of pretraining tokens) after RoPE pretraining (DeepSeek-V3: 4K → 128K).',
      'Slow pairs (r < 1) are interpolated, so their angles stay inside the range seen at L_orig.',
    ],
    stats: [
      { label: 'Extended context', value: `${Math.round(p.originalContext * p.scaleFactor).toLocaleString()} tokens` },
      { label: 'Attention scale', value: (0.1 * Math.log(p.scaleFactor) + 1).toFixed(3) },
    ],
    visualKey: yarnKey(p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
