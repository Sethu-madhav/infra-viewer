import { defineModule } from '@/core/defineModule';
import { NORM_SCHEMA, normInspect, normIssues, normMetrics } from '../_shared/norm';
import { createMicroVisual, createVisual } from './dyt.visual';
import { normKey } from '@/visuals/visualKeys';

/** DyT: y = γ·tanh(α·x) + β — an element-wise, reduction-free drop-in for LayerNorm. */
export default defineModule({
  meta: {
    id: 'dyt',
    name: 'Dynamic Tanh',
    shortName: 'DyT',
    slot: 'norm',
    category: 'Normalization',
    tags: ['norm-free', 'elementwise', '2025'],
    description: 'Replaces normalisation with a learnable scaled tanh: no mean/variance reduction, same γ/β as LayerNorm plus one scalar α.',
    paperCitation: { label: 'Zhu et al. 2025 — Transformers without Normalization (arXiv:2503.10622)', url: 'https://arxiv.org/abs/2503.10622' },
    color: '#f472b6',
    order: 2,
  },
  // Same keys as RMSNorm/LayerNorm → placement & QK-Norm carry over on hot-swap; α is DyT's own.
  schema: {
    ...NORM_SCHEMA,
    alpha: { type: 'float', label: 'Init α (slope)', default: 0.5, min: 0.1, max: 4.0, step: 0.1 },
  },
  computeMetrics: (ctx, p) => normMetrics(ctx, p, 2), // γ and β per channel (α is one scalar)
  compatibility: (ctx, p) => normIssues(ctx, p),
  inspect: (p, ctx, r) => {
    const info = normInspect('DyT', 'y = γ ⊙ tanh(α·x) + β', p, ctx, r);
    return { ...info, equations: [...info.equations, `α = ${p.alpha.toFixed(1)}   (init; one learnable scalar per layer)`], visualKey: normKey('dyt', p) };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
