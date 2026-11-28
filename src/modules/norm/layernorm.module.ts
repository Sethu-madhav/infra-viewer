import { defineModule } from '@/core/defineModule';
import { NORM_SCHEMA, normInspect, normIssues, normMetrics } from '../_shared/norm';
import { createMicroVisual, createVisual } from './layernorm.visual';
import { normKey } from '@/visuals/visualKeys';

/** LayerNorm: (x − μ)/σ · γ + β (GPT-2/3, BERT). */
export default defineModule({
  meta: {
    id: 'layernorm',
    name: 'LayerNorm',
    shortName: 'LN',
    slot: 'norm',
    category: 'Normalization',
    tags: ['gpt-3', 'classic', 'bias'],
    description: 'Mean/variance normalisation across features with learned gain and bias.',
    paperCitation: { label: 'Ba et al. 2016 — Layer Normalization (arXiv:1607.06450)', url: 'https://arxiv.org/abs/1607.06450' },
    color: '#5eead4',
    order: 1,
  },
  schema: NORM_SCHEMA,
  computeMetrics: (ctx, p) => normMetrics(ctx, p, 2),
  compatibility: (ctx, p) => normIssues(ctx, p),
  inspect: (p, ctx, r) => ({ ...normInspect('LayerNorm', 'y = (x − μ) / √(σ² + ε) · γ + β', p, ctx, r), visualKey: normKey('layer', p) }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
