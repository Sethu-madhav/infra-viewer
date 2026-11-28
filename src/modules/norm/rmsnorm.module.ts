import { defineModule } from '@/core/defineModule';
import { NORM_SCHEMA, normInspect, normIssues, normMetrics } from '../_shared/norm';
import { createMicroVisual, createVisual } from './rmsnorm.visual';
import { normKey } from '@/visuals/visualKeys';

/** RMSNorm: x / RMS(x) · γ — no mean subtraction, no bias (Llama, DeepSeek). */
export default defineModule({
  meta: {
    id: 'rmsnorm',
    name: 'RMSNorm',
    shortName: 'RMS',
    slot: 'norm',
    category: 'Normalization',
    tags: ['llama', 'deepseek', 'cheap'],
    description: 'Root-mean-square normalisation with a learned gain: no mean subtraction or bias. ~10–40% faster than LayerNorm in eager mode; memory-bandwidth-bound (similar speed) when compiled. Equally stable.',
    paperCitation: { label: 'Zhang & Sennrich 2019 — RMSNorm (arXiv:1910.07467)', url: 'https://arxiv.org/abs/1910.07467' },
    color: '#2dd4bf',
    order: 0,
  },
  schema: NORM_SCHEMA,
  computeMetrics: (ctx, p) => normMetrics(ctx, p, 1),
  compatibility: (ctx, p) => normIssues(ctx, p),
  inspect: (p, ctx, r) => ({ ...normInspect('RMSNorm', 'y = x / √(mean(x²) + ε) · γ', p, ctx, r), visualKey: normKey('rms', p) }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
