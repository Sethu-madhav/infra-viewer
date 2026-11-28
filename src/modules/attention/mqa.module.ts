import { defineModule } from '@/core/defineModule';
import { attentionMetrics, attentionStats, groupedShape, modelShapeIssues } from '../_shared/attention';
import { createMicroVisual, createVisual } from './mqa.visual';
import { groupedAttentionKey } from '@/visuals/visualKeys';

/** Multi-query attention: all query heads share a single K/V head. */
export default defineModule({
  meta: {
    id: 'mqa',
    name: 'Multi-Query Attention',
    shortName: 'MQA',
    slot: 'attention',
    category: 'Attention Mechanism',
    tags: ['palm', 'kv-sharing', 'inference'],
    description: 'One shared key/value head for all queries: KV cache shrinks by n_h× at some quality cost.',
    paperCitation: { label: 'Shazeer 2019 — Fast Transformer Decoding (arXiv:1911.02150)', url: 'https://arxiv.org/abs/1911.02150' },
    color: '#fbbf24',
    order: 2,
  },
  schema: {},
  computeMetrics: (ctx) => attentionMetrics(ctx, groupedShape(ctx, 1, false)),
  compatibility: (ctx) => [
    ...modelShapeIssues(ctx),
    ...(ctx.parallel.tp > 1 ? [{ severity: 'info' as const, message: `MQA with TP=${ctx.parallel.tp}: the single KV head is replicated on every TP rank` }] : []),
  ],
  inspect: (p, ctx, r) => {
    const { dModel: d, nHeads: h, headDim: hd } = ctx.model;
    return {
      tensorIO: [
        { label: 'Q proj', shape: `[B, L, ${d}] → [B, L, ${h}, ${hd}]` },
        { label: 'KV proj', shape: `[B, L, ${d}] → 2 × [B, L, 1, ${hd}]` },
      ],
      equations: ['headᵢ = softmax(QᵢKᵀ / √d_h)·V   (single K, V)', `KV cache / token / layer = 2·d_h = ${2 * hd}   (= MHA / ${h})`],
      notes: ['Equivalent to GQA with n_kv = 1.'],
      stats: attentionStats(r),
      visualKey: groupedAttentionKey('mqa', p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
