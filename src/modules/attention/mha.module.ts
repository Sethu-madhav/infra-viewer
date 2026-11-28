import { defineModule } from '@/core/defineModule';
import { attentionMetrics, attentionStats, groupedShape, modelShapeIssues } from '../_shared/attention';
import { createMicroVisual, createVisual } from './mha.visual';
import { groupedAttentionKey } from '@/visuals/visualKeys';

/** Multi-head attention: every query head has its own K and V head (n_kv = n_h). */
export default defineModule({
  meta: {
    id: 'mha',
    name: 'Multi-Head Attention',
    shortName: 'MHA',
    slot: 'attention',
    category: 'Attention Mechanism',
    tags: ['classic', 'gpt-3', 'full-kv'],
    description: 'The original transformer attention: n_h independent query, key and value heads. Largest KV cache.',
    paperCitation: { label: 'Vaswani et al. 2017 — Attention Is All You Need (arXiv:1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
    color: '#f59e0b',
    order: 0,
  },
  schema: {
    qkvBias: { type: 'bool', label: 'QKV / out bias', default: false },
  },
  computeMetrics: (ctx, p) => attentionMetrics(ctx, groupedShape(ctx, ctx.model.nHeads, p.qkvBias)),
  compatibility: (ctx) => modelShapeIssues(ctx),
  inspect: (p, ctx, r) => {
    const { dModel: d, nHeads: h, headDim: hd } = ctx.model;
    return {
      tensorIO: [
        { label: 'QKV proj', shape: `[B, L, ${d}] → 3 × [B, L, ${h}, ${hd}]` },
        { label: 'Scores', shape: `[B, ${h}, L, ${hd}] × [B, ${h}, ${hd}, L] → [B, ${h}, L, L]` },
        { label: 'Out proj', shape: `[B, L, ${h}·${hd}] → [B, L, ${d}]` },
      ],
      equations: [
        'headᵢ = softmax(QᵢKᵢᵀ / √d_h + M)·Vᵢ',
        'MHA(X) = Concat(head₁…head_h)·W_O',
        `KV cache / token / layer = 2·n_h·d_h = ${2 * h * hd}`,
      ],
      notes: ['Reference point for every KV-cache reduction figure in the app.'],
      stats: attentionStats(r),
      visualKey: groupedAttentionKey('mha', p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
