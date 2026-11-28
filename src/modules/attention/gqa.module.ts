import { defineModule } from '@/core/defineModule';
import { attentionMetrics, attentionStats, groupedShape, kvHeadIssues, modelShapeIssues } from '../_shared/attention';
import { createMicroVisual, createVisual } from './gqa.visual';
import { groupedAttentionKey } from '@/visuals/visualKeys';

/** Grouped-query attention: n_h query heads share n_kv K/V heads (Llama 2 70B, Llama 3). */
export default defineModule({
  meta: {
    id: 'gqa',
    name: 'Grouped-Query Attention',
    shortName: 'GQA',
    slot: 'attention',
    category: 'Attention Mechanism',
    tags: ['llama-3', 'kv-sharing', 'inference'],
    description: 'Query heads are split into groups that share one key/value head — near-MHA quality with an n_h/n_kv smaller KV cache.',
    paperCitation: { label: 'Ainslie et al. 2023 — GQA (arXiv:2305.13245)', url: 'https://arxiv.org/abs/2305.13245' },
    color: '#fb923c',
    order: 1,
  },
  schema: {
    numKvHeads: { type: 'int', label: 'KV heads', default: 8, min: 1, max: 256, scale: 'pow2' },
    qkvBias: { type: 'bool', label: 'QKV / out bias', default: false },
  },
  computeMetrics: (ctx, p) => attentionMetrics(ctx, groupedShape(ctx, p.numKvHeads, p.qkvBias)),
  compatibility: (ctx, p) => [...kvHeadIssues(ctx, p.numKvHeads), ...modelShapeIssues(ctx)],
  inspect: (p, ctx, r) => {
    const { dModel: d, nHeads: h, headDim: hd } = ctx.model;
    const g = h / p.numKvHeads;
    return {
      tensorIO: [
        { label: 'Q proj', shape: `[B, L, ${d}] → [B, L, ${h}, ${hd}]` },
        { label: 'KV proj', shape: `[B, L, ${d}] → 2 × [B, L, ${p.numKvHeads}, ${hd}]` },
        { label: 'Scores', shape: `[B, ${h}, L, ${hd}] × [B, ${p.numKvHeads}→${h}, ${hd}, L] → [B, ${h}, L, L]` },
      ],
      equations: [
        `headᵢ = softmax(QᵢK_⌊i/g⌋ᵀ / √d_h)·V_⌊i/g⌋,   g = n_h / n_kv = ${g}`,
        `KV cache / token / layer = 2·n_kv·d_h = ${2 * p.numKvHeads * hd}   (= MHA / ${g})`,
      ],
      notes: ['KV heads are broadcast across each query group inside the kernel; no extra FLOPs vs MHA in the attention core.'],
      stats: attentionStats(r),
      visualKey: groupedAttentionKey('gqa', p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
