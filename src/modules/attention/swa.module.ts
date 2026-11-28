import { defineModule } from '@/core/defineModule';
import { attentionMetrics, attentionStats, causalMeanContext, groupedShape, kvHeadIssues, modelShapeIssues } from '../_shared/attention';
import { createMicroVisual, createVisual } from './swa.visual';
import { swaKey } from '@/visuals/visualKeys';

/** Sliding-window attention: each token attends to the previous `window` tokens (Mistral 7B, GQA K/V). */
export default defineModule({
  meta: {
    id: 'swa',
    name: 'Sliding-Window Attention',
    shortName: 'SWA',
    slot: 'attention',
    category: 'Attention Mechanism',
    tags: ['mistral', 'local', 'long-context'],
    description: 'Attention restricted to a fixed local window; cost and KV cache become O(W) instead of O(L). Stacked layers still see W·layers tokens.',
    paperCitation: { label: 'Jiang et al. 2023 — Mistral 7B (arXiv:2310.06825)', url: 'https://arxiv.org/abs/2310.06825' },
    color: '#facc15',
    order: 4,
  },
  schema: {
    numKvHeads: { type: 'int', label: 'KV heads', default: 8, min: 1, max: 256, scale: 'pow2' },
    window: { type: 'int', label: 'Window W', default: 4096, min: 128, max: 262144, scale: 'pow2', unit: 'tokens' },
  },
  computeMetrics: (ctx, p) => attentionMetrics(ctx, groupedShape(ctx, p.numKvHeads, false, p.window)),
  compatibility: (ctx, p) => [
    ...kvHeadIssues(ctx, p.numKvHeads),
    ...modelShapeIssues(ctx),
    ...(p.window >= ctx.training.seqLen ? [{ severity: 'info' as const, message: `Window ${p.window} ≥ seqLen ${ctx.training.seqLen}: identical to full causal attention` }] : []),
  ],
  inspect: (p, ctx, r) => {
    const { dModel: d, nHeads: h, headDim: hd, nLayers } = ctx.model;
    const s = ctx.training.seqLen;
    return {
      tensorIO: [
        { label: 'QKV proj', shape: `[B, L, ${d}] → [B, L, ${h}+2·${p.numKvHeads}, ${hd}]` },
        { label: 'Banded scores', shape: `[B, ${h}, L, ${Math.min(p.window, s)}]` },
        { label: 'Rolling KV cache', shape: `[B, ${p.numKvHeads}, ${Math.min(p.window, s)}, ${hd}] × 2` },
      ],
      equations: [
        'Aᵢⱼ = softmax(qᵢkⱼᵀ/√d_h)  for  i − W < j ≤ i',
        `mean attended ctx = W − W²/(2L) = ${Math.round(causalMeanContext(s, p.window))}  (full causal: ${Math.round((s + 1) / 2)})`,
        `receptive field ≈ W·n_layers = ${(p.window * nLayers).toLocaleString()} tokens`,
      ],
      notes: [
        'KV cache / token is the full per-token size; a sequence holds a ring buffer of min(L, W) tokens.',
        `Context parallel: each rank only needs KV from ⌈W / (L/cp)⌉ predecessors (${Math.min(ctx.parallel.cp - 1, Math.ceil(p.window / (s / ctx.parallel.cp)))} ring steps).`,
      ],
      stats: attentionStats(r),
      visualKey: swaKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
