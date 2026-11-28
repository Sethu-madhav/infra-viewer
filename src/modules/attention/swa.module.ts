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
    localLayerFraction: {
      type: 'float',
      label: 'Local (SWA) layer share',
      description: 'Fraction of layers using sliding-window attention (1 = every layer; <1 = interleaved local/global)',
      default: 1,
      min: 0.05,
      max: 1,
      step: 0.05,
      advanced: true,
    },
  },
  computeMetrics: (ctx, p) => attentionMetrics(ctx, groupedShape(ctx, p.numKvHeads, false, p.window, p.localLayerFraction)),
  compatibility: (ctx, p) => [
    ...kvHeadIssues(ctx, p.numKvHeads),
    ...modelShapeIssues(ctx),
    ...(p.window >= ctx.training.seqLen ? [{ severity: 'info' as const, message: `Window ${p.window} ≥ seqLen ${ctx.training.seqLen}: identical to full causal attention` }] : []),
  ],
  inspect: (p, ctx, r) => {
    const { dModel: d, nHeads: h, headDim: hd, nLayers } = ctx.model;
    const s = ctx.training.seqLen;
    const f = Math.min(1, Math.max(0, p.localLayerFraction ?? 1));
    const interleaved = f < 1;
    const localCtx = causalMeanContext(s, p.window);
    const fullCtx = causalMeanContext(s);
    const ringSteps = Math.min(ctx.parallel.cp - 1, Math.ceil(p.window / (s / ctx.parallel.cp)));
    return {
      tensorIO: [
        { label: 'QKV proj', shape: `[B, L, ${d}] → [B, L, ${h}+2·${p.numKvHeads}, ${hd}]` },
        { label: 'Banded scores', shape: `[B, ${h}, L, ${Math.min(p.window, s)}]` },
        { label: 'Rolling KV cache', shape: `[B, ${p.numKvHeads}, ${Math.min(p.window, s)}, ${hd}] × 2` },
      ],
      equations: [
        'Aᵢⱼ = softmax(qᵢkⱼᵀ/√d_h)  for  i − W < j ≤ i',
        `mean attended ctx (local) = W − W²/(2L) = ${Math.round(localCtx)}  (full causal: ${Math.round(fullCtx)})`,
        ...(interleaved
          ? [
              `interleaved: f_local = ${f.toFixed(2)} → mean ctx = f·${Math.round(localCtx)} + (1 − f)·${Math.round(fullCtx)} = ${Math.round(f * localCtx + (1 - f) * fullCtx)}`,
              `KV / sequence = n_layers·(f·min(L, W) + (1 − f)·L) tokens`,
            ]
          : [`receptive field ≈ W·n_layers = ${(p.window * nLayers).toLocaleString()} tokens`]),
      ],
      notes: [
        interleaved
          ? `Interleaved local/global: ${Math.round(f * 100)}% of layers keep a ring buffer of min(L, W) tokens; the global layers cache the full context.`
          : 'KV cache / token is the full per-token size; a sequence holds a ring buffer of min(L, W) tokens.',
        interleaved
          ? `Context parallel: local layers need KV from ⌈W / (L/cp)⌉ predecessors (${ringSteps} ring steps); global layers ring over all ${ctx.parallel.cp - 1}.`
          : `Context parallel: each rank only needs KV from ⌈W / (L/cp)⌉ predecessors (${ringSteps} ring steps).`,
      ],
      stats: attentionStats(r),
      visualKey: swaKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
