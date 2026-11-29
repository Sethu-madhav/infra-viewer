import { defineModule } from '@/core/defineModule';
import type { ExtendedContribution } from '@/engine/extensions';
import { fmtBytes, fmtCount, fmtPct } from '@/engine/format';
import { createMicroVisual, createVisual } from './embedding.visual';
import { embeddingKey } from '@/visuals/visualKeys';

/**
 * Token embedding E ∈ ℝ^{V×d} and LM head W_out ∈ ℝ^{d×V} (shared when tied).
 * LM head forward = 2·V·d FLOPs per token; the loss materialises FP32 logits [tokens, V/tp].
 * Active params count only the head (V·d): the input lookup touches one row per token.
 */
export default defineModule({
  meta: {
    id: 'embedding',
    name: 'Token Embedding & LM Head',
    shortName: 'Embed',
    slot: 'embedding',
    category: 'Input & Embedding',
    tags: ['vocab', 'lm-head', 'tied-weights'],
    description: 'Lookup table mapping token ids to d_model vectors, plus the output projection to vocabulary logits (optionally weight-tied).',
    paperCitation: { label: 'Press & Wolf 2016 — Using the Output Embedding (weight tying)', url: 'https://arxiv.org/abs/1608.05859' },
    color: '#38bdf8',
    order: 0,
  },
  schema: {
    vocabSize: { type: 'int', label: 'Vocabulary size', default: 128256, min: 1000, max: 1_000_000, step: 1, scale: 'log', unit: 'tokens' },
    tied: { type: 'bool', label: 'Tie input & output embeddings', default: false },
  },
  computeMetrics: (ctx, p) => {
    const vd = p.vocabSize * ctx.model.dModel;
    const c: ExtendedContribution = {
      globalParams: p.tied ? vd : 2 * vd,
      // Only the LM head runs a matmul per token; the input embedding is a one-row table lookup.
      globalActiveParams: vd,
      // The head's V·d weights are read once, on the last pipeline stage.
      lmHeadParams: vd,
      globalFlopsPerToken: 2 * vd,
      globalActivationBytesPerToken: 4 * p.vocabSize,
    };
    return c;
  },
  compatibility: (ctx, p) => {
    const out = [];
    if (p.vocabSize % (128 * ctx.parallel.tp) !== 0)
      out.push({ severity: 'info' as const, message: `Vocab ${p.vocabSize} is usually padded to a multiple of 128·TP for vocab-parallel GEMMs` });
    if (p.tied && ctx.parallel.pp > 1)
      out.push({ severity: 'info' as const, message: 'Tied embeddings with PP: first and last stage both hold the table and all-reduce its gradient' });
    return out;
  },
  inspect: (p, ctx, r) => {
    const d = ctx.model.dModel;
    return {
      tensorIO: [
        { label: 'Lookup', shape: `[B, L] (ids) → [B, L, ${d}]` },
        { label: 'LM head', shape: `[B, L, ${d}] × [${d}, ${p.vocabSize}] → [B, L, ${p.vocabSize}]` },
        { label: 'Loss', shape: `softmax-xent([B, L, V]) → scalar` },
      ],
      equations: ['h₀ = E[x]   (E ∈ ℝ^{V×d})', 'logits = h_L · W_outᵀ,  W_out = E if tied', 'FLOPs/token (head) = 2·V·d'],
      notes: [
        'Logits are upcast to FP32 for the loss — V·4 bytes per token on the last pipeline stage (vocab-parallel over TP).',
        p.tied ? 'Tied: one V×d table serves both ends (common for small models).' : 'Untied: separate input table and output head (Llama 3, DeepSeek-V3).',
        'Backward is sparse on the input table (only looked-up rows) and dense on the head (every row).',
      ],
      stats: [
        { label: 'Embedding params', value: fmtCount(r.params.embedding) },
        { label: 'Share of total', value: fmtPct(r.params.embedding / Math.max(1, r.params.total)) },
        { label: 'Logits / micro-batch', value: fmtBytes((4 * p.vocabSize * ctx.training.microBatchSeqs * ctx.training.seqLen) / ctx.parallel.tp) },
      ],
      visualKey: embeddingKey(p),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
