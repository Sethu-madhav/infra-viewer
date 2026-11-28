import type { InspectInfo, Issue, MetricContribution, SimContext, SimulationResult } from '@/core/types';
import { fmtBytes, fmtCount, fmtPct } from '@/engine/format';

/**
 * Eager attention keeps the softmax probabilities (and, with dropout, mask + dropped probs)
 * for backward: 5·a·s² bytes per layer per sequence in 16-bit (Korthikanti et al. 2205.05198 §4.1)
 * = 2.5 elements · n_heads · s per token.
 */
export const EAGER_QUADRATIC_ELEMS_PER_SCORE = 2.5;
/**
 * Forward HBM traffic per attention score when S = QKᵀ is materialised: write S (fp32, 4 B),
 * read it for softmax (4 B), write P (2 B), read P for P·V (2 B).
 */
export const EAGER_BYTES_PER_SCORE = 12;

/** Mean attended context for causal attention, optionally capped by a sliding window. */
export function causalMeanContext(seqLen: number, window?: number): number {
  if (!window || window >= seqLen) return (seqLen + 1) / 2;
  return window - (window * (window - 1)) / (2 * seqLen);
}

export interface AttentionShape {
  nHeads: number;
  /** Per-head dimension of Q·Kᵀ (MLA: nope + rope). */
  qkHeadDim: number;
  vHeadDim: number;
  /** All attention parameters in one layer. */
  params: number;
  /** Parameters participating in matmuls (excludes norm gains / biases). */
  matmulParams: number;
  /** KV-cache elements per token (K + V, or the MLA latent). */
  kvElems: number;
  /** Activation elements per token saved for backward (context-independent). */
  actElems: number;
  window?: number;
  /**
   * Fraction (0..1) of layers that use the sliding window when `window` is set; the rest attend to
   * the full causal context (interleaved local/global stacks). Defaults to 1 (every layer local).
   */
  localFraction?: number;
}

/** Turn an attention shape into a `MetricContribution` (FLOPs, memory terms, eager vs fused). */
export function attentionMetrics(ctx: SimContext, a: AttentionShape): MetricContribution {
  const s = ctx.training.seqLen;
  const fused = ctx.kernel.fusedAttention;
  const scoresPerToken = a.nHeads * s; // eager materialises full rows even when masked
  const windowed = !!a.window && a.window < s;
  const localFrac = windowed ? Math.min(1, Math.max(0, a.localFraction ?? 1)) : 1;
  // Interleaved local/global: layer-weighted mean of the windowed and full causal contexts.
  const meanCtx = windowed ? localFrac * causalMeanContext(s, a.window) + (1 - localFrac) * causalMeanContext(s) : causalMeanContext(s);
  return {
    paramsPerLayer: a.params,
    activeParamsPerLayer: a.params,
    matmulFlopsPerTokenPerLayer: 2 * a.matmulParams,
    attnFlopsPerTokenPerLayer: 2 * a.nHeads * (a.qkHeadDim + a.vHeadDim) * meanCtx,
    kvCacheElemsPerTokenPerLayer: a.kvElems,
    activationElemsPerTokenPerLayer: a.actElems,
    quadraticActivationElemsPerTokenPerLayer: fused ? 0 : EAGER_QUADRATIC_ELEMS_PER_SCORE * scoresPerToken,
    extraHbmBytesPerTokenPerLayer: fused ? 0 : EAGER_BYTES_PER_SCORE * scoresPerToken,
    ...(windowed ? { attentionWindow: a.window, attentionLocalFraction: localFrac } : {}),
  };
}

/** Standard GQA-family projection shape: Q (n_h), K/V (n_kv), O. */
export function groupedShape(ctx: SimContext, kvHeads: number, bias: boolean, window?: number, localFraction?: number): AttentionShape {
  const { dModel: d, nHeads: h, headDim: hd } = ctx.model;
  const kv = Math.max(1, Math.min(kvHeads, h));
  const matmulParams = d * h * hd + 2 * d * kv * hd + h * hd * d;
  const biasParams = bias ? (h + 2 * kv) * hd + d : 0;
  return {
    nHeads: h,
    qkHeadDim: hd,
    vHeadDim: hd,
    params: matmulParams + biasParams,
    matmulParams,
    kvElems: 2 * kv * hd, // per token; a sliding window caps the tokens held (engine: min(seqLen, W))
    // QKV input + Q + K + V + attention output (input to O-proj)
    actElems: d + h * hd + 2 * kv * hd + h * hd,
    window,
    localFraction,
  };
}

export function kvHeadIssues(ctx: SimContext, kvHeads: number): Issue[] {
  const h = ctx.model.nHeads;
  const out: Issue[] = [];
  if (kvHeads > h) out.push({ severity: 'error', message: `numKvHeads (${kvHeads}) exceeds nHeads (${h})` });
  else if (h % kvHeads !== 0) out.push({ severity: 'error', message: `nHeads (${h}) must be divisible by numKvHeads (${kvHeads})` });
  if (ctx.parallel.tp > kvHeads)
    out.push({ severity: 'warning', message: `TP=${ctx.parallel.tp} > ${kvHeads} KV heads: KV projections are replicated across TP ranks` });
  return out;
}

export function modelShapeIssues(ctx: SimContext): Issue[] {
  const { dModel, nHeads, headDim } = ctx.model;
  return dModel === nHeads * headDim
    ? []
    : [{ severity: 'info', message: `nHeads·headDim = ${nHeads * headDim} ≠ dModel ${dModel} (decoupled head dim)` }];
}

/** Common stats block for attention inspectors. */
export function attentionStats(r: SimulationResult): NonNullable<InspectInfo['stats']> {
  return [
    { label: 'KV cache / token', value: fmtBytes(r.kvCache.bytesPerToken) },
    { label: 'KV cache / sequence', value: fmtBytes(r.kvCache.bytesPerSequence) },
    { label: 'Reduction vs MHA', value: fmtPct(r.kvCache.reductionVsMha) },
    { label: 'Attention FLOP share', value: fmtPct(r.flops.attentionFraction) },
    { label: 'Params / layer (attn)', value: fmtCount(r.contributions.attention.paramsPerLayer ?? 0) },
  ];
}
