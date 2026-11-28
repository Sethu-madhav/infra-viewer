import { defineModule } from '@/core/defineModule';
import type { Issue, SimContext } from '@/core/types';
import { attentionMetrics, attentionStats, type AttentionShape } from '../_shared/attention';
import { createMicroVisual, createVisual } from './mla.visual';
import { mlaKey } from '@/visuals/visualKeys';

interface MlaParams {
  kvLoraRank: number;
  qLoraRank: number;
  ropeHeadDim: number;
  nopeHeadDim: number;
  vHeadDim: number;
}

/**
 * Multi-head latent attention (DeepSeek-V2/V3). K and V are up-projected from a shared latent
 * c_KV ∈ ℝ^{d_c}; only c_KV and a decoupled RoPE key k_R ∈ ℝ^{d_R} are cached → (d_c + d_R) per token.
 */
function mlaShape(ctx: SimContext, p: MlaParams): AttentionShape {
  const { dModel: d, nHeads: h } = ctx.model;
  const qk = p.nopeHeadDim + p.ropeHeadDim;
  const qMat = p.qLoraRank > 0 ? d * p.qLoraRank + p.qLoraRank * h * qk : d * h * qk;
  const kvMat = d * (p.kvLoraRank + p.ropeHeadDim) + p.kvLoraRank * h * (p.nopeHeadDim + p.vHeadDim);
  const oMat = h * p.vHeadDim * d;
  const matmulParams = qMat + kvMat + oMat;
  return {
    nHeads: h,
    qkHeadDim: qk,
    vHeadDim: p.vHeadDim,
    params: matmulParams + p.kvLoraRank + p.qLoraRank, // + latent RMSNorm gains
    matmulParams,
    kvElems: p.kvLoraRank + p.ropeHeadDim,
    // input, c_Q, Q heads, c_KV + k_R, up-projected K_nope + V, attention output
    actElems: d + p.qLoraRank + h * qk + p.kvLoraRank + p.ropeHeadDim + h * (p.nopeHeadDim + p.vHeadDim) + h * p.vHeadDim,
  };
}

export default defineModule({
  meta: {
    id: 'mla',
    name: 'Multi-Head Latent Attention',
    shortName: 'MLA',
    slot: 'attention',
    category: 'Attention Mechanism',
    tags: ['deepseek', 'low-rank', 'kv-compression'],
    description: 'Compresses keys and values into a small shared latent (plus a decoupled RoPE key); ~98% smaller KV cache than MHA with full multi-head expressiveness.',
    paperCitation: { label: 'DeepSeek-AI 2024 — DeepSeek-V2 (arXiv:2405.04434); V3 (arXiv:2412.19437)', url: 'https://arxiv.org/abs/2405.04434' },
    color: '#ef4444',
    order: 3,
  },
  schema: {
    kvLoraRank: { type: 'int', label: 'KV latent d_c', default: 512, min: 32, max: 4096, scale: 'pow2' },
    qLoraRank: { type: 'int', label: 'Query latent d_c′ (0 = none)', default: 1536, min: 0, max: 8192, step: 64 },
    ropeHeadDim: { type: 'int', label: 'Decoupled RoPE dim d_R', default: 64, min: 0, max: 256, step: 16 },
    nopeHeadDim: { type: 'int', label: 'Content (NoPE) head dim', default: 128, min: 16, max: 512, step: 16 },
    vHeadDim: { type: 'int', label: 'Value head dim', default: 128, min: 16, max: 512, step: 16 },
  },
  computeMetrics: (ctx, p) => {
    const h = ctx.model.nHeads;
    const qk = p.nopeHeadDim + p.ropeHeadDim;
    return {
      ...attentionMetrics(ctx, mlaShape(ctx, p)),
      // The latent c_KV and k_R are shared by all heads → replicated, not sharded, across TP ranks.
      kvTpReplicatedElemsPerTokenPerLayer: p.kvLoraRank + p.ropeHeadDim,
      /*
       * Selective recompute (DeepSeek-V3 §3.2.3): keep only the compact latents c_KV / c_Q and re-run
       * the up-projections in backward — drops the up-projected K_nope + V heads (and Q heads when
       * the query is low-rank) at the cost of their forward GEMMs.
       */
      selectiveRecomputeElemsPerTokenPerLayer: h * (p.nopeHeadDim + p.vHeadDim) + (p.qLoraRank > 0 ? h * qk : 0),
      selectiveRecomputeFlopsPerTokenPerLayer:
        2 * (p.kvLoraRank * h * (p.nopeHeadDim + p.vHeadDim) + (p.qLoraRank > 0 ? p.qLoraRank * h * qk : 0)),
    };
  },
  compatibility: (ctx, p) => {
    const out: Issue[] = [];
    const pe = ctx.config.slots.posenc?.moduleId;
    if (pe !== 'rope' && pe !== 'yarn' && p.ropeHeadDim > 0)
      out.push({ severity: 'info', message: `MLA with ${pe ?? 'no'} positional encoding: the ${p.ropeHeadDim} decoupled RoPE dims carry no rotation (set d_R = 0 to save cache)` });
    const mhaKv = 2 * ctx.model.nHeads * ctx.model.headDim;
    if (p.kvLoraRank >= mhaKv) out.push({ severity: 'warning', message: `KV latent ${p.kvLoraRank} ≥ 2·n_h·d_h = ${mhaKv}: no compression` });
    if (p.qLoraRank > ctx.model.dModel) out.push({ severity: 'info', message: 'Query latent wider than d_model adds parameters without compression' });
    return out;
  },
  inspect: (p, ctx, r) => {
    const { dModel: d, nHeads: h } = ctx.model;
    const qk = p.nopeHeadDim + p.ropeHeadDim;
    return {
      tensorIO: [
        { label: 'KV down-proj', shape: `[B, L, ${d}] → [B, L, ${p.kvLoraRank}] (c_KV) + [B, L, ${p.ropeHeadDim}] (k_R)` },
        { label: 'K/V up-proj', shape: `[B, L, ${p.kvLoraRank}] → [B, L, ${h}, ${p.nopeHeadDim}+${p.vHeadDim}]` },
        { label: 'Q path', shape: p.qLoraRank > 0 ? `[B, L, ${d}] → [B, L, ${p.qLoraRank}] → [B, L, ${h}, ${qk}]` : `[B, L, ${d}] → [B, L, ${h}, ${qk}]` },
        { label: 'Out proj', shape: `[B, L, ${h}·${p.vHeadDim}] → [B, L, ${d}]` },
      ],
      equations: [
        'c_KV = W_DKV·h,   k_C = W_UK·c_KV,   v_C = W_UV·c_KV',
        'k_R = RoPE(W_KR·h),   kᵢ = [k_Cᵢ ; k_R]',
        'qᵢ = [W_UQ·c_Q ; RoPE(W_QR·c_Q)],   c_Q = W_DQ·h',
        `cache / token / layer = d_c + d_R = ${p.kvLoraRank + p.ropeHeadDim}   vs MHA 2·n_h·d_h = ${2 * h * ctx.model.headDim}`,
        'Inference: W_UK absorbed into W_Q and W_UV into W_O (attend directly in latent space)',
      ],
      notes: [
        'Attention core runs with d_qk = nope + rope and d_v = v head dims (DeepSeek-V3: 192 / 128).',
        'Selective recompute keeps only c_KV / c_Q and re-runs the K/V (and Q) up-projections in backward (DeepSeek-V3 §3.2.3).',
      ],
      stats: attentionStats(r),
      visualKey: mlaKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
