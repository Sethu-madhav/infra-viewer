import { defineModule } from '@/core/defineModule';
import type { Issue } from '@/core/types';
import type { ExtendedContribution } from '@/engine/extensions';
import { fmtBytes, fmtCount, fmtPct, fmtTime } from '@/engine/format';
import { createMicroVisual, createVisual } from './moe.visual';
import { moeKey } from '@/visuals/visualKeys';

/**
 * Fine-grained MoE with shared experts (DeepSeekMoE). Each MoE layer: E routed SwiGLU experts of
 * width f_e, S always-on shared experts, router W_r ∈ ℝ^{d×E}; each token visits top-K routed experts.
 * The first `denseLayers` layers use a dense SwiGLU of width `denseFfnDim` (DeepSeek-V3: 3 × 18432).
 * All per-layer numbers are averaged over nLayers.
 */
export default defineModule({
  meta: {
    id: 'moe',
    name: 'Mixture of Experts (fine-grained + shared)',
    shortName: 'MoE',
    slot: 'ffn',
    category: 'FFN / MLP Layer',
    tags: ['sparse', 'deepseek', 'expert-parallel'],
    description: 'Replaces the FFN with many small experts; a router sends each token to its top-K, decoupling total parameters from per-token compute.',
    paperCitation: { label: 'Dai et al. 2024 — DeepSeekMoE (arXiv:2401.06066)', url: 'https://arxiv.org/abs/2401.06066' },
    color: '#14b8a6',
    order: 3,
  },
  schema: {
    numExperts: { type: 'int', label: 'Routed experts E', default: 64, min: 2, max: 1024, scale: 'log' },
    topK: { type: 'int', label: 'Top-K', default: 6, min: 1, max: 32 },
    numShared: { type: 'int', label: 'Shared experts', default: 1, min: 0, max: 8 },
    expertDim: { type: 'int', label: 'Expert hidden dim f_e', default: 1408, min: 128, max: 65536, step: 64, scale: 'log' },
    capacityFactor: { type: 'float', label: 'Capacity factor', description: 'Expert buffer padding (1.0 = dropless)', default: 1.25, min: 1, max: 2, step: 0.05 },
    denseLayers: { type: 'int', label: 'Dense layers (non-MoE)', default: 1, min: 0, max: 256 },
    denseFfnDim: { type: 'int', label: 'Dense-layer FFN dim', default: 10944, min: 256, max: 131072, step: 128, scale: 'log' },
    nodeLimit: { type: 'int', label: 'Node-limited routing (0 = off)', description: 'Max nodes a token is dispatched to; IB traffic is deduplicated per node', default: 0, min: 0, max: 16, advanced: true },
  },
  computeMetrics: (ctx, p) => {
    const { dModel: d, nLayers: L } = ctx.model;
    const dl = Math.min(p.denseLayers, L);
    const moeL = L - dl;
    const frac = moeL / L;
    const k = Math.min(p.topK, p.numExperts);
    const expert = 3 * d * p.expertDim;
    const router = d * p.numExperts;
    const dense = 3 * d * p.denseFfnDim;
    const avg = (denseVal: number, moeVal: number) => (dl * denseVal + moeL * moeVal) / L;
    // Node-limited routing only dedups traffic when the EP group spans scale-up domains (matches compatibility()).
    const interNode = ctx.parallel.ep * ctx.parallel.tp > ctx.cluster.accelerator.scaleUpDomain;
    const fanout = interNode && p.nodeLimit > 0 ? Math.min(k, p.nodeLimit) : k;
    /*
     * Fine-grained grouped GEMMs (many narrow experts) lose efficiency to token permutation / dispatch
     * and narrow-N tiles compared with one dense GEMM: a smooth width term f_e / (f_e + 320) times a
     * mild expert-count penalty (≤ 6% at E ≥ 256). Dense layers run at full efficiency.
     */
    const moeGemmEff = (p.expertDim / (p.expertDim + 320)) * (1 - 0.06 * Math.min(1, Math.log2(Math.max(2, p.numExperts)) / 8));
    const c: ExtendedContribution = {
      paramsPerLayer: avg(dense, (p.numExperts + p.numShared) * expert + router),
      activeParamsPerLayer: avg(dense, (k + p.numShared) * expert + router),
      expertParamsPerLayer: frac * p.numExperts * expert,
      // Useful FLOPs only (MFU numerator); capacity padding is reported separately (HFU / step time).
      matmulFlopsPerTokenPerLayer: avg(2 * dense, 2 * (k * expert + p.numShared * expert + router)),
      paddingFlopsPerTokenPerLayer: avg(0, 2 * k * (p.capacityFactor - 1) * expert),
      // SwiGLU saves input + gate + up + act(gate) + product per expert visit (d + 4·f).
      activationElemsPerTokenPerLayer: avg(d + 4 * p.denseFfnDim, d + 2 * p.numExperts + k * p.capacityFactor * (d + 4 * p.expertDim) + p.numShared * 4 * p.expertDim),
      // Selective recompute drops the SwiGLU nonlinearity outputs (act(gate) + product = 2·f per expert visit).
      selectiveRecomputeElemsPerTokenPerLayer: avg(2 * p.denseFfnDim, k * p.capacityFactor * 2 * p.expertDim + p.numShared * 2 * p.expertDim),
      a2aElemsPerTokenPerLayer: frac * d * p.capacityFactor * fanout,
      layerFraction: frac,
      groupedGemmEfficiency: avg(1, moeGemmEff),
    };
    return c;
  },
  compatibility: (ctx, p) => {
    const out: Issue[] = [];
    const ep = ctx.parallel.ep;
    if (p.topK > p.numExperts) out.push({ severity: 'error', message: `topK ${p.topK} > ${p.numExperts} experts` });
    if (ep > p.numExperts) out.push({ severity: 'warning', message: `EP=${ep} exceeds ${p.numExperts} experts: some ranks hold no expert` });
    else if (p.numExperts % ep !== 0) out.push({ severity: 'warning', message: `${p.numExperts} experts not divisible by EP=${ep}: uneven expert placement` });
    if (p.denseLayers >= ctx.model.nLayers) out.push({ severity: 'warning', message: 'All layers are dense — the MoE block is never used' });
    if (ep === 1 && p.numExperts >= 32) out.push({ severity: 'info', message: 'EP=1: every data-parallel rank stores all experts' });
    if (p.capacityFactor > 1) out.push({ severity: 'info', message: `Capacity factor ${p.capacityFactor}: expert GEMMs padded by ${fmtPct(p.capacityFactor - 1, 0)} (counted in HFU, not MFU); overflow tokens dropped` });
    if (p.nodeLimit > 0 && ep * ctx.parallel.tp <= ctx.cluster.accelerator.scaleUpDomain)
      out.push({ severity: 'info', message: 'Node-limited routing has no effect: the EP group fits in one scale-up domain' });
    return out;
  },
  inspect: (p, ctx, r) => {
    const d = ctx.model.dModel;
    const tokMb = (ctx.training.microBatchSeqs * ctx.training.seqLen) / ctx.parallel.cp;
    const perExpert = (tokMb * ctx.parallel.ep * p.topK) / p.numExperts;
    return {
      tensorIO: [
        { label: 'Router', shape: `[T, ${d}] × [${d}, ${p.numExperts}] → top-${p.topK} ids + gates` },
        { label: 'Dispatch (A2A)', shape: `[T, ${d}] → [${p.numExperts / Math.min(ctx.parallel.ep, p.numExperts)} local experts, ~${Math.round(perExpert)} tok, ${d}]` },
        { label: 'Expert', shape: `[n_e, ${d}] → [n_e, ${p.expertDim}] → [n_e, ${d}]` },
        { label: 'Combine (A2A)', shape: `Σₖ gₖ·[T, ${d}] → [T, ${d}]` },
      ],
      equations: [
        'sᵢ,ₜ = σ(uₜᵀeᵢ) + bᵢ   (DeepSeek-V3 sigmoid gate, aux-loss-free bias)',
        'gᵢ,ₜ = sᵢ,ₜ / Σⱼ∈TopK sⱼ,ₜ  if i ∈ TopK(s, K) else 0',
        'hₜ = uₜ + Σᵢ FFNᵢ^(s)(uₜ) + Σᵢ gᵢ,ₜ·FFNᵢ^(r)(uₜ)',
        `active/total per MoE layer = (K + S)/(E + S) = ${fmtPct((p.topK + p.numShared) / (p.numExperts + p.numShared))}`,
      ],
      notes: [
        'Switch Transformer (arXiv:2101.03961) introduced top-1 routing and capacity factors; DeepSeekMoE splits experts finely and isolates shared experts.',
        'All-to-all volume per token per MoE layer = K·d (dispatch) + K·d (combine), ×2 for backward. With FP8 activations, dispatch is FP8 and combine BF16 (1.5 B average).',
        'Backward: a token’s gradient reaches only the experts it was routed to and kept by (not dropped past capacity); shared experts take every token’s gradient.',
        'MFU counts 2·(K + S)·3·d·f_e + 2·d·E useful FLOPs; the (C − 1)·K expert slots of padding are hardware FLOPs only.',
        `Grouped-GEMM efficiency ≈ f_e/(f_e + 320)·(1 − 0.06·min(1, log₂E/8)) = ${fmtPct((p.expertDim / (p.expertDim + 320)) * (1 - 0.06 * Math.min(1, Math.log2(Math.max(2, p.numExperts)) / 8)))} of a dense GEMM (permutation + narrow expert tiles).`,
      ],
      stats: [
        { label: 'Total / active params', value: `${fmtCount(r.params.total)} / ${fmtCount(r.params.active)}` },
        { label: 'Tokens / expert / micro-batch', value: Math.round(perExpert).toLocaleString() },
        { label: 'A2A bytes / GPU / step', value: fmtBytes(r.comm.ep.bytesPerStep) },
        { label: 'A2A exposed', value: `${fmtTime(r.comm.ep.exposedS)} (${r.comm.ep.link})` },
      ],
      visualKey: moeKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
