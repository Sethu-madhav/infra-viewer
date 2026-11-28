import type { InspectInfo, Issue, MetricContribution, ParamSchema, SimContext, SimulationResult } from '@/core/types';
import { fmtCount, fmtPct } from '@/engine/format';

/** Shared norm schema (identical keys for RMSNorm / LayerNorm hot-swap). */
export const NORM_SCHEMA = {
  placement: {
    type: 'enum',
    label: 'Placement',
    default: 'pre',
    options: [
      { value: 'pre', label: 'Pre-norm' },
      { value: 'post', label: 'Post-norm' },
      { value: 'sandwich', label: 'Sandwich (pre + post)' },
    ],
  },
  qkNorm: { type: 'bool', label: 'QK-Norm', description: 'Normalise queries and keys per head before the dot product', default: false },
} as const satisfies ParamSchema;

export interface NormParams {
  placement: string;
  qkNorm: boolean;
}

/**
 * Norm accounting. `paramsPerVector` = 1 (RMSNorm gain γ) or 2 (LayerNorm γ, β).
 * Each norm saves its input (d elements per token) for backward (Korthikanti: 2·s·b·h bytes per LN).
 * Norms are cheap elementwise ops that modern selective recompute drops and re-runs in backward
 * (Megatron `--recompute-modules=layernorm`; DeepSeek-V3 §3.2.3), so their outputs are marked selective.
 * `extraScalarsPerNorm` adds per-site scalar parameters (DyT's learnable α).
 */
export function normMetrics(ctx: SimContext, p: NormParams, paramsPerVector: number, extraScalarsPerNorm = 0): MetricContribution {
  const { dModel: d, headDim, nHeads } = ctx.model;
  const norms = p.placement === 'sandwich' ? 4 : 2;
  const qkSites = p.qkNorm ? 2 : 0;
  const qk = qkSites * (headDim * paramsPerVector + extraScalarsPerNorm);
  const perLayer = norms * (d * paramsPerVector + extraScalarsPerNorm) + qk;
  const finalNorm = p.placement === 'post' ? 0 : d * paramsPerVector + extraScalarsPerNorm;
  const elems = norms * d + (p.qkNorm ? 2 * nHeads * headDim : 0);
  return {
    paramsPerLayer: perLayer,
    activeParamsPerLayer: perLayer,
    globalParams: finalNorm,
    activationElemsPerTokenPerLayer: elems,
    selectiveRecomputeElemsPerTokenPerLayer: elems,
  };
}

export function normIssues(ctx: SimContext, p: NormParams): Issue[] {
  const out: Issue[] = [];
  if (p.placement === 'post' && ctx.model.nLayers > 24)
    out.push({ severity: 'warning', message: `Post-norm with ${ctx.model.nLayers} layers: gradients near the input vanish without careful warm-up (Xiong et al. 2020)` });
  if (p.qkNorm && ctx.config.slots.attention?.moduleId === 'mla')
    out.push({ severity: 'info', message: 'MLA already normalises its compressed latents; QK-Norm applies to the up-projected heads' });
  return out;
}

export function normInspect(name: string, formula: string, p: NormParams, ctx: SimContext, r: SimulationResult): InspectInfo {
  const d = ctx.model.dModel;
  return {
    tensorIO: [
      { label: name, shape: `[B, L, ${d}] → [B, L, ${d}]` },
      ...(p.qkNorm ? [{ label: 'QK-Norm', shape: `[B, L, n_h, ${ctx.model.headDim}] → same` }] : []),
    ],
    equations: [
      formula,
      p.placement === 'pre' ? 'x ← x + F(Norm(x))' : p.placement === 'post' ? 'x ← Norm(x + F(x))' : 'x ← x + Norm_out(F(Norm_in(x)))',
      ...(p.qkNorm ? ['q̂ = Norm(q),  k̂ = Norm(k)   (bounds attention logits; Henry et al. 2020)'] : []),
    ],
    notes: ['Memory-bound elementwise kernel: ~0 FLOPs, two passes over the activations; usually fused with the residual add.'],
    stats: [
      { label: 'Norm params (total)', value: fmtCount((r.contributions.norm.paramsPerLayer ?? 0) * ctx.model.nLayers + (r.contributions.norm.globalParams ?? 0)) },
      { label: 'Step-time share', value: fmtPct(r.bottleneck.bySlot.norm.score) },
    ],
  };
}
