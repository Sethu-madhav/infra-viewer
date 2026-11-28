import type { InspectInfo, Issue, MetricContribution, SimContext, SimulationResult } from '@/core/types';
import { fmtCount, fmtPct } from '@/engine/format';

/** Shared `ffnDim` param definition (same key across dense FFN siblings for hot-swap carry-over). */
export const ffnDimParam = (def: number) =>
  ({ type: 'int', label: 'FFN hidden dim', description: 'Intermediate width d_ff', default: def, min: 256, max: 131072, step: 128, scale: 'log' }) as const;

/**
 * Dense FFN accounting. Gated (SwiGLU/GeGLU): W_gate, W_up ∈ ℝ^{d×f}, W_down ∈ ℝ^{f×d} → 3·d·f params.
 * Plain MLP: 2·d·f. Saved activations (no dropout): input d + gate f + up f + act(gate) f + product f
 * for gated (d + 4f, matching the Ultra-Scale Playbook's (2·s·b·h + 8·s·b·h_ff)/t in 16-bit);
 * input d + pre-act f + post-act f for plain (d + 2f).
 * Selective recompute (Megatron `--recompute-modules=mlp_act`) drops the nonlinearity outputs —
 * act(gate) + product (2f) gated, post-act (f) plain — and re-runs them at negligible FLOPs.
 */
export function denseFfnMetrics(ctx: SimContext, ffnDim: number, gated: boolean, bias: boolean): MetricContribution {
  const d = ctx.model.dModel;
  const mats = gated ? 3 : 2;
  const matmulParams = mats * d * ffnDim;
  const params = matmulParams + (bias ? (gated ? 2 : 1) * ffnDim + d : 0);
  return {
    paramsPerLayer: params,
    activeParamsPerLayer: params,
    matmulFlopsPerTokenPerLayer: 2 * matmulParams,
    activationElemsPerTokenPerLayer: d + (gated ? 4 : 2) * ffnDim,
    selectiveRecomputeElemsPerTokenPerLayer: gated ? 2 * ffnDim : ffnDim,
    layerFraction: 1,
  };
}

export function denseFfnIssues(ctx: SimContext, ffnDim: number): Issue[] {
  const out: Issue[] = [];
  if (ctx.parallel.ep > 1) out.push({ severity: 'info', message: `EP=${ctx.parallel.ep} has no effect on a dense FFN (no experts to shard)` });
  if (ffnDim % ctx.parallel.tp !== 0) out.push({ severity: 'warning', message: `ffnDim ${ffnDim} not divisible by TP=${ctx.parallel.tp}` });
  const ratio = ffnDim / ctx.model.dModel;
  if (ratio < 1 || ratio > 8) out.push({ severity: 'info', message: `Unusual expansion ratio d_ff/d_model = ${ratio.toFixed(2)}` });
  return out;
}

export function ffnStats(ffnDim: number, ctx: SimContext, r: SimulationResult): NonNullable<InspectInfo['stats']> {
  const ffnPoint = r.roofline.points.find((p) => p.slot === 'ffn');
  return [
    { label: 'Expansion d_ff / d', value: (ffnDim / ctx.model.dModel).toFixed(2) },
    { label: 'Params / layer (FFN)', value: fmtCount(r.contributions.ffn.paramsPerLayer ?? 0) },
    { label: 'Share of fwd FLOPs', value: fmtPct(((r.contributions.ffn.matmulFlopsPerTokenPerLayer ?? 0) * ctx.model.nLayers) / Math.max(1, r.flops.perTokenFwd)) },
    { label: 'Arithmetic intensity', value: ffnPoint ? `${ffnPoint.arithmeticIntensity.toFixed(0)} FLOP/B (${ffnPoint.bound}-bound)` : '—' },
  ];
}
