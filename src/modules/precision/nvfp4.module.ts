import { defineModule } from '@/core/defineModule';
import type { Issue } from '@/core/types';
import { peakTflopsFor, resolveDtype, supportsDtype } from '@/engine/hardware';
import { precisionInspect } from '../_shared/precision';
import { createVisual } from './nvfp4.visual';

/**
 * NVFP4 training: E2M1 values with an FP8 (E4M3) scale per 16-element block plus a per-tensor FP32 scale.
 * A fraction of layers stays in BF16 for stability; effective efficiency (relative to FP4 peak) is
 * 1 / ((1−b)/e₄ + b·peak₄/peak₁₆) with e₄ the FP4-GEMM efficiency and b the BF16 layer share.
 */
const FP4_GEMM_EFF = 0.6;

export default defineModule({
  meta: {
    id: 'nvfp4',
    name: 'NVFP4 (4-bit) Training',
    shortName: 'NVFP4',
    slot: 'precision',
    category: 'Precision & Numerics',
    tags: ['blackwell', 'fp4', 'micro-scaling'],
    description: '4-bit floating point GEMMs with 16-element micro-block scales, random Hadamard transforms and stochastic rounding — Blackwell only.',
    paperCitation: { label: 'NVIDIA 2025 — Pretraining LLMs with NVFP4 (arXiv:2509.25149)', url: 'https://arxiv.org/abs/2509.25149' },
    color: '#8b5cf6',
    order: 3,
  },
  schema: {
    bf16LayerPct: { type: 'float', label: 'Layers kept in BF16 (%)', default: 15, min: 0, max: 50, step: 1, unit: '%' },
    hadamard: { type: 'bool', label: 'Random Hadamard transform (Wgrad)', default: true },
    stochasticRounding: { type: 'bool', label: 'Stochastic rounding (grads)', default: true, advanced: true },
  },
  computeMetrics: (ctx, p) => {
    const acc = ctx.cluster.accelerator;
    const dtype = resolveDtype(acc, 'fp4');
    const b = p.bf16LayerPct / 100;
    const e4 = FP4_GEMM_EFF - (p.hadamard ? 0.03 : 0) - (p.stochasticRounding ? 0.01 : 0);
    const ratio = peakTflopsFor(acc, dtype) / peakTflopsFor(acc, 'bf16');
    const efficiency = dtype === 'fp4' ? 1 / ((1 - b) / e4 + b * ratio) : 0.7;
    return {
      numerics: { computeDtype: dtype, weightBytes: 2, gradBytes: 2, activationBytes: 1.25, masterWeightBytes: 4, commBytes: 2, kvBytes: 1, efficiency },
    };
  },
  compatibility: (ctx) => {
    const acc = ctx.cluster.accelerator;
    const out: Issue[] = [];
    if (!supportsDtype(acc, 'fp4'))
      out.push({ severity: 'error', message: `${acc.name} has no FP4 tensor cores — NVFP4 requires Blackwell (falls back to ${resolveDtype(acc, 'fp4').toUpperCase()})` });
    return out;
  },
  inspect: (p, ctx, r) =>
    precisionInspect(r.context.numerics, ctx, r, [
      'E2M1 values ∈ {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}',
      'x = s_tensor(FP32) · s_block(E4M3, 16 elems) · q(E2M1)',
      p.hadamard ? 'Wgrad inputs: X′ = X·H_16 (random Hadamard) to spread outliers' : 'No Hadamard transform',
      `effective eff = 1 / ((1−b)/e₄ + b·peak₄/peak₁₆),  b = ${p.bf16LayerPct}%`,
    ], ['NVIDIA trained a 12B model on 10T tokens in NVFP4 matching FP8 loss, keeping ~15% of layers (the final ones) in BF16.']),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
