import { defineModule } from '@/core/defineModule';
import type { Issue } from '@/core/types';
import { peakTflopsFor, resolveDtype, supportsDtype } from '@/engine/hardware';
import { precisionInspect } from '../_shared/precision';
import { createVisual } from './nvfp4.visual';
import { precisionKey } from '@/visuals/visualKeys';

/**
 * NVFP4 training: E2M1 values with an FP8 (E4M3) scale per 16-element block plus a per-tensor FP32 scale.
 * A fraction of layers stays in BF16 for stability; effective efficiency (relative to the engine's GEMM
 * ceiling at FP4 peak, applied once) is 1 / ((1−b)/e₄ + b·peak₄/peak₁₆), with e₄ the relative FP4-GEMM
 * efficiency (quantisation kernels, Hadamard transforms, stochastic rounding) and b the BF16 layer share.
 */
const FP4_REL_EFF = 0.82;
/** Relative efficiency when the device lacks FP4 and falls back to FP8 (MX-style casts) or BF16. */
const FALLBACK_EFF: Record<string, number> = { fp8: 0.9, bf16: 1 };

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
    color: '#79cdb1',
    order: 3,
  },
  schema: {
    bf16LayerPct: { type: 'float', label: 'Layers kept in BF16 (%)', default: 15, min: 0, max: 50, step: 1, unit: '%' },
    hadamard: { type: 'bool', label: 'Random Hadamard transform (Wgrad)', default: true },
    stochasticRounding: { type: 'bool', label: 'Stochastic rounding (grads)', default: true, advanced: true },
    fp8KvCache: { type: 'bool', label: 'FP8 KV cache (inference)', description: 'Quantise inference KV cache to FP8 (1 B); off = BF16 (2 B)', default: false },
  },
  computeMetrics: (ctx, p) => {
    const acc = ctx.cluster.accelerator;
    const dtype = resolveDtype(acc, 'fp4');
    const b = p.bf16LayerPct / 100;
    const e4 = FP4_REL_EFF - (p.hadamard ? 0.03 : 0) - (p.stochasticRounding ? 0.01 : 0);
    const ratio = peakTflopsFor(acc, dtype) / peakTflopsFor(acc, 'bf16');
    const efficiency = dtype === 'fp4' ? 1 / ((1 - b) / e4 + b * ratio) : (FALLBACK_EFF[dtype] ?? 1);
    // Saved GEMM inputs follow the dtype actually used: FP4 (+ block scales) ≈ 1.25 B, FP8 fallback 1.5 B, BF16 2 B.
    const activationBytes = dtype === 'fp4' ? 1.25 : dtype === 'fp8' ? 1.5 : 2;
    return {
      numerics: {
        computeDtype: dtype,
        weightBytes: 2,
        gradBytes: 2,
        activationBytes,
        masterWeightBytes: 4,
        commBytes: 2,
        kvBytes: p.fp8KvCache ? 1 : 2,
        // MoE all-to-all: low-precision dispatch + BF16 combine when GEMMs run in FP4 / FP8.
        a2aBytes: dtype === 'fp4' || dtype === 'fp8' ? 1.5 : 2,
        efficiency,
      },
    };
  },
  compatibility: (ctx) => {
    const acc = ctx.cluster.accelerator;
    const out: Issue[] = [];
    if (!supportsDtype(acc, 'fp4'))
      out.push({ severity: 'error', message: `${acc.name} has no FP4 tensor cores — NVFP4 needs Blackwell-class (or MXFP4 on CDNA 4); falls back to ${resolveDtype(acc, 'fp4').toUpperCase()}` });
    return out;
  },
  inspect: (p, ctx, r) => ({
    ...precisionInspect(r.context.numerics, ctx, r, [
      'E2M1 values ∈ {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}',
      'x = s_tensor(FP32) · s_block(E4M3, 16 elems) · q(E2M1)',
      p.hadamard ? 'Wgrad inputs: X′ = X·H_16 (random Hadamard) to spread outliers' : 'No Hadamard transform',
      `relative eff = 1 / ((1−b)/e₄ + b·peak₄/peak₁₆),  e₄ = 0.82 − Hadamard − SR,  b = ${p.bf16LayerPct}%`,
    ], ['NVIDIA trained a 12B model on 10T tokens in NVFP4 matching FP8 loss, keeping ~15% of layers (the final ones) in BF16.']),
    visualKey: precisionKey('nvfp4', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
