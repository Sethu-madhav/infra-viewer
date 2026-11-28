import { defineModule } from '@/core/defineModule';
import type { Issue } from '@/core/types';
import { hasMicroscaling, supportsDtype } from '@/engine/hardware';
import { precisionInspect } from '../_shared/precision';
import { createVisual } from './fp8.visual';
import { precisionKey } from '@/visuals/visualKeys';

/**
 * FP8 (E4M3 fwd / E5M2 grads) GEMMs with BF16 storage and FP32 master weights.
 * Recipe efficiency is RELATIVE to the engine's sustained-GEMM ceiling (applied once): per-tensor
 * delayed scaling (TE) ≈ 0.92, fine-grained 1×128 / 128×128 block scaling with FP32 promotion every
 * 128 elements (DeepSeek-V3) ≈ 0.85, MXFP8 hardware block scales ≈ 0.90.
 */
const RECIPE_EFF: Record<string, number> = { tensorwise: 0.92, blockwise: 0.85, mxfp8: 0.9 };

export default defineModule({
  meta: {
    id: 'fp8',
    name: 'FP8 Mixed Precision',
    shortName: 'FP8',
    slot: 'precision',
    category: 'Precision & Numerics',
    tags: ['hopper', 'deepseek-v3', 'e4m3'],
    description: 'Matmuls in 8-bit floating point (2× BF16 tensor throughput) with scaling factors; master weights stay FP32.',
    paperCitation: { label: 'Micikevicius et al. 2022 — FP8 Formats for Deep Learning (arXiv:2209.05433)', url: 'https://arxiv.org/abs/2209.05433' },
    color: '#5b8def',
    order: 2,
  },
  schema: {
    recipe: {
      type: 'enum',
      label: 'Scaling recipe',
      default: 'tensorwise',
      options: [
        { value: 'tensorwise', label: 'Per-tensor delayed (Transformer Engine)' },
        { value: 'blockwise', label: 'Block-wise 1×128 / 128×128 (DeepSeek-V3)' },
        { value: 'mxfp8', label: 'MXFP8 (Blackwell block scales)' },
      ],
    },
    fp8Activations: { type: 'bool', label: 'Cache activations in FP8', description: 'Store linear-layer inputs for backward in FP8', default: false },
  },
  computeMetrics: (ctx, p) => {
    const native = supportsDtype(ctx.cluster.accelerator, 'fp8');
    const mxPenalty = p.recipe === 'mxfp8' && !hasMicroscaling(ctx.cluster.accelerator.family) ? 0.8 : 1;
    return {
      numerics: {
        computeDtype: native ? 'fp8' : 'bf16',
        weightBytes: 2,
        gradBytes: 2,
        activationBytes: p.fp8Activations ? 1.5 : 2,
        masterWeightBytes: 4,
        commBytes: 2,
        kvBytes: 1,
        // MoE all-to-all: FP8 dispatch (1 B) + BF16 combine (2 B) when activations are FP8.
        a2aBytes: native && p.fp8Activations ? 1.5 : 2,
        efficiency: native ? (RECIPE_EFF[p.recipe] ?? 0.92) * mxPenalty : 1,
      },
    };
  },
  compatibility: (ctx, p) => {
    const acc = ctx.cluster.accelerator;
    const out: Issue[] = [];
    if (!supportsDtype(acc, 'fp8')) out.push({ severity: 'warning', message: `${acc.name} has no native FP8 tensor cores: matmuls fall back to BF16` });
    else if (p.recipe === 'mxfp8' && !hasMicroscaling(acc.family)) out.push({ severity: 'warning', message: 'MXFP8 block scaling is native only on Blackwell-class GPUs and CDNA 4; emulated on this device' });
    return out;
  },
  inspect: (p, ctx, r) => ({
    ...precisionInspect(r.context.numerics, ctx, r, [
      'E4M3: 1·4·3 bits, max 448 (fwd)   E5M2: 1·5·2 bits, max 57344 (grads)',
      p.recipe === 'blockwise' ? 'x̂ = round(x / s_b),  s_b = amax(block)/448,  block = 1×128 (act) | 128×128 (w)' : 'x̂ = round(x / s),  s = amax_history / 448',
      'Y = (Ŝ_x·Ŝ_w)·(X̂ ⊗ Ŵ) accumulated in FP32',
    ], ['DeepSeek-V3 trained 671B in FP8 with fine-grained scaling and promoted FP32 accumulation every 128 elements.']),
    visualKey: precisionKey('fp8', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
