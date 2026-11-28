import { defineModule } from '@/core/defineModule';
import { resolveDtype } from '@/engine/hardware';
import { precisionInspect } from '../_shared/precision';
import { createVisual } from './bf16.visual';
import { precisionKey } from '@/visuals/visualKeys';

/** BF16 mixed precision: BF16 weights/activations, FP32 master weights + optimizer states (Ψ·(2+2+12)). */
export default defineModule({
  meta: {
    id: 'bf16',
    name: 'BF16 Mixed Precision',
    shortName: 'BF16',
    slot: 'precision',
    category: 'Precision & Numerics',
    tags: ['default', 'mixed-precision', 'bfloat16'],
    description: 'BF16 compute and storage with FP32 master weights; FP32 dynamic range, no loss scaling. The default for frontier pretraining.',
    paperCitation: { label: 'Micikevicius et al. 2017 — Mixed Precision Training (arXiv:1710.03740)', url: 'https://arxiv.org/abs/1710.03740' },
    color: '#3b82f6',
    order: 1,
  },
  schema: {
    fp32Grads: { type: 'bool', label: 'FP32 gradient accumulation', description: 'Keep / reduce gradients in FP32 (Megatron accumulate_allreduce_grads_in_fp32)', default: false },
  },
  computeMetrics: (ctx, p) => ({
    numerics: {
      computeDtype: resolveDtype(ctx.cluster.accelerator, 'bf16'),
      weightBytes: 2,
      gradBytes: p.fp32Grads ? 4 : 2,
      activationBytes: 2,
      masterWeightBytes: 4,
      commBytes: 2,
      kvBytes: 2,
      efficiency: 1,
    },
  }),
  inspect: (p, ctx, r) => ({
    ...precisionInspect(r.context.numerics, ctx, r, [
      'BF16: 1 sign · 8 exp · 7 mantissa bits',
      'M/param = 2 (w) + 2|4 (g) + 4 (master) + optimizer states   → 16 B with AdamW',
    ], ['Kalamkar et al. 2019 (arXiv:1905.12322) showed BF16 matches FP32 convergence without loss scaling.']),
    visualKey: precisionKey('bf16', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
