import { defineModule } from '@/core/defineModule';
import type { Issue } from '@/core/types';
import { supportsDtype } from '@/engine/hardware';
import { precisionInspect } from '../_shared/precision';
import { createVisual } from './fp32.visual';
import { precisionKey } from '@/visuals/visualKeys';

/** Full FP32 training (optionally TF32 tensor-core matmuls). 4 B everything, no master copy needed. */
export default defineModule({
  meta: {
    id: 'fp32',
    name: 'FP32 (TF32 matmuls)',
    shortName: 'FP32',
    slot: 'precision',
    category: 'Precision & Numerics',
    tags: ['baseline', 'single-precision', 'tf32'],
    description: 'Single precision weights, gradients and activations. TF32 tensor cores (10-bit mantissa) speed up matmuls ~7× over true FP32.',
    paperCitation: { label: 'NVIDIA — TF32 on Ampere/Hopper tensor cores', url: 'https://blogs.nvidia.com/blog/tensorfloat-32-precision-format/' },
    color: '#60a5fa',
    order: 0,
  },
  schema: {
    tf32: { type: 'bool', label: 'Allow TF32 matmuls', default: true },
  },
  computeMetrics: (ctx, p) => {
    const acc = ctx.cluster.accelerator;
    return {
      numerics: {
        computeDtype: p.tf32 && supportsDtype(acc, 'tf32') ? 'tf32' : 'fp32',
        weightBytes: 4,
        gradBytes: 4,
        activationBytes: 4,
        masterWeightBytes: 0,
        commBytes: 4,
        kvBytes: 4,
        efficiency: 0.85,
      },
    };
  },
  compatibility: (ctx, p) => {
    const acc = ctx.cluster.accelerator;
    const out: Issue[] = [];
    if (!supportsDtype(acc, 'fp32') && !supportsDtype(acc, 'tf32')) out.push({ severity: 'warning', message: `${acc.name} has no FP32 matmul path: emulated with 3 BF16 passes (⅓ of BF16 peak)` });
    else if (!p.tf32) out.push({ severity: 'info', message: 'Strict FP32 matmuls run on CUDA cores — an order of magnitude slower than tensor cores' });
    out.push({ severity: 'info', message: 'FP32 training doubles weight / activation memory versus BF16 mixed precision' });
    return out;
  },
  inspect: (p, ctx, r) => ({
    ...precisionInspect(r.context.numerics, ctx, r, ['TF32: 1 sign · 8 exp · 10 mantissa bits (range of FP32, precision of FP16)', 'M/param = 4 (w) + 4 (g) + optimizer states'], [
      'No loss scaling or master copy needed.',
    ]),
    visualKey: precisionKey('fp32', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
