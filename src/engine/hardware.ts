import type { AcceleratorSpec, DType } from '@/core/types';

/** Fallback chain when a device has no native tensor-core path for a dtype. */
const FALLBACK: Record<DType, DType[]> = {
  fp4: ['fp4', 'fp8', 'bf16'],
  fp8: ['fp8', 'bf16'],
  bf16: ['bf16', 'fp16'],
  fp16: ['fp16', 'bf16'],
  tf32: ['tf32', 'fp32'],
  fp32: ['fp32', 'tf32'],
};

/** True when the accelerator lists a native dense peak for `dtype`. */
export function supportsDtype(acc: AcceleratorSpec, dtype: DType): boolean {
  return (acc.peakTflops[dtype] ?? 0) > 0;
}

/** First natively supported dtype along the fallback chain (BF16 as last resort). */
export function resolveDtype(acc: AcceleratorSpec, dtype: DType): DType {
  for (const d of FALLBACK[dtype]) if (supportsDtype(acc, d)) return d;
  return 'bf16';
}

/**
 * Dense peak TFLOP/s for a dtype. FP32 on devices without an FP32 matmul path (TPU) is
 * emulated with 3 BF16 passes (bf16x3), hence ÷3.
 */
export function peakTflopsFor(acc: AcceleratorSpec, dtype: DType): number {
  for (const d of FALLBACK[dtype]) {
    const v = acc.peakTflops[d];
    if (v && v > 0) return v;
  }
  const bf16 = acc.peakTflops.bf16 ?? Math.max(1, ...Object.values(acc.peakTflops).map((x) => x ?? 0));
  return dtype === 'fp32' || dtype === 'tf32' ? bf16 / 3 : bf16;
}

/** Dtype the attention core (QKᵀ / softmax / PV) runs in: low-precision recipes keep it in BF16. */
export function attentionDtype(compute: DType): DType {
  return compute === 'fp8' || compute === 'fp4' ? 'bf16' : compute;
}
