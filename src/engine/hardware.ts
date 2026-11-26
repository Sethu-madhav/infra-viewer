import type { AcceleratorFamily, AcceleratorSpec, DType } from '@/core/types';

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

/** Default dtype of the attention core (QKᵀ / softmax / PV): low-precision recipes keep it in BF16. */
export function attentionDtype(compute: DType): DType {
  return compute === 'fp8' || compute === 'fp4' ? 'bf16' : compute;
}

/** Blackwell-class (5th-gen tensor cores, TMEM, tcgen05) or newer NVIDIA parts. */
export function isBlackwellClass(family: AcceleratorFamily): boolean {
  return family === 'blackwell' || family === 'blackwell-ultra' || family === 'rubin';
}

/** Hardware micro-scaling (MX block scales) for FP8 / FP4: Blackwell-class NVIDIA and AMD CDNA 4. */
export function hasMicroscaling(family: AcceleratorFamily): boolean {
  return isBlackwellClass(family) || family === 'cdna4';
}

/**
 * Whether a fused attention kernel can run QKᵀ / PV in FP8 on this device: FA3 on Hopper,
 * FA4 / cuDNN on Blackwell-class, CK/AITER on CDNA 4, Pallas on TPU v7. Requires native FP8.
 */
export function supportsFp8Attention(acc: AcceleratorSpec, kernelVersion: string): boolean {
  if (!supportsDtype(acc, 'fp8')) return false;
  switch (acc.family) {
    case 'hopper':
      return kernelVersion === 'fa3' || kernelVersion === 'auto';
    case 'blackwell':
    case 'blackwell-ultra':
    case 'rubin':
      return kernelVersion !== 'fa2';
    case 'cdna4':
    case 'tpu-v7':
      return true;
    default:
      return false;
  }
}
