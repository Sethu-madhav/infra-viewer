import type { AcceleratorSpec, Citation } from '@/core/types';

/**
 * Accelerator research registry.
 *
 * All `peakTflops` values are DENSE (no 2:4 structured sparsity). NVIDIA HGX/GB300 tables
 * quote FP16/BF16/FP8/TF32 "with sparsity" — the dense value is ½ of that (footnote on
 * nvidia.com/hgx). FP4 is quoted as "sparse | dense" and the dense number is used.
 * A dtype is only listed when the device has native tensor-core / MXU support with a
 * real throughput gain for it (e.g. TPU v5p lists FP8 at the same rate as BF16 → omitted).
 *
 * Prices are on-demand USD per device-hour (user-overridable in the UI); where the
 * provider does not publish a list price the value is an estimate and `notes` says so.
 */

const LAMBDA_PRICING: Citation = { label: 'Lambda on-demand GPU pricing', url: 'https://lambda.com/pricing' };
const NVIDIA_HGX: Citation = { label: 'NVIDIA HGX platform spec table (B300 / B200)', url: 'https://www.nvidia.com/en-us/data-center/hgx/' };

export const ACCELERATORS: AcceleratorSpec[] = [
  {
    id: 'h100',
    name: 'NVIDIA H100 SXM5 80GB',
    vendor: 'NVIDIA',
    family: 'hopper',
    hbmGB: 80,
    hbmBandwidthTBs: 3.35,
    peakTflops: { fp32: 67, tf32: 494.7, bf16: 989.4, fp16: 989.4, fp8: 1978.9 },
    scaleUpBandwidthGBs: 900,
    scaleUpDomain: 8,
    devicesPerNode: 8,
    tdpWatts: 700,
    sramMB: 80, // 50 MB L2 + 132 SMs × 228 KB shared memory
    defaultPricePerHour: 3.99,
    defaultFabricId: 'ib-ndr',
    releaseYear: 2022,
    sources: [
      { label: 'NVIDIA H100 Tensor Core GPU (specs)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
      { label: 'NVIDIA H100 datasheet', url: 'https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet' },
      LAMBDA_PRICING,
    ],
    notes: 'Dense values (datasheet sparse ÷ 2). Lambda lists H100 SXM at $3.79–4.89/GPU-hr depending on node size; 8× node rate used.',
  },
  {
    id: 'h200',
    name: 'NVIDIA H200 SXM 141GB',
    vendor: 'NVIDIA',
    family: 'hopper',
    hbmGB: 141,
    hbmBandwidthTBs: 4.8,
    peakTflops: { fp32: 67, tf32: 494.7, bf16: 989.4, fp16: 989.4, fp8: 1978.9 },
    scaleUpBandwidthGBs: 900,
    scaleUpDomain: 8,
    devicesPerNode: 8,
    tdpWatts: 700,
    sramMB: 80,
    defaultPricePerHour: 4.49,
    defaultFabricId: 'ib-ndr',
    releaseYear: 2024,
    sources: [
      { label: 'NVIDIA H200 Tensor Core GPU (specs)', url: 'https://www.nvidia.com/en-us/data-center/h200/' },
      { label: 'Cloud GPU pricing index (H200 on-demand range)', url: 'https://alpha-one-index.github.io/ai-infra-index/specs/cloud-gpu-pricing.html' },
    ],
    notes: 'Same Hopper die as H100 with 141 GB HBM3e @ 4.8 TB/s. Price is an estimate of typical on-demand H200 rates (no Lambda list price).',
  },
  {
    id: 'b200',
    name: 'NVIDIA B200 SXM 180GB',
    vendor: 'NVIDIA',
    family: 'blackwell',
    hbmGB: 180,
    hbmBandwidthTBs: 8,
    peakTflops: { fp32: 75, tf32: 1125, bf16: 2250, fp16: 2250, fp8: 4500, fp4: 9000 },
    scaleUpBandwidthGBs: 1800,
    scaleUpDomain: 8,
    devicesPerNode: 8,
    tdpWatts: 1000,
    sramMB: 160, // ~126 MB L2 + 148 SMs × 228 KB
    defaultPricePerHour: 7.69,
    defaultFabricId: 'ib-ndr',
    releaseYear: 2025,
    sources: [
      NVIDIA_HGX,
      { label: 'NVIDIA DGX B200', url: 'https://www.nvidia.com/en-us/data-center/dgx-b200/' },
      LAMBDA_PRICING,
    ],
    notes: 'HGX B200 (8 GPU): FP4 72 PF dense, BF16 36 PF sparse → 2.25 PF dense/GPU, 1.4 TB HBM total, 0.8 TB/s networking (400G/GPU).',
  },
  {
    id: 'b300',
    name: 'NVIDIA B300 SXM (Blackwell Ultra)',
    vendor: 'NVIDIA',
    family: 'blackwell-ultra',
    hbmGB: 270,
    hbmBandwidthTBs: 8,
    peakTflops: { fp32: 75, tf32: 1125, bf16: 2250, fp16: 2250, fp8: 4500, fp4: 13500 },
    scaleUpBandwidthGBs: 1800,
    scaleUpDomain: 8,
    devicesPerNode: 8,
    tdpWatts: 1100,
    sramMB: 160,
    defaultPricePerHour: 9.5,
    defaultFabricId: 'ib-xdr',
    releaseYear: 2025,
    sources: [
      NVIDIA_HGX,
      { label: 'NVIDIA Blackwell Ultra (DGX B300)', url: 'https://www.nvidia.com/en-us/data-center/dgx-b300/' },
    ],
    notes: 'HGX B300: FP4 108 PF dense (13.5/GPU), BF16 36 PF sparse (2.25 dense/GPU), 2.1 TB HBM3e total (≈270 GB/GPU; 288 GB nominal stacks), 1.6 TB/s networking (800G ConnectX-8 per GPU). TDP ≈1100 W in HGX (up to 1400 W in GB300). Price is an estimate.',
  },
  {
    id: 'gb300-nvl72',
    name: 'NVIDIA GB300 NVL72 (per GPU)',
    vendor: 'NVIDIA',
    family: 'blackwell-ultra',
    hbmGB: 288,
    hbmBandwidthTBs: 8,
    peakTflops: { fp32: 83, tf32: 1250, bf16: 2500, fp16: 2500, fp8: 5000, fp4: 15000 },
    scaleUpBandwidthGBs: 1800,
    scaleUpDomain: 72,
    devicesPerNode: 72,
    tdpWatts: 1400,
    sramMB: 160,
    defaultPricePerHour: 10.5,
    defaultFabricId: 'ib-xdr',
    releaseYear: 2025,
    sources: [
      { label: 'NVIDIA GB300 NVL72 (specs)', url: 'https://www.nvidia.com/en-us/data-center/gb300-nvl72/' },
      NVIDIA_HGX,
    ],
    notes: 'Rack-level table ÷ 72: FP4 1080 PF dense → 15 PF, BF16 360 PF sparse → 2.5 PF dense, 576 TB/s HBM → 8 TB/s, 130 TB/s NVLink → 1.8 TB/s. Higher clocks than HGX B300 (task brief quotes 2.25 PF BF16 for B300-class; the GB300 page implies 2.5 PF). 72-GPU NVLink domain. Price is an estimate.',
  },
  {
    id: 'mi300x',
    name: 'AMD Instinct MI300X 192GB',
    vendor: 'AMD',
    family: 'cdna3',
    hbmGB: 192,
    hbmBandwidthTBs: 5.3,
    peakTflops: { fp32: 163.4, tf32: 653.7, bf16: 1307.4, fp16: 1307.4, fp8: 2614.9 },
    scaleUpBandwidthGBs: 896,
    scaleUpDomain: 8,
    devicesPerNode: 8,
    tdpWatts: 750,
    sramMB: 256, // 256 MB Infinity Cache
    defaultPricePerHour: 2.49,
    defaultFabricId: 'roce-400',
    releaseYear: 2023,
    sources: [
      { label: 'AMD Instinct MI300X accelerator (specs)', url: 'https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html' },
      { label: 'AMD CDNA 3 architecture white paper', url: 'https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf' },
      { label: 'Cloud GPU pricing index (MI300X on-demand range)', url: 'https://alpha-one-index.github.io/ai-infra-index/specs/cloud-gpu-pricing.html' },
    ],
    notes: 'Dense values (AMD quotes sparsity separately). 896 GB/s = 7 Infinity Fabric links × 128 GB/s peak aggregate. Price is an estimate of neocloud on-demand rates.',
  },
  {
    id: 'tpu-v5p',
    name: 'Google Cloud TPU v5p',
    vendor: 'Google',
    family: 'tpu-v5',
    hbmGB: 95,
    hbmBandwidthTBs: 2.765,
    peakTflops: { bf16: 459 },
    scaleUpBandwidthGBs: 1200,
    scaleUpDomain: 8960,
    devicesPerNode: 4,
    tdpWatts: 450,
    sramMB: 128,
    defaultPricePerHour: 4.2,
    defaultFabricId: 'tpu-ici',
    releaseYear: 2023,
    sources: [
      { label: 'Cloud TPU v5p docs', url: 'https://docs.cloud.google.com/tpu/docs/v5p' },
      { label: 'Cloud TPU pricing', url: 'https://cloud.google.com/tpu/pricing' },
      { label: 'How to Scale Your Model — TPUs', url: 'https://jax-ml.github.io/scaling-book/tpus/' },
    ],
    notes: 'Docs list FP8 at 459 TF (= BF16, no speed-up) so FP8 is not listed as native. ICI 1200 GB/s bidirectional per chip, 3D torus, 8960-chip pod. TDP and on-chip memory are unpublished estimates.',
  },
  {
    id: 'tpu-v6e',
    name: 'Google Cloud TPU v6e (Trillium)',
    vendor: 'Google',
    family: 'tpu-v6',
    hbmGB: 32,
    hbmBandwidthTBs: 1.638,
    peakTflops: { bf16: 918 },
    scaleUpBandwidthGBs: 800,
    scaleUpDomain: 256,
    devicesPerNode: 8,
    tdpWatts: 300,
    sramMB: 128,
    defaultPricePerHour: 2.7,
    defaultFabricId: 'tpu-ici',
    releaseYear: 2024,
    sources: [
      { label: 'Cloud TPU v6e docs', url: 'https://docs.cloud.google.com/tpu/docs/v6e' },
      { label: 'Cloud TPU pricing', url: 'https://cloud.google.com/tpu/pricing' },
    ],
    notes: 'Int8 1836 TOPS; Cloud docs do not list FP8 so it is modelled as non-native. ICI 800 GB/s bidirectional per chip, 2D torus, 256-chip pod. TDP and on-chip memory are unpublished estimates.',
  },
];

export function acceleratorById(id: string): AcceleratorSpec | undefined {
  return ACCELERATORS.find((a) => a.id === id);
}
