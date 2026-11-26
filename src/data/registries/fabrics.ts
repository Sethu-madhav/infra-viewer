import type { FabricSpec } from '@/core/types';

/**
 * Scale-out fabric registry. `perDeviceBandwidthGBs` is UNIDIRECTIONAL per accelerator
 * assuming one NIC (rail) per GPU: 400 Gb/s → 50 GB/s, 800 Gb/s → 100 GB/s.
 * Achieved bus efficiency per fabric kind lives in `src/engine/constants.ts`.
 */
export const FABRICS: FabricSpec[] = [
  {
    id: 'ib-ndr',
    name: 'InfiniBand NDR 400G (Quantum-2)',
    kind: 'infiniband',
    perDeviceBandwidthGBs: 50,
    latencyUs: 1.5,
    sources: [
      { label: 'NVIDIA Quantum-2 InfiniBand platform', url: 'https://www.nvidia.com/en-us/networking/quantum2/' },
      { label: 'NVIDIA ConnectX-7 (400 Gb/s)', url: 'https://www.nvidia.com/en-us/networking/ethernet/connectx-7/' },
    ],
  },
  {
    id: 'ib-xdr',
    name: 'InfiniBand XDR 800G (Quantum-X800)',
    kind: 'infiniband',
    perDeviceBandwidthGBs: 100,
    latencyUs: 1.3,
    sources: [
      { label: 'NVIDIA Quantum-X800 InfiniBand', url: 'https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/' },
      { label: 'NVIDIA ConnectX-8 SuperNIC (800 Gb/s)', url: 'https://www.nvidia.com/en-us/networking/products/ethernet/supernic/' },
    ],
  },
  {
    id: 'roce-400',
    name: 'RoCEv2 Ethernet 400G',
    kind: 'ethernet',
    perDeviceBandwidthGBs: 50,
    latencyUs: 3.5,
    sources: [
      { label: 'Meta — RDMA over Ethernet for Distributed AI Training at Meta Scale (SIGCOMM 2024)', url: 'https://dl.acm.org/doi/10.1145/3651890.3672233' },
      { label: 'NVIDIA Spectrum-X Ethernet', url: 'https://www.nvidia.com/en-us/networking/spectrumx/' },
    ],
  },
  {
    id: 'tpu-ici',
    name: 'Google TPU Inter-Chip Interconnect (torus)',
    kind: 'ici',
    // One torus axis, both directions of the two neighbour links (~1/3 of v5p's 1200 GB/s bidirectional total).
    perDeviceBandwidthGBs: 200,
    latencyUs: 1,
    sources: [
      { label: 'Cloud TPU v5p docs (ICI bandwidth)', url: 'https://docs.cloud.google.com/tpu/docs/v5p' },
      { label: 'How to Scale Your Model — TPU networking', url: 'https://jax-ml.github.io/scaling-book/tpus/' },
    ],
  },
];

export function fabricById(id: string): FabricSpec | undefined {
  return FABRICS.find((f) => f.id === id);
}
