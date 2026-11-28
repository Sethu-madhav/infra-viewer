/**
 * Calibration constants for the analytical simulator. Every value is a physically
 * motivated efficiency, not a fit to a single output. References:
 *  - [UP]  HF nanotron, "The Ultra-Scale Playbook" (2025) https://huggingface.co/spaces/nanotron/ultrascale-playbook
 *  - [SB]  jax-ml, "How to Scale Your Model" https://jax-ml.github.io/scaling-book/
 *  - [KO]  Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models" arXiv:2205.05198
 *  - [NA]  Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters" arXiv:2104.04473
 */

/**
 * Sustained fraction of dense tensor-core peak for large, well-shaped GEMMs inside a training step.
 * Isolated cuBLAS GEMMs reach ≈ 0.75–0.8 of 989 TF on H100, but power/clock throttling under
 * all-GPU load and smaller per-rank shapes bring the sustained figure to ≈ 0.7 [UP §"GPU utilisation"].
 */
export const MATMUL_CEILING = 0.72;
/** GEMM size penalty: eff ×= dLocal / (dLocal + MATMUL_DIM_KNEE) where dLocal = dModel / tp. */
export const MATMUL_DIM_KNEE = 96;
/** Achievable fraction of HBM bandwidth for streaming kernels. */
export const HBM_EFFICIENCY = 0.85;
/** Achieved bus-bandwidth fraction for NCCL-style collectives on NVLink / Infinity Fabric. */
export const SCALEUP_BUS_EFFICIENCY = 0.8;
/** Achieved bus-bandwidth fraction on scale-out fabrics, by `FabricSpec.kind` (`ici` = TPU DCN between pods). */
export const FABRIC_BUS_EFFICIENCY: Record<'infiniband' | 'ethernet' | 'ici', number> = {
  infiniband: 0.8,
  ethernet: 0.7,
  ici: 0.7,
};
/** Achieved fraction of TPU ICI axis bandwidth for in-pod collectives [SB §TPU networking]. */
export const ICI_BUS_EFFICIENCY = 0.85;
/** Chips along one TPU torus axis before a collective must span another axis (16×16 v6e pod, 16-chip v5p/v7 axes). */
export const ICI_AXIS_CHIPS = 16;
/** Per-hop ICI latency (seconds). */
export const ICI_LATENCY_S = 1e-6;
/** Per-hop latency on the scale-up domain (seconds). */
export const SCALEUP_LATENCY_S = 3e-6;
/** Software / NCCL protocol latency added to each scale-out hop (seconds). */
export const SOFTWARE_LATENCY_S = 5e-6;

/** Fraction of tensor-parallel collective time left exposed (Megatron TP comm overlap hides some) [NA]. */
export const TP_EXPOSED_FRACTION = 0.7;
/** Fraction of attention-core compute that can hide ring-attention KV exchange (context parallel). */
export const CP_OVERLAP = 0.9;
/** Fraction of per-layer compute that can hide MoE all-to-all (micro-batch overlap). */
export const EP_OVERLAP = 0.4;
/** DualPipe overlaps forward / backward chunks of two micro-batches so all-to-all hides almost fully (DeepSeek-V3 §3.2.1). */
export const EP_OVERLAP_DUALPIPE = 0.96;
/** SMs reserved for communication kernels under DualPipe: 20 of 132 on H800 ≈ 15% of GEMM throughput. */
export const DUALPIPE_SM_RESERVE = 0.15;
/**
 * DualPipe bubble relative to the naive (p/2 − 1)/m: DeepSeek-V3 Table 2 gives (p/2 − 1)(F&B + B − 3W);
 * zero-bubble weight-gradient splitting (W runs in the bubble) shrinks it well below the naive count.
 */
export const DUALPIPE_BUBBLE_FACTOR = 0.35;
/** Fraction of the eligible compute window that hides DP gradient reduce-scatter / param all-gather [UP]. */
export const DP_OVERLAP = 0.8;
/** Baseline exposed fraction of pipeline P2P sends (plus the bubble fraction). */
export const PP_EXPOSED_BASE = 0.2;

/**
 * Activation-tensor HBM passes per training step outside fused GEMM epilogues (one write in forward,
 * one read in backward; the rest is fused by torch.compile / TE kernels).
 */
export const ACT_TRAFFIC_PASSES = 2;
/**
 * Upper bound on attention-core efficiency (fraction of the attention dtype's dense peak) after a
 * device's `attentionSpeedup`: faster exp units stop helping once the tensor cores saturate.
 */
export const ATTENTION_EFF_CAP = 0.8;
/**
 * Extra attention-core forward work re-run in backward by fused (Flash) attention kernels: the
 * backward recomputes S = QKᵀ on-chip → 5 matmuls instead of 4 = 2.5× fwd in backward, 3.5× fwd
 * total hardware FLOPs (FlashAttention-2 §3.1 / FA3 / FA4).
 */
export const FLASH_ATTN_RECOMPUTE_FRACTION = 0.5;
/** Arithmetic work per element for elementwise kernels (norms, activations, residual adds). */
export const ELEMENTWISE_FLOPS_PER_ELEM = 6;
/** Fraction of BF16 peak achievable by the optimizer step (mostly elementwise / NS matmuls). */
export const OPTIMIZER_PEAK_FRACTION = 0.5;

/** CUDA context + NCCL buffers + allocator workspace per device (bytes). */
export const MEMORY_FIXED_OVERHEAD_BYTES = 2.5e9;
/** Allocator fragmentation as a fraction of all other allocations. */
export const MEMORY_FRAGMENTATION = 0.06;

/** Fraction of TDP drawn while idle / waiting on comm. */
export const IDLE_POWER_FRACTION = 0.45;
/** IT power of host CPUs, NICs, switches, storage relative to accelerator power. */
export const NODE_POWER_OVERHEAD = 1.5;
/** Facility power usage effectiveness. */
export const PUE = 1.2;
