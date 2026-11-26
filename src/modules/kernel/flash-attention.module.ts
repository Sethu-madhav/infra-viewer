import { defineModule } from '@/core/defineModule';
import type { AcceleratorFamily, Issue } from '@/core/types';
import { fmtBytes, fmtPct } from '@/engine/format';
import { createMicroVisual, createVisual } from './flash-attention.visual';

/**
 * Achieved fraction of BF16 peak for the attention forward+backward, by kernel generation and
 * device family, weighted 1:2 forward:backward. FA2 on H100 ≈ 35% fwd / 30% bwd; FA3 ≈ 75% fwd
 * (740 TF/s, arXiv:2407.08608) but ≈ 50–55% bwd → ≈ 0.6 overall; cuDNN/FA4 on Blackwell similar;
 * CK FlashAttention on MI300X ≈ 50%; Pallas splash attention on TPU ≈ 60%.
 */
const EFFICIENCY: Record<string, Partial<Record<AcceleratorFamily, number>> & { default: number }> = {
  auto: { hopper: 0.6, blackwell: 0.6, 'blackwell-ultra': 0.62, cdna3: 0.5, 'tpu-v5': 0.6, 'tpu-v6': 0.6, default: 0.5 },
  fa2: { hopper: 0.33, blackwell: 0.38, 'blackwell-ultra': 0.38, cdna3: 0.45, default: 0.38 },
  fa3: { hopper: 0.6, default: 0.38 },
};

export default defineModule({
  meta: {
    id: 'flash-attention',
    name: 'FlashAttention (fused, IO-aware)',
    shortName: 'Flash',
    slot: 'kernel',
    category: 'Attention Kernel',
    tags: ['fused', 'tiling', 'online-softmax'],
    description: 'Tiles Q, K, V through on-chip SRAM with an online softmax so the L×L score matrix never touches HBM; O(L) memory.',
    paperCitation: { label: 'Dao et al. 2022 — FlashAttention (arXiv:2205.14135)', url: 'https://arxiv.org/abs/2205.14135' },
    color: '#22d3ee',
    order: 0,
  },
  schema: {
    version: {
      type: 'enum',
      label: 'Kernel',
      default: 'auto',
      options: [
        { value: 'auto', label: 'Best for device' },
        { value: 'fa2', label: 'FlashAttention-2' },
        { value: 'fa3', label: 'FlashAttention-3 (Hopper)' },
      ],
    },
    tileSize: { type: 'int', label: 'Tile size B_r = B_c', default: 128, min: 32, max: 256, scale: 'pow2', unit: 'tokens', advanced: true },
  },
  computeMetrics: (ctx, p) => {
    const table = EFFICIENCY[p.version] ?? EFFICIENCY.auto!;
    return { kernel: { fusedAttention: true, attentionEfficiency: table[ctx.cluster.accelerator.family] ?? table.default, tileSize: p.tileSize } };
  },
  compatibility: (ctx, p) => {
    const fam = ctx.cluster.accelerator.family;
    const out: Issue[] = [];
    if (p.version === 'fa3' && fam !== 'hopper') out.push({ severity: 'warning', message: 'FlashAttention-3 targets Hopper (WGMMA/TMA); this device falls back to an FA2-class kernel' });
    if (p.version !== 'auto' && fam.startsWith('tpu')) out.push({ severity: 'info', message: 'On TPU the equivalent fused kernel is Pallas splash attention' });
    const tileBytes = 4 * p.tileSize * ctx.model.headDim * 2;
    if (tileBytes > 228e3) out.push({ severity: 'warning', message: `Q/K/V/O tiles (${fmtBytes(tileBytes)}) exceed one SM’s 228 KB shared memory` });
    return out;
  },
  inspect: (p, ctx, r) => {
    const s = ctx.training.seqLen;
    return {
      tensorIO: [
        { label: 'Q tile', shape: `[B_r=${p.tileSize}, ${ctx.model.headDim}] in SRAM` },
        { label: 'K, V tiles', shape: `[B_c=${p.tileSize}, ${ctx.model.headDim}] streamed` },
        { label: 'Output', shape: '[B, n_h, L, d_h] + logsumexp [B, n_h, L]' },
      ],
      equations: [
        'mᵢ⁽ʲ⁾ = max(mᵢ⁽ʲ⁻¹⁾, rowmax(Sᵢⱼ)),   ℓᵢ⁽ʲ⁾ = e^{mᵢ⁽ʲ⁻¹⁾−mᵢ⁽ʲ⁾}ℓᵢ⁽ʲ⁻¹⁾ + rowsum(e^{Sᵢⱼ−mᵢ⁽ʲ⁾})',
        'Oᵢ ← diag(e^{m_old−m_new})·Oᵢ + e^{Sᵢⱼ−m_new}·Vⱼ,   O = diag(ℓ)⁻¹·O',
        `HBM traffic Θ(L²·d²/M) vs Θ(L·d + L²) for eager;  tiles per head = ${Math.ceil(s / p.tileSize) ** 2}`,
      ],
      notes: [
        'FA2 (arXiv:2307.08691) re-partitions work across warps; FA3 (arXiv:2407.08608) adds warp-specialised async TMA/WGMMA and FP8.',
        'Backward recomputes S from Q, K and the saved logsumexp — selective recompute for free.',
      ],
      stats: [
        { label: 'Kernel efficiency', value: fmtPct(r.context.kernel.attentionEfficiency) },
        { label: 'On-chip SRAM', value: `${ctx.cluster.accelerator.sramMB} MB` },
        { label: 'Bottleneck', value: r.bottleneck.bySlot.kernel.note ?? '' },
      ],
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
