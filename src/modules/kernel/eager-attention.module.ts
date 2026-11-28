import { defineModule } from '@/core/defineModule';
import { fmtBytes, fmtPct } from '@/engine/format';
import { EAGER_BYTES_PER_SCORE, EAGER_QUADRATIC_ELEMS_PER_SCORE } from '../_shared/attention';
import { createMicroVisual, createVisual } from './eager-attention.visual';
import { eagerKey } from '@/visuals/visualKeys';

/** Unfused attention: S = QKᵀ and P = softmax(S) are written to and read back from HBM. */
export default defineModule({
  meta: {
    id: 'eager-attention',
    name: 'Eager (unfused) Attention',
    shortName: 'Eager',
    slot: 'kernel',
    category: 'Attention Kernel',
    tags: ['baseline', 'materialised-scores', 'quadratic-memory'],
    description: 'Three separate kernels (matmul, softmax, matmul) with the full L×L score matrix materialised in HBM — memory-bound and O(L²) activation memory.',
    paperCitation: { label: 'Vaswani et al. 2017 (reference implementation)', url: 'https://arxiv.org/abs/1706.03762' },
    color: '#64748b',
    order: 1,
  },
  schema: {},
  computeMetrics: (ctx) => ({ kernel: { fusedAttention: false, attentionEfficiency: 0.3, tileSize: ctx.training.seqLen } }),
  compatibility: (ctx) =>
    ctx.training.seqLen >= 16384
      ? [{ severity: 'warning' as const, message: `Eager attention at ${ctx.training.seqLen.toLocaleString()} tokens materialises ${fmtBytes(ctx.model.nHeads * ctx.training.seqLen ** 2 * 2)} of scores per sequence per layer` }]
      : [],
  inspect: (_p, ctx, r) => {
    const { nHeads: h } = ctx.model;
    const s = ctx.training.seqLen;
    const core = r.roofline.points.find((pt) => pt.slot === 'attention' && pt.label.endsWith('core'));
    return {
      tensorIO: [
        { label: 'S = QKᵀ', shape: `[B, ${h}, L, d_h] × [B, ${h}, d_h, L] → [B, ${h}, ${s}, ${s}] (HBM)` },
        { label: 'P = softmax(S)', shape: `[B, ${h}, ${s}, ${s}] → [B, ${h}, ${s}, ${s}] (HBM)` },
        { label: 'O = PV', shape: `[B, ${h}, ${s}, ${s}] × [B, ${h}, ${s}, d_h] → [B, ${h}, ${s}, d_h]` },
      ],
      equations: [
        `saved activations ≈ 5·a·s² bytes / layer / seq  (Korthikanti) → ${EAGER_QUADRATIC_ELEMS_PER_SCORE}·n_h·L elems / token`,
        `HBM traffic ≈ ${EAGER_BYTES_PER_SCORE} B per score (write S fp32, read, write P, read P)`,
      ],
      notes: ['Arithmetic intensity of softmax ≈ O(1) FLOP/byte → bandwidth-bound regardless of GPU.'],
      stats: [
        { label: 'Scores / sequence / layer', value: fmtBytes(h * s * s * 2) },
        { label: 'Attention-core intensity', value: core ? `${core.arithmeticIntensity.toFixed(1)} FLOP/B` : '—' },
        { label: 'Step-time share', value: fmtPct(r.bottleneck.bySlot.kernel.score) },
      ],
      visualKey: eagerKey(ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
