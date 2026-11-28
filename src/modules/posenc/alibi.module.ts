import { defineModule } from '@/core/defineModule';
import { createMicroVisual, createVisual } from './alibi.visual';
import { alibiKey } from '@/visuals/visualKeys';

/** ALiBi: add −m_h·|i − j| to attention logits, head slopes m_h = 2^(−8h/n_h). No parameters. */
export default defineModule({
  meta: {
    id: 'alibi',
    name: 'Attention with Linear Biases',
    shortName: 'ALiBi',
    slot: 'posenc',
    category: 'Positional Encoding',
    tags: ['relative', 'bias', 'extrapolation'],
    description: 'Penalises attention scores linearly with distance using fixed per-head slopes; no position embeddings at all.',
    paperCitation: { label: 'Press et al. 2021 — Train Short, Test Long (arXiv:2108.12409)', url: 'https://arxiv.org/abs/2108.12409' },
    color: '#f472b6',
    order: 2,
  },
  schema: {
    slopeBase: { type: 'float', label: 'Slope exponent', description: 'm_h = 2^(−base·h/n_h)', default: 8, min: 1, max: 16, step: 0.5, advanced: true },
  },
  computeMetrics: () => ({}),
  compatibility: (ctx) => {
    const s = ctx.training.seqLen;
    const out = [];
    if (s > 32768) out.push({ severity: 'warning' as const, message: `ALiBi at ${s.toLocaleString()} tokens: the linear distance penalty makes far tokens effectively invisible` });
    if (!ctx.kernel.fusedAttention && s > 8192) out.push({ severity: 'info' as const, message: 'Eager ALiBi materialises an [n_h, L, L] bias tensor' });
    return out;
  },
  inspect: (p, ctx) => {
    const h = ctx.model.nHeads;
    const slope = (i: number) => Math.pow(2, (-p.slopeBase * i) / h);
    return {
      tensorIO: [{ label: 'Bias add', shape: `[B, n_h, L, L] + [n_h, 1, L] → [B, n_h, L, L]` }],
      equations: ['softmax(qᵢ·kⱼᵀ/√d − m_h·(i − j))', 'm_h = 2^(−8h / n_h),  h = 1 … n_h'],
      notes: ['Zero parameters, applied inside the attention kernel (FlashAttention-2 supports ALiBi natively).'],
      stats: [
        { label: 'Slope head 1', value: slope(1).toExponential(2) },
        { label: `Slope head ${h}`, value: slope(h).toExponential(2) },
      ],
      visualKey: alibiKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
