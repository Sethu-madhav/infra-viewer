import { defineModule } from '@/core/defineModule';
import { fmtCount } from '@/engine/format';
import { createMicroVisual, createVisual } from './learned-absolute.visual';
import { learnedAbsoluteKey } from '@/visuals/visualKeys';

/** Learned absolute positions (GPT-2/3): P ∈ ℝ^{L_max×d} added to token embeddings. */
export default defineModule({
  meta: {
    id: 'learned-absolute',
    name: 'Learned Absolute Positions',
    shortName: 'Abs',
    slot: 'posenc',
    category: 'Positional Encoding',
    tags: ['absolute', 'gpt-3', 'learned'],
    description: 'A trainable vector per position index, added to the token embedding. Cannot extrapolate past L_max.',
    paperCitation: { label: 'Vaswani et al. 2017 / Radford et al. 2019 (GPT-2)', url: 'https://arxiv.org/abs/1706.03762' },
    color: '#f59299',
    order: 4,
  },
  schema: {
    maxPositions: { type: 'int', label: 'Max positions L_max', default: 2048, min: 128, max: 131072, scale: 'pow2', unit: 'tokens' },
  },
  computeMetrics: (ctx, p) => ({ globalParams: p.maxPositions * ctx.model.dModel }),
  compatibility: (ctx, p) => {
    const s = ctx.training.seqLen;
    const out = [];
    if (s > p.maxPositions) out.push({ severity: 'error' as const, message: `seqLen ${s} exceeds the learned position table (${p.maxPositions})` });
    if (p.maxPositions > 16384) out.push({ severity: 'warning' as const, message: `Learned absolute positions at ${p.maxPositions.toLocaleString()} tokens: far positions get few gradient updates` });
    return out;
  },
  inspect: (p, ctx) => ({
    tensorIO: [{ label: 'Add', shape: `[B, L, ${ctx.model.dModel}] + P[:L] → [B, L, ${ctx.model.dModel}]` }],
    equations: ['h₀ = E[x] + P[0:L],   P ∈ ℝ^{L_max × d}'],
    notes: [
      'Used by GPT-2 / GPT-3 (L_max = 2048). No extrapolation beyond L_max.',
      ...(ctx.training.seqLen < p.maxPositions ? [`Rows past seqLen ${ctx.training.seqLen.toLocaleString()} get no gradient at this sequence length.`] : []),
    ],
    stats: [{ label: 'Params', value: fmtCount(p.maxPositions * ctx.model.dModel) }],
    visualKey: learnedAbsoluteKey(p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
