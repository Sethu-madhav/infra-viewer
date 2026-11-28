import { defineModule } from '@/core/defineModule';
import { createMicroVisual, createVisual } from './nope.visual';
import { nopeKey } from '@/visuals/visualKeys';

/** NoPE: no explicit positional signal; the causal mask alone lets the model infer position. */
export default defineModule({
  meta: {
    id: 'nope',
    name: 'No Positional Encoding',
    shortName: 'NoPE',
    slot: 'posenc',
    category: 'Positional Encoding',
    tags: ['implicit', 'causal-mask', 'length-generalization'],
    description: 'Drops positional encodings entirely — decoder-only transformers recover position from the causal mask.',
    paperCitation: { label: 'Kazemnejad et al. 2023 — The Impact of Positional Encoding on Length Generalization (arXiv:2305.19466)', url: 'https://arxiv.org/abs/2305.19466' },
    color: '#94a3b8',
    order: 3,
  },
  schema: {},
  computeMetrics: () => ({}),
  compatibility: (ctx) =>
    ctx.training.seqLen > 65536
      ? [{ severity: 'info' as const, message: 'NoPE at very long context is unproven at scale; hybrids (e.g. NoPE every 4th layer + RoPE) are common' }]
      : [],
  inspect: () => ({
    tensorIO: [{ label: 'Identity', shape: '[B, L, d] → [B, L, d]' }],
    equations: ['Aᵢⱼ = softmax_j(qᵢ·kⱼᵀ/√d),  j ≤ i   (causal mask is the only positional cue)'],
    notes: ['Zero parameters, zero FLOPs.', 'Kazemnejad et al. show NoPE can represent absolute and relative positions and length-generalises better than RoPE/ALiBi in small models.'],
    stats: [{ label: 'Params', value: '0' }],
    visualKey: nopeKey(),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
