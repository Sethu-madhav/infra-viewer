import { defineModule } from '@/core/defineModule';
import { denseFfnIssues, denseFfnMetrics, ffnDimParam, ffnStats } from '../_shared/ffn';
import { createMicroVisual, createVisual } from './geglu.visual';
import { gatedFfnKey } from '@/visuals/visualKeys';

/** GeGLU: (GELU(xW_g) ⊙ xW_u)·W_d (T5 v1.1, Gemma). */
export default defineModule({
  meta: {
    id: 'geglu',
    name: 'GeGLU Gated MLP',
    shortName: 'GeGLU',
    slot: 'ffn',
    category: 'FFN / MLP Layer',
    tags: ['gated', 'gemma', 'gelu'],
    description: 'Gated linear unit with a GELU gate; same cost profile as SwiGLU.',
    paperCitation: { label: 'Shazeer 2020 — GLU Variants Improve Transformer (arXiv:2002.05202)', url: 'https://arxiv.org/abs/2002.05202' },
    color: '#34d399',
    order: 1,
  },
  schema: { ffnDim: ffnDimParam(14336) },
  computeMetrics: (ctx, p) => denseFfnMetrics(ctx, p.ffnDim, true, false),
  compatibility: (ctx, p) => denseFfnIssues(ctx, p.ffnDim),
  inspect: (p, ctx, r) => {
    const d = ctx.model.dModel;
    const tp = ctx.parallel.tp;
    return {
      tensorIO: [
        { label: 'Gate & up', shape: `[B, L, ${d}] → 2 × [B, L, ${p.ffnDim / tp}]${tp > 1 ? ` (TP ${tp})` : ''}` },
        { label: 'Down', shape: `[B, L, ${p.ffnDim / tp}] → [B, L, ${d}]` },
      ],
      equations: ['FFN(x) = (GELU(x·W_g) ⊙ x·W_u)·W_d', 'GELU(z) ≈ ½z(1 + tanh(√(2/π)(z + 0.044715z³)))'],
      notes: ['Used by Gemma; GELU costs a few more elementwise FLOPs than SiLU (negligible vs the GEMMs).', 'A negative gate pre-activation shuts its channel: GELU(g) ≥ −0.17 (minimum at g ≈ −0.75), so up ⊙ GELU(g) ≈ 0.'],
      stats: ffnStats(p.ffnDim, ctx, r),
      visualKey: gatedFfnKey('geglu', p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
