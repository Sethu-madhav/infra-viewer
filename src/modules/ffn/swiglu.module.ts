import { defineModule } from '@/core/defineModule';
import { denseFfnIssues, denseFfnMetrics, ffnDimParam, ffnStats } from '../_shared/ffn';
import { createMicroVisual, createVisual } from './swiglu.visual';
import { gatedFfnKey } from '@/visuals/visualKeys';

/** SwiGLU: (SiLU(xW_g) ⊙ xW_u)·W_d — three d×f matrices (Llama, Mistral, DeepSeek dense layers). */
export default defineModule({
  meta: {
    id: 'swiglu',
    name: 'SwiGLU Gated MLP',
    shortName: 'SwiGLU',
    slot: 'ffn',
    category: 'FFN / MLP Layer',
    tags: ['gated', 'llama', 'silu'],
    description: 'Gated linear unit with a Swish/SiLU gate. Uses d_ff ≈ 8/3·d (×3 matrices) to match a 4·d plain MLP’s parameter count.',
    paperCitation: { label: 'Shazeer 2020 — GLU Variants Improve Transformer (arXiv:2002.05202)', url: 'https://arxiv.org/abs/2002.05202' },
    color: '#10b981',
    order: 0,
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
      equations: ['FFN(x) = (SiLU(x·W_g) ⊙ x·W_u)·W_d', 'SiLU(z) = z·σ(z)', `params = 3·d·d_ff = ${(3 * d * p.ffnDim).toLocaleString()}`],
      notes: ['Activations saved: input, gate, up, act(gate) and gated product (d + 4·d_ff per token).', 'A negative gate pre-activation shuts its channel: SiLU(g) ≥ −0.278 (minimum at g ≈ −1.28), so up ⊙ SiLU(g) ≈ 0.'],
      stats: ffnStats(p.ffnDim, ctx, r),
      visualKey: gatedFfnKey('swiglu', p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
