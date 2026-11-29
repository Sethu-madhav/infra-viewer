import { defineModule } from '@/core/defineModule';
import { denseFfnIssues, denseFfnMetrics, ffnDimParam, ffnStats } from '../_shared/ffn';
import { createMicroVisual, createVisual } from './relu-mlp.visual';
import { reluMlpKey } from '@/visuals/visualKeys';

/** Plain two-matrix MLP: act(xW₁ + b₁)W₂ + b₂ (original Transformer ReLU; GPT-2/3 GELU). */
export default defineModule({
  meta: {
    id: 'relu-mlp',
    name: 'Plain MLP (ReLU / GELU)',
    shortName: 'MLP',
    slot: 'ffn',
    category: 'FFN / MLP Layer',
    tags: ['classic', 'gpt-3', 'ungated'],
    description: 'Two dense layers with a pointwise non-linearity and d_ff = 4·d — the original transformer FFN.',
    paperCitation: { label: 'Vaswani et al. 2017 (ReLU); Hendrycks & Gimpel 2016 — GELU (arXiv:1606.08415)', url: 'https://arxiv.org/abs/1606.08415' },
    color: '#86efac',
    order: 2,
  },
  schema: {
    ffnDim: ffnDimParam(16384),
    activation: {
      type: 'enum',
      label: 'Activation',
      default: 'relu',
      options: [
        { value: 'relu', label: 'ReLU' },
        { value: 'gelu', label: 'GELU (GPT-2/3)' },
      ],
    },
    bias: { type: 'bool', label: 'Biases', default: true },
  },
  computeMetrics: (ctx, p) => denseFfnMetrics(ctx, p.ffnDim, false, p.bias),
  compatibility: (ctx, p) => denseFfnIssues(ctx, p.ffnDim),
  inspect: (p, ctx, r) => {
    const d = ctx.model.dModel;
    const tp = ctx.parallel.tp;
    return {
      tensorIO: [
        { label: 'Up', shape: `[B, L, ${d}] → [B, L, ${p.ffnDim / tp}]${tp > 1 ? ` (TP ${tp})` : ''}` },
        { label: 'Down', shape: `[B, L, ${p.ffnDim / tp}] → [B, L, ${d}]` },
      ],
      equations: [p.activation === 'gelu' ? 'FFN(x) = GELU(x·W₁ + b₁)·W₂ + b₂' : 'FFN(x) = max(0, x·W₁ + b₁)·W₂ + b₂', `params = 2·d·d_ff${p.bias ? ' + d_ff + d' : ''}`],
      notes: [
        'Activations saved: input, pre-activation and post-activation (d + 2·d_ff per token).',
        p.activation === 'gelu' ? 'GELU(z) = z·Φ(z): negative pre-activations pass a small value and a small gradient.' : 'ReLU: channels with a negative pre-activation output exactly 0 and pass no gradient back to W₁.',
      ],
      stats: ffnStats(p.ffnDim, ctx, r),
      visualKey: reluMlpKey(p, ctx),
    };
  },
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
  createMicroGeometry: (p, theme, ctx) => createMicroVisual(p, theme, ctx),
});
