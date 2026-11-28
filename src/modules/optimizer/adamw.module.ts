import { defineModule } from '@/core/defineModule';
import { optimizerInspect } from '../_shared/optimizer';
import { createVisual } from './adamw.visual';
import { optimizerKey } from '@/visuals/visualKeys';

/** AdamW: first & second moments (FP32 → 8 B/param, or BF16 → 4 B/param as in DeepSeek-V3). */
export default defineModule({
  meta: {
    id: 'adamw',
    name: 'AdamW',
    shortName: 'AdamW',
    slot: 'optimizer',
    category: 'Optimizer & Memory',
    tags: ['default', 'adaptive', 'decoupled-wd'],
    description: 'Adam with decoupled weight decay — two moment buffers per parameter. The LLM pretraining default.',
    paperCitation: { label: 'Loshchilov & Hutter 2017 — Decoupled Weight Decay (arXiv:1711.05101)', url: 'https://arxiv.org/abs/1711.05101' },
    color: '#f43f5e',
    order: 0,
  },
  schema: {
    stateDtype: {
      type: 'enum',
      label: 'Moment dtype',
      default: 'fp32',
      options: [
        { value: 'fp32', label: 'FP32 (8 B/param)' },
        { value: 'bf16', label: 'BF16 (4 B/param, DeepSeek-V3)' },
      ],
    },
  },
  computeMetrics: (_ctx, p) => {
    const sb = p.stateDtype === 'bf16' ? 4 : 8;
    // read g, m, v, master; write m, v, master, low-precision weights
    return { optimizer: { stateBytesPerParam: sb, flopsPerParam: 14, bytesPerParam: 2 + 2 * sb + 8 + 2 } };
  },
  inspect: (p, ctx, r) => ({
    ...optimizerInspect(r, [{ label: 'State', shape: 'm, v ∈ ℝ^Ψ (sharded under ZeRO ≥ 1)' }], [
      'mₜ = β₁mₜ₋₁ + (1−β₁)gₜ,   vₜ = β₂vₜ₋₁ + (1−β₂)gₜ²',
      'θₜ = θₜ₋₁ − η(m̂ₜ / (√v̂ₜ + ε) + λθₜ₋₁)',
    ], ['Mixed-precision footprint: 2 (w) + 2 (g) + 4 (master) + 8 (m, v) = 16 B/param (Ultra-Scale Playbook).']),
    visualKey: optimizerKey('adamw', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
