import { defineModule } from '@/core/defineModule';
import { optimizerInspect } from '../_shared/optimizer';
import { createVisual } from './adafactor.visual';
import { optimizerKey } from '@/visuals/visualKeys';

/** Adafactor: factored second moment (row + column statistics), optional momentum. */
export default defineModule({
  meta: {
    id: 'adafactor',
    name: 'Adafactor',
    shortName: 'Adafactor',
    slot: 'optimizer',
    category: 'Optimizer & Memory',
    tags: ['factored', 't5', 'sublinear-memory'],
    description: 'Approximates Adam’s second moment by a rank-1 outer product of row and column means — sublinear optimizer memory (T5, PaLM).',
    paperCitation: { label: 'Shazeer & Stern 2018 — Adafactor (arXiv:1804.04235)', url: 'https://arxiv.org/abs/1804.04235' },
    color: '#be123c',
    order: 3,
  },
  schema: {
    factored: { type: 'bool', label: 'Factored second moment', default: true },
    momentum: { type: 'bool', label: 'First moment (β₁ > 0)', default: false },
  },
  computeMetrics: (ctx, p) => {
    const v = p.factored ? 8 / ctx.model.dModel : 4;
    const sb = v + (p.momentum ? 2 : 0);
    // read g, states, master; write states, master, low-precision weights (bytes from the precision policy)
    const { weightBytes: wb, gradBytes: gb, masterWeightBytes: mb } = ctx.numerics;
    const bytesPerParam = gb + 2 * sb + (mb > 0 ? 2 * mb + wb : 2 * wb);
    return { optimizer: { stateBytesPerParam: sb, flopsPerParam: 16, bytesPerParam } };
  },
  inspect: (p, ctx, r) => ({
    ...optimizerInspect(r, [{ label: 'State', shape: p.factored ? `R ∈ ℝ^{n_rows}, C ∈ ℝ^{n_cols}  (≈ 2/${ctx.model.dModel} per param)` : 'V ∈ ℝ^Ψ' }], [
      'Rₜ = β₂Rₜ₋₁ + (1−β₂)(Gₜ² + ε)·1ₘ,   Cₜ = β₂Cₜ₋₁ + (1−β₂)1ₙᵀ(Gₜ² + ε)',
      'V̂ₜ = RₜCₜ / (1ₙᵀRₜ),   Uₜ = Gₜ / √V̂ₜ  (clipped to RMS ≤ d)',
    ], [p.momentum ? 'Momentum kept in BF16 (2 B/param).' : 'No first moment: near-zero optimizer memory.']),
    visualKey: optimizerKey('adafactor', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
