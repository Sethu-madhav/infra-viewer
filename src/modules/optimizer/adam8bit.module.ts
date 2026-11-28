import { defineModule } from '@/core/defineModule';
import { optimizerInspect } from '../_shared/optimizer';
import { createVisual } from './adam8bit.visual';
import { optimizerKey } from '@/visuals/visualKeys';

/** 8-bit Adam: block-wise dynamic quantisation of both moments (1 B each + an FP32 absmax per block). */
export default defineModule({
  meta: {
    id: 'adam8bit',
    name: '8-bit Adam (block-wise)',
    shortName: 'Adam8b',
    slot: 'optimizer',
    category: 'Optimizer & Memory',
    tags: ['quantized', 'bitsandbytes', 'memory-saving'],
    description: 'Stores Adam moments in 8 bits with block-wise dynamic quantisation, cutting optimizer memory by ~75% at matched quality.',
    paperCitation: { label: 'Dettmers et al. 2021 — 8-bit Optimizers via Block-wise Quantization (arXiv:2110.02861)', url: 'https://arxiv.org/abs/2110.02861' },
    color: '#fb7185',
    order: 1,
  },
  schema: {
    blockSize: { type: 'int', label: 'Quantisation block', default: 2048, min: 64, max: 8192, scale: 'pow2' },
  },
  computeMetrics: (ctx, p) => {
    const sb = 2 + (2 * 4) / p.blockSize;
    // read g, states, master; write states, master, low-precision weights (bytes from the precision policy)
    const { weightBytes: wb, gradBytes: gb, masterWeightBytes: mb } = ctx.numerics;
    const bytesPerParam = gb + 2 * sb + (mb > 0 ? 2 * mb + wb : 2 * wb);
    return { optimizer: { stateBytesPerParam: sb, flopsPerParam: 24, bytesPerParam } };
  },
  inspect: (p, ctx, r) => ({
    ...optimizerInspect(r, [{ label: 'State', shape: `m, v ∈ int8^Ψ + absmax ∈ ℝ^(Ψ/${p.blockSize}) × 2` }], [
      'q = argmin_j |Qⱼ − x / absmax(block)|   (dynamic tree quantisation)',
      'x̃ = Q[q]·absmax(block)   → dequantise, update in FP32, requantise',
    ], ['Stable-embedding layer recommended for the token embedding.']),
    visualKey: optimizerKey('adam8bit', p, ctx),
  }),
  createGeometry: (p, theme, ctx) => createVisual(p, theme, ctx),
});
