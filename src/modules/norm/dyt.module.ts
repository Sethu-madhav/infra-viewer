import { Mesh, TorusGeometry } from 'three';
import { defineModule } from '@/core/defineModule';
import { clayMat, createKit, finishKit, normSiteYs, qkNormRings } from '@/visuals/lib';
import { NORM_SCHEMA, normInspect, normIssues, normMetrics } from '../_shared/norm';

/** DyT: y = γ·tanh(α·x) + β — an element-wise, reduction-free drop-in for LayerNorm. */
export default defineModule({
  meta: {
    id: 'dyt',
    name: 'Dynamic Tanh',
    shortName: 'DyT',
    slot: 'norm',
    category: 'Normalization',
    tags: ['norm-free', 'elementwise', '2025'],
    description: 'Replaces normalisation with a learnable scaled tanh: no mean/variance reduction, same γ/β as LayerNorm plus one scalar α.',
    paperCitation: { label: 'Zhu et al. 2025 — Transformers without Normalization (arXiv:2503.10622)', url: 'https://arxiv.org/abs/2503.10622' },
    color: '#f472b6',
    order: 2,
  },
  schema: NORM_SCHEMA, // same keys as RMSNorm/LayerNorm → placement & QK-Norm carry over on hot-swap
  computeMetrics: (ctx, p) => normMetrics(ctx, p, 2), // γ and β per channel (α is one scalar)
  compatibility: (ctx, p) => normIssues(ctx, p),
  inspect: (p, ctx, r) => normInspect('DyT', 'y = γ ⊙ tanh(α·x) + β', p, ctx, r),
  createGeometry: (p, theme, ctx) => {
    const kit = createKit(theme, ctx, 'dyt');
    const ys = normSiteYs(p, ctx.anchors); // pre / post / sandwich, same sites as RMSNorm
    // A round clay donut per site and no ball on it: DyT has no mean/variance reduction to carry.
    const geo = kit.bag.add(new TorusGeometry(3.35, 0.14, kit.seg(16, 8), kit.seg(128, 64)));
    geo.rotateX(Math.PI / 2);
    const mat = clayMat(kit, theme.accent.magenta, { roughness: 0.7 });
    const rings = ys.map((y) => {
      const m = new Mesh(geo, mat);
      m.position.y = y;
      kit.root.add(m);
      return m;
    });
    const qk = qkNormRings(kit, p, ctx.anchors, theme.accent.magenta); // only when qkNorm is on
    return finishKit(kit, {
      radius: 3.7,
      halo: { radius: 3.85, y: ys[0] - 0.1, color: theme.accent.magenta },
      // Donuts squash flat and spring back along a tanh curve: they saturate, never normalise.
      update: (a) => {
        rings.forEach((m, i) => {
          const k = Math.tanh(3 * Math.sin(a.t * 2 + i));
          m.scale.set(1 + 0.012 * k, 1 - 0.22 * k, 1 + 0.012 * k);
        });
        qk?.update(a.t);
      },
    });
  },
});
