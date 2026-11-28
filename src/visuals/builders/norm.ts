import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setTRS } from '../lib/instancing';
import { normSiteYs, qkNormRings } from '../lib/normSites';
import { ballGeo, CREAM, washerGeo } from './clay-attn';

const RING_IN = 3.05;

/**
 * Normalisation collars: flat clay washers just outside the attention / FFN plinths, one per site
 * from ctx.anchors per `placement` (pre / post / sandwich), plus two small Q/K rings over the
 * attention diorama when `qkNorm` (both via lib/normSites, shared with DyT). The cream balls riding
 * a collar count its reductions: RMSNorm is one cobalt washer with one ball (the RMS); LayerNorm is
 * a stepped pair (ice under teal) with a ball on each step (the mean, then the variance). DyT has
 * no reduction, so it has no ball.
 */
export function buildNorm(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'rms' | 'layer'): VisualHandle {
  const kit = createKit(theme, ctx, kind === 'rms' ? 'rmsnorm' : 'layernorm');
  const A = ctx.anchors;
  const ys = normSiteYs(params, A);
  const color = kind === 'rms' ? theme.accent.cobalt : theme.accent.ice;
  // [outer radius, height, y offset, colour, ball radius] per step of the collar.
  const steps: [number, number, number, string, number][] =
    kind === 'rms'
      ? [[3.55, 0.2, 0, theme.accent.cobalt, 0.17]]
      : [
          [3.75, 0.16, -0.08, theme.accent.ice, 0.14],
          [3.4, 0.16, 0.08, theme.accent.teal, 0.13],
        ];
  const balls = instanced(kit, ballGeo(kit), clayMat(kit, CREAM, { roughness: 0.55 }), ys.length * steps.length, 'norm-balls');
  steps.forEach(([rOut, h], k) => {
    const rings = instanced(kit, washerGeo(kit, RING_IN, rOut, h), clayMat(kit, steps[k][3], { roughness: 0.75 }), ys.length, k === 0 ? 'norm-rings' : 'norm-rings-upper');
    ys.forEach((y, s) => setTRS(rings, s, 0, y + steps[k][2], 0));
    commit(rings);
    kit.root.add(rings);
  });
  kit.root.add(balls);
  // Each ball rides the exposed ledge of its step: on LayerNorm the lower washer sticks out past
  // the upper one, so both balls stay visible.
  const ledgeR = steps.map(([rOut], k) => (k + 1 < steps.length ? (rOut + steps[k + 1][0]) / 2 : (RING_IN + rOut) / 2));
  const qkRings = qkNormRings(kit, params, A, kind === 'rms' ? color : theme.accent.teal);
  const place = (t: number, flow: number) => {
    ys.forEach((y, s) => {
      steps.forEach(([, h, dy, , r], k) => {
        // Mean and variance circle in opposite directions so the two passes read as two.
        const a = flow * 0.6 * (k === 0 ? 1 : -1) + s * Math.PI * 0.75 + k * Math.PI;
        const bob = 0.015 * Math.sin(t * 2.4 + s + k);
        setTRS(balls, s * steps.length + k, Math.cos(a) * ledgeR[k], y + dy + h / 2 + r * 0.85 + bob, Math.sin(a) * ledgeR[k], 0, 0, 0, r);
      });
    });
    commit(balls);
  };
  place(0, 0);
  return finishKit(kit, {
    radius: 3.9,
    halo: { radius: RING_IN + 0.85, y: ys[0] - 0.12, color },
    update(a) {
      place(a.t, a.flow);
      qkRings?.update(a.t);
    },
  });
}
