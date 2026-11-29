import { TorusGeometry, type ColorRepresentation } from 'three';
import type { LayerAnchors, Params } from '@/core/types';
import type { Kit } from './kit';
import { clayMat } from './materials';
import { commit, instanced, setTRS } from './instancing';
import { ballGeo, CREAM } from './clay';
import { bool, str } from './params';

/**
 * Clearance from a sub-block to the centre of the collar under it / over it. The collars are shallow
 * funnels spanning about −0.26 … +0.16 around their centre (input side down, the flow runs up), so
 * the upper (sandwich) collar sits a little further off the block than the lower one.
 */
const GAP_BELOW = 0.3;
const GAP_ABOVE = 0.4;
/** Residual-stream spine x in the layer view (mirrors `SPINE_X` in scene/views, which is tested to match). */
export const NORM_SPINE_X = -5.5;
/** The final norm sits this far under the top of the layer view: just below the LM-head plinth, above the layer-boundary bar. */
export const FINAL_NORM_DROP = 1.9;

/** One norm collar: centre, inner radius and how much its outer rim / ledge shrink relative to a block collar. */
export interface NormSite {
  x: number;
  y: number;
  rIn: number;
  rOutScale: number;
  name?: string;
}

/**
 * Collar sites for a normalisation module, from the shared `placement` param. Every norm module uses
 * this, so a hot-swap (RMSNorm → DyT) keeps the collars where the user put them:
 * - pre: one block collar under attention and one under the FFN, plus the final norm right under
 *   the LM head (outside the repeated layer, above its boundary bar);
 * - sandwich: block collars both below and above each sub-block, plus the final norm;
 * - post: no final norm; the two norms wrap the residual spine just above each ⊕ add
 *   (Norm(x + F(x)) normalises the stream itself, not the sub-block input).
 */
export function normSites(params: Params, A: LayerAnchors): NormSite[] {
  const placement = str(params, 'placement', 'pre');
  const bh = A.blockHalfHeight;
  if (placement === 'post')
    return [A.residual1Y, A.residual2Y].map((y) => ({ x: NORM_SPINE_X, y: y + 0.52, rIn: 0.62, rOutScale: 0.34 }));
  const out: NormSite[] = [];
  for (const by of [A.attentionY, A.ffnY]) {
    out.push({ x: 0, y: by - bh - GAP_BELOW, rIn: 3.05, rOutScale: 1 });
    if (placement === 'sandwich') out.push({ x: 0, y: by + bh + GAP_ABOVE, rIn: 3.05, rOutScale: 1 });
  }
  out.push({ x: 0, y: A.layerTopY - FINAL_NORM_DROP, rIn: 2.35, rOutScale: 0.78, name: 'final-norm' });
  return out;
}

/** Collar heights only (kept for older callers and the EXTENDING example); see `normSites`. */
export function normSiteYs(params: Params, A: LayerAnchors): number[] {
  return normSites(params, A).map((s) => s.y);
}

export type QkNormKind = 'rms' | 'layer' | 'dyt';

/**
 * Two small chunky clay rings (Q over K) floating above the centre of the attention diorama when
 * `qkNorm` is on; null otherwise. The attention visuals keep that spot clear. Each norm shows its own
 * mechanism in miniature: RMSNorm rings carry one orbiting ball (the RMS), LayerNorm rings are a
 * stepped ice + teal pair with two counter-orbiting balls (mean, then variance), DyT rings carry no
 * ball and squash along tanh(α·…) instead.
 */
export function qkNormRings(
  kit: Kit,
  params: Params,
  A: LayerAnchors,
  color: ColorRepresentation,
  kind: QkNormKind = 'rms',
  alpha = 0.5,
): { update(t: number, flow?: number): void } | null {
  if (!bool(params, 'qkNorm', false)) return null;
  const geo = kit.bag.add(new TorusGeometry(0.55, 0.11, kit.seg(14, 8), kit.seg(40, 20)));
  geo.rotateX(Math.PI / 2);
  const rings = instanced(kit, geo, clayMat(kit, color, { roughness: 0.7 }), 2, 'qk-norm');
  kit.root.add(rings);
  let inner: ReturnType<typeof instanced> | null = null;
  if (kind === 'layer') {
    const g2 = kit.bag.add(new TorusGeometry(0.4, 0.08, kit.seg(12, 6), kit.seg(32, 16)));
    g2.rotateX(Math.PI / 2);
    inner = instanced(kit, g2, clayMat(kit, kit.theme.accent.ice, { roughness: 0.7 }), 2, 'qk-norm-inner');
    kit.root.add(inner);
  }
  const nb = kind === 'rms' ? 1 : kind === 'layer' ? 2 : 0;
  const balls = nb ? instanced(kit, ballGeo(kit, 0.075), clayMat(kit, CREAM, { roughness: 0.55 }), 2 * nb, 'qk-norm-balls') : null;
  if (balls) kit.root.add(balls);
  const ys = [A.attentionY + 1.55, A.attentionY + 1.1];
  const update = (t: number, flow = 0) => {
    for (let r = 0; r < 2; r++) {
      const sgn = r === 0 ? 1 : -1;
      const y = ys[r] + 0.04 * Math.sin(t * 1.6 + r * 1.5);
      const sq = kind === 'dyt' ? Math.tanh(alpha * 4 * Math.sin(flow * 2.2 + r)) : 0;
      setTRS(rings, r, 0, y, 0, sgn * 0.12 * Math.sin(t), 0, sgn * 0.08 * Math.cos(t), 1 + 0.03 * sq, 1 - 0.3 * sq, 1 + 0.03 * sq);
      if (inner) setTRS(inner, r, 0, y + 0.1, 0, sgn * 0.12 * Math.sin(t), 0, sgn * 0.08 * Math.cos(t));
      if (balls)
        for (let k = 0; k < nb; k++) {
          const ang = flow * 1.4 * (k === 0 ? 1 : -1) + r * Math.PI + k * 1.3;
          const rr = k === 0 ? 0.55 : 0.4;
          setTRS(balls, r * nb + k, Math.cos(ang) * rr, y + (k === 0 ? 0.13 : 0.2), Math.sin(ang) * rr);
        }
    }
    commit(rings);
    if (inner) commit(inner);
    if (balls) commit(balls);
  };
  update(0);
  return { update };
}
