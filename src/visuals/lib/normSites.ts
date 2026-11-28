import { TorusGeometry, type ColorRepresentation } from 'three';
import type { LayerAnchors, Params } from '@/core/types';
import type { Kit } from './kit';
import { clayMat } from './materials';
import { commit, instanced, setTRS } from './instancing';
import { bool, str } from './params';

const GAP = 0.28;

/**
 * Collar heights for a normalisation module, from the shared `placement` param
 * (pre: below each sub-block, post: above, sandwich: both). Every norm module uses this so a
 * hot-swap (RMSNorm → DyT) keeps the collars where the user put them.
 */
export function normSiteYs(params: Params, A: LayerAnchors): number[] {
  const placement = str(params, 'placement', 'pre');
  const ys: number[] = [];
  for (const by of [A.attentionY, A.ffnY]) {
    if (placement === 'pre' || placement === 'sandwich') ys.push(by - A.blockHalfHeight - GAP);
    if (placement === 'post' || placement === 'sandwich') ys.push(by + A.blockHalfHeight + GAP);
  }
  return ys.length ? ys : [A.attentionY - A.blockHalfHeight - GAP, A.ffnY - A.blockHalfHeight - GAP];
}

/**
 * Two small chunky clay rings (Q over K) floating above the centre of the attention diorama when
 * `qkNorm` is on; null otherwise. The attention visuals keep that spot clear. They rock gently in
 * counter-phase so they read as a pair.
 */
export function qkNormRings(kit: Kit, params: Params, A: LayerAnchors, color: ColorRepresentation): { update(t: number): void } | null {
  if (!bool(params, 'qkNorm', false)) return null;
  const geo = kit.bag.add(new TorusGeometry(0.55, 0.11, kit.seg(14, 8), kit.seg(40, 20)));
  geo.rotateX(Math.PI / 2);
  const rings = instanced(kit, geo, clayMat(kit, color, { roughness: 0.7 }), 2, 'qk-norm');
  kit.root.add(rings);
  const update = (t: number) => {
    setTRS(rings, 0, 0, A.attentionY + 1.55 + 0.04 * Math.sin(t * 1.6), 0, 0.12 * Math.sin(t), 0, 0.08 * Math.cos(t));
    setTRS(rings, 1, 0, A.attentionY + 1.1 + 0.04 * Math.sin(t * 1.6 + 1.5), 0, -0.12 * Math.sin(t), 0, -0.08 * Math.cos(t));
    commit(rings);
  };
  update(0);
  return { update };
}
