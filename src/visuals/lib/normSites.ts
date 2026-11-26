import { TorusGeometry, type ColorRepresentation } from 'three';
import type { LayerAnchors, Params } from '@/core/types';
import type { Kit } from './kit';
import { glowMat } from './materials';
import { commit, instanced, setTRS } from './instancing';
import { bool, str } from './params';

const GAP = 0.28;

/**
 * Collar heights for a normalisation module, from the shared `placement` param
 * (pre: below each sub-block, post: above, sandwich: both). Every norm module uses this so a
 * hot-swap (RMSNorm → DyT) keeps the rings where the user put them.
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

/** Two tilting mini rings at the attention core when `qkNorm` is on; null otherwise. */
export function qkNormRings(kit: Kit, params: Params, A: LayerAnchors, color: ColorRepresentation): { update(t: number): void } | null {
  if (!bool(params, 'qkNorm', false)) return null;
  const geo = kit.bag.add(new TorusGeometry(0.75, 0.035, 6, kit.seg(48, 24)));
  const rings = instanced(kit, geo, glowMat(kit, color, 3), 2, 'qk-norm');
  kit.root.add(rings);
  const update = (t: number) => {
    setTRS(rings, 0, 0, A.attentionY + 0.5, 0, Math.PI / 2 + 0.3 * Math.sin(t), t, 0);
    setTRS(rings, 1, 0, A.attentionY - 0.5, 0, Math.PI / 2 - 0.3 * Math.sin(t), -t, 0);
    commit(rings);
  };
  update(0);
  return { update };
}
