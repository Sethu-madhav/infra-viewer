import { BoxGeometry, CylinderGeometry, TorusGeometry } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { crystalMat, glassMat, glowMat } from '../lib/materials';
import { commit, instanced, setTRS } from '../lib/instancing';
import { bool, str } from '../lib/params';

const RING_R = 3.4;

/**
 * RMSNorm (single cobalt collar) / LayerNorm (dual mean + variance caliper). Anchored at the layer
 * origin; places its own collars from ctx.anchors per `placement` (pre / post / sandwich) and adds
 * small Q/K rings at the attention core when `qkNorm`.
 */
export function buildNorm(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'rms' | 'layer'): VisualHandle {
  const kit = createKit(theme, ctx, kind === 'rms' ? 'rmsnorm' : 'layernorm');
  const A = ctx.anchors;
  const placement = str(params, 'placement', 'pre');
  const qk = bool(params, 'qkNorm', false);
  const gap = 0.28;
  const ys: number[] = [];
  for (const by of [A.attentionY, A.ffnY]) {
    if (placement === 'pre' || placement === 'sandwich') ys.push(by - A.blockHalfHeight - gap);
    if (placement === 'post' || placement === 'sandwich') ys.push(by + A.blockHalfHeight + gap);
  }
  if (ys.length === 0) ys.push(A.attentionY - A.blockHalfHeight - gap, A.ffnY - A.blockHalfHeight - gap);
  const color = kind === 'rms' ? theme.accent.cobalt : theme.accent.ice;
  const seg = kit.seg(128, 64);
  const ringGeo = kit.bag.add(new TorusGeometry(RING_R, 0.045, 8, seg));
  ringGeo.rotateX(Math.PI / 2);
  const perSite = kind === 'rms' ? 1 : 2;
  const rings = instanced(kit, ringGeo, glowMat(kit, color, 2.6), ys.length * perSite, 'norm-rings');
  // Glass collar band.
  const bandGeo = kit.bag.add(new CylinderGeometry(RING_R + 0.02, RING_R + 0.02, kind === 'rms' ? 0.16 : 0.34, seg, 1, true));
  const bands = instanced(kit, bandGeo, glassMat(kit, color, { opacity: 0.18, emissiveIntensity: 0.6 }), ys.length, 'norm-bands');
  ys.forEach((y, s) => {
    setTRS(bands, s, 0, y, 0);
    if (kind === 'rms') setTRS(rings, s, 0, y, 0);
    else {
      setTRS(rings, s * 2, 0, y - 0.15, 0, 0, 0, 0, 0.985, 1, 0.985); // mean
      setTRS(rings, s * 2 + 1, 0, y + 0.15, 0, 0, 0, 0, 1.03, 1, 1.03); // variance
    }
  });
  commit(rings);
  commit(bands);
  kit.root.add(bands, rings);
  // LayerNorm caliper jaws bridging the mean/variance rings; RMSNorm gets fine scale ticks.
  const jawsPer = kind === 'layer' ? 8 : 16;
  const jawGeo = kit.bag.add(kind === 'layer' ? new BoxGeometry(0.1, 0.42, 0.22) : new BoxGeometry(0.04, 0.22, 0.12));
  const jaws = instanced(kit, jawGeo, crystalMat(kit, { color: kind === 'layer' ? theme.accent.teal : theme.accent.cobalt, intensity: 2, opacity: 0.75, base: -0.21, height: 0.42 }), ys.length * jawsPer, 'calipers');
  kit.root.add(jaws);
  // QK-norm mini rings at the attention core.
  const qkRings = qk ? instanced(kit, kit.bag.add(new TorusGeometry(0.75, 0.035, 6, kit.seg(48, 24))), glowMat(kit, theme.accent.violet, 3), 2, 'qk-norm') : null;
  if (qkRings) kit.root.add(qkRings);
  const place = (rot: number) => {
    ys.forEach((y, s) => {
      for (let j = 0; j < jawsPer; j++) {
        const a = (j / jawsPer) * Math.PI * 2 + rot * (s % 2 === 0 ? 1 : -1);
        setTRS(jaws, s * jawsPer + j, Math.cos(a) * (RING_R + 0.03), y, Math.sin(a) * (RING_R + 0.03), 0, -a, 0);
      }
    });
    commit(jaws);
  };
  place(0);
  return finishKit(kit, {
    radius: RING_R + 0.3,
    halo: { radius: RING_R + 0.45, y: ys[0] - 0.05, color },
    update(a) {
      place(a.t * 0.15);
      if (qkRings) {
        setTRS(qkRings, 0, 0, A.attentionY + 0.5, 0, Math.PI / 2 + 0.3 * Math.sin(a.t), a.t, 0);
        setTRS(qkRings, 1, 0, A.attentionY - 0.5, 0, Math.PI / 2 - 0.3 * Math.sin(a.t), -a.t, 0);
        commit(qkRings);
      }
    },
  });
}
