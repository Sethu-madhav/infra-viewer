import { CatmullRomCurve3, Color, CylinderGeometry, TubeGeometry, Vector3, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { bool, num } from '../lib/params';
import { hash01 } from '../lib/rng';
import { CLAY } from '../theme';
import { ballGeo, clayMesh, instanceClay, plinth, sheetGeo, wrap01 } from './clay-forms';

const SHEET_T = 0.12;
const SHEET_GAP = 0.3;
const FAN = 0.13;

interface Fan {
  sheets: InstancedMesh;
  /** Pin (pivot) position and the sheet's centre offset from it, in sheet space. */
  px: number;
  pz: number;
  ox: number;
  oz: number;
  n: number;
  y0: number;
  angle(i: number): number;
}

/**
 * A swatch-book of the embedding table: `n` rounded sheets (vocabulary chunks) of width ∝ d_model,
 * fanned around a navy pin at their back-left corner, gaps between them so the count reads from
 * the side as well as from above.
 */
function sheetFan(kit: Kit, n: number, W: number, D: number, y0: number, color: string, name: string): Fan {
  const sheets = instanced(kit, sheetGeo(kit, W, D, SHEET_T, 0.32), instanceClay(kit, { roughness: 0.78 }), n, name);
  const px = -W / 2 + 0.05, pz = -D / 2 + 0.25;
  const ox = W / 2 - 0.35, oz = D / 2 - 0.35;
  const angle = (i: number) => (i - (n - 1) / 2) * FAN;
  const c = new Color(color), tmp = new Color();
  for (let i = 0; i < n; i++) {
    const a = angle(i), ca = Math.cos(a), sa = Math.sin(a);
    setTRS(sheets, i, px + ox * ca + oz * sa, y0 + SHEET_T / 2 + i * SHEET_GAP, pz - ox * sa + oz * ca, 0, a, 0);
    // Alternate light / dark so adjacent sheets separate without outlines.
    setColor(sheets, i, tmp.copy(c).offsetHSL(0, 0, i % 2 ? 0.05 : -0.02));
  }
  commit(sheets, true);
  kit.root.add(sheets);
  const top = y0 + (n - 1) * SHEET_GAP + SHEET_T;
  const pinGeo = kit.bag.add(new CylinderGeometry(0.09, 0.09, top - y0 + 0.2, kit.seg(16, 8)));
  pinGeo.translate(0, (top - y0 + 0.2) / 2, 0);
  const pin = clayMesh(kit, pinGeo, CLAY.navy, { roughness: 0.7 }, `${name}-pin`);
  pin.position.set(px + 0.25, y0, pz + 0.12);
  const cap = clayMesh(kit, ballGeo(kit, 0.15), CLAY.navy, { roughness: 0.7 }, `${name}-pin-cap`);
  cap.position.set(px + 0.25, top + 0.22, pz + 0.12);
  kit.root.add(pin, cap);
  return { sheets, px, pz, ox, oz, n, y0, angle };
}

/**
 * Embedding & LM head: the vocab × d_model table as a fanned stack of periwinkle sheets on a bone
 * plinth (sheet count grows with log vocab, sheet width with d_model). Each step a few cream token
 * balls are looked up on the top sheet and rise into the model on forward. The LM head sits at
 * the top of the layer as the same fan: periwinkle and linked by a clay rod with beads riding it
 * when the weights are tied, gold and separate when they are not.
 */
export function buildEmbedding(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'embedding');
  const vocab = num(params, 'vocabSize', 128000, 256, 1e7);
  const tied = bool(params, 'tied', false);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const nS = Math.max(2, Math.min(6, Math.round(Math.log2(vocab) / 2 - 5)));
  const W = 2.6 + 1.4 * Math.min(1, Math.max(0, (Math.log2(dModel) - 9) / 5));
  const D = 2.2;
  const FLOOR = -1.0, PH = 0.35;
  kit.root.add(plinth(kit, W + 1.6, PH, D + 1.0, FLOOR, CLAY.bone, 0.16, 'embedding-plinth'));
  const fan = sheetFan(kit, nS, W, D, FLOOR + PH + 0.12, theme.slot.embedding, 'vocab-sheets');

  // Tied loop rod or an untied head, at the top of the layer.
  const topY = ctx.anchors.layerTopY - ctx.anchors.embeddingY - 1.2;
  kit.root.add(plinth(kit, W + 1.0, 0.25, D + 0.6, topY - 0.25, CLAY.bone, 0.12, 'lm-head-plinth'));
  sheetFan(kit, nS, W, D, topY + 0.05, tied ? theme.slot.embedding : theme.accent.gold, 'lm-head');
  let rod: CatmullRomCurve3 | null = null;
  let beads: InstancedMesh | null = null;
  const NB = 5;
  if (tied) {
    const xr = W / 2 + 0.8, xo = Math.max(5.2, xr + 1.4);
    const bottomY = FLOOR + PH + 0.3;
    const P = (x: number, y: number) => new Vector3(x, y, 0);
    rod = new CatmullRomCurve3([P(xr - 0.3, bottomY), P(xo - 0.6, bottomY + 0.3), P(xo, bottomY + 1.8), P(xo, topY - 2), P(xo - 0.6, topY - 0.4), P(xr - 0.3, topY + 0.2)], false, 'centripetal');
    kit.root.add(clayMesh(kit, kit.bag.add(new TubeGeometry(rod, kit.seg(160, 80), 0.08, kit.seg(10, 6), false)), theme.slot.embedding, { roughness: 0.7 }, 'tied-rod'));
    beads = instanced(kit, ballGeo(kit, 0.17), clayMat(kit, CLAY.cream, { roughness: 0.6 }), NB, 'tied-beads');
    kit.root.add(beads);
  }

  // Looked-up tokens on the top sheet.
  const B = 4;
  const balls = instanced(kit, ballGeo(kit, 0.16), clayMat(kit, CLAY.cream, { roughness: 0.6 }), B, 'token-lookups');
  kit.root.add(balls);
  const bx = new Float32Array(B), bz = new Float32Array(B);
  const topA = fan.angle(nS - 1), ca = Math.cos(topA), sa = Math.sin(topA);
  const topSurface = fan.y0 + (nS - 1) * SHEET_GAP + SHEET_T;
  const pick = (s: number) => {
    for (let i = 0; i < B; i++) {
      // Sheet-space point (from the sheet centre), then into the fan's frame.
      const lx = fan.ox + (hash01(s, i) - 0.5) * (W - 0.9), lz = fan.oz + (hash01(s + 11, i) - 0.5) * (D - 0.8);
      bx[i] = fan.px + lx * ca + lz * sa;
      bz[i] = fan.pz - lx * sa + lz * ca;
    }
  };
  let last = -2;
  const p = new Vector3();
  return finishKit(kit, {
    radius: 3.2,
    halo: { radius: Math.max(3.0, (W + 1.6) / 2 + 0.5), y: FLOOR + 0.02, color: theme.slot.embedding },
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 2) : a.stepIndex;
      if (s !== last) {
        last = s;
        pick(s * 977 + 3);
      }
      const rise = a.phase === 'forward' ? a.phaseT : a.phase === 'backward' ? 1 - a.phaseT : 0;
      for (let i = 0; i < B; i++) {
        const r = Math.max(0, Math.min(1, rise * 1.3 - i * 0.1));
        setTRS(balls, i, bx[i], topSurface + 0.16 + r * r * 1.6 * (0.4 + 0.6 * a.activity) + 0.04 * Math.sin(a.t * 3 + i), bz[i]);
      }
      commit(balls);
      if (rod && beads) {
        for (let i = 0; i < NB; i++) {
          rod.getPointAt(wrap01(i / NB + a.flow * 0.08), p);
          setTRS(beads, i, p.x, p.y, p.z);
        }
        commit(beads);
      }
    },
  });
}
