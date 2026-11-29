import { CatmullRomCurve3, Color, CylinderGeometry, TubeGeometry, Vector3, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { bool, clamp, clamp01, num, smoothstep } from '../lib/params';
import { hash01 } from '../lib/rng';
import { CLAY } from '../theme';
import { ballGeo, clayMesh, instanceClay, plinth, puckGeo, roundedBoxGeo, sheetGeo, stepEase, wrap01 } from '../lib/clay';

const SHEET_T = 0.12;
const SHEET_GAP = 0.3;
const FAN = 0.13;
/**
 * Standalone (module library): gap from the top sheet of the table up to the LM head's sheets. It
 * clears the looked-up tokens' rise (≤ 1.6 above the fan) under the LM-head plinth.
 */
const STANDALONE_RISE = 2.1;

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
  /** Resting colour per sheet. */
  colors: Color[];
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
  const c = new Color(color);
  const colors: Color[] = [];
  for (let i = 0; i < n; i++) {
    const a = angle(i), ca = Math.cos(a), sa = Math.sin(a);
    setTRS(sheets, i, px + ox * ca + oz * sa, y0 + SHEET_T / 2 + i * SHEET_GAP, pz - ox * sa + oz * ca, 0, a, 0);
    // Alternate light / dark so adjacent sheets separate without outlines.
    colors.push(c.clone().offsetHSL(0, 0, i % 2 ? 0.05 : -0.02));
    setColor(sheets, i, colors[i]);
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
  return { sheets, px, pz, ox, oz, n, y0, angle, colors };
}

/** Sheet count for a vocabulary: 2 at 1K tokens up to 5 at 1M (∝ log₂ V; 5 keeps the LM-head fan inside the layer-top envelope). */
export function sheetCount(vocab: number): number {
  return clamp(Math.round(2 + (3 * (Math.log2(Math.max(1024, vocab)) - 10)) / 10), 2, 5);
}

/**
 * Embedding & LM head: the vocab × d_model table as a fanned stack of periwinkle sheets on a bone
 * plinth (sheet count grows with log vocab, sheet width with d_model). Each step a few cream token
 * balls are looked up on different sheets (vocabulary chunks), brightening them, and on forward they
 * slide out past the fan and rise into the model. The LM head sits at the top of the layer as the
 * same fan: periwinkle and linked by a clay rod behind the layer with beads riding it when the
 * weights are tied, gold and separate when they are not. A row of logit bars stands in front of the
 * head: quiet on forward, the target logit spikes in the loss colour while the rest compress, and a
 * gradient pulse runs back down it on backward.
 *
 * Standalone (`ctx.standalone`, the module library) the two halves are one sculpture: the LM head
 * stacks STANDALONE_RISE above the table on a bone riser that continues the swatch-book pin, and the
 * tie rod (when tied) loops tightly up the right side between them. Inside the layer nothing changes.
 */
export function buildEmbedding(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'embedding');
  const vocab = num(params, 'vocabSize', 128000, 256, 1e7);
  const tied = bool(params, 'tied', false);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const nS = sheetCount(vocab);
  const W = 2.6 + 1.4 * Math.min(1, Math.max(0, (Math.log2(dModel) - 9) / 5));
  const D = 2.2;
  const FLOOR = -1.0, PH = 0.35;
  kit.root.add(plinth(kit, W + 1.6, PH, D + 1.0, FLOOR, CLAY.bone, 0.16, 'embedding-plinth'));
  const fan = sheetFan(kit, nS, W, D, FLOOR + PH + 0.12, theme.slot.embedding, 'vocab-sheets');

  // LM head at the top of the layer (standalone: a short riser above the table), on a plinth that
  // runs forward to carry the logit bars.
  const standalone = ctx.standalone === true;
  const tableTop = fan.y0 + (nS - 1) * SHEET_GAP + SHEET_T;
  const topY = standalone ? tableTop + STANDALONE_RISE : ctx.anchors.layerTopY - ctx.anchors.embeddingY - 1.2;
  const headPlinth = plinth(kit, W + 1.0, 0.25, D + 1.4, topY - 0.25, CLAY.bone, 0.12, 'lm-head-plinth');
  headPlinth.position.z = 0.4;
  kit.root.add(headPlinth);
  sheetFan(kit, nS, W, D, topY + 0.05, tied ? theme.slot.embedding : theme.accent.gold, 'lm-head');
  if (standalone) {
    // Riser: the table's pin carried on up in bone clay to a flange under the LM-head plinth (the
    // pins share one axis), so table and head read as one stacked piece.
    const pinX = fan.px + 0.25, pinZ = fan.pz + 0.12;
    const r0 = tableTop + 0.37, r1 = topY - 0.25;
    const riserGeo = kit.bag.add(new CylinderGeometry(0.075, 0.1, r1 - r0, kit.seg(16, 8)));
    const riser = clayMesh(kit, riserGeo, CLAY.bone, { roughness: 0.8 }, 'embedding-riser');
    riser.position.set(pinX, (r0 + r1) / 2, pinZ);
    const flange = clayMesh(kit, puckGeo(kit, 0.24, 0.08), CLAY.bone, { roughness: 0.8 }, 'embedding-riser-flange');
    flange.position.set(pinX, r1 - 0.04, pinZ);
    kit.root.add(riser, flange);
  }
  const L = 12;
  const logits = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.25), instanceClay(kit, { roughness: 0.72 }), L, 'logit-bars');
  kit.root.add(logits);
  const ldx = W / L, lz = 0.4 + (D + 1.4) / 2 - 0.28;
  const lh = new Float32Array(L).fill(0.12);
  const logitBase = new Color(theme.accent.violet), lossCol = new Color(theme.phase.loss), backCol = new Color(theme.phase.backward), ltmp = new Color();

  let rod: CatmullRomCurve3 | null = null;
  let beads: InstancedMesh | null = null;
  const NB = 5;
  if (tied) {
    // The tie runs behind the layer (z = −1.45), clear of the slot labels.
    const xr = W / 2 + 0.5, xo = Math.max(4.8, W / 2 + 1.2), ZR = -1.45;
    const bottomY = FLOOR + PH + 0.3;
    const P = (x: number, y: number, z = ZR) => new Vector3(x, y, z);
    if (standalone) {
      // A tight loop up the right side, just past the sheets' reach, between the two stacked fans.
      const xs = W / 2 + 0.75;
      rod = new CatmullRomCurve3(
        [P(xr - 0.3, bottomY, -0.95), P(xs - 0.2, bottomY + 0.2), P(xs, bottomY + 0.8), P(xs, topY - 0.9), P(xs - 0.2, topY - 0.35), P(xr - 0.3, topY + 0.2, -0.95)],
        false,
        'centripetal',
      );
    } else
      rod = new CatmullRomCurve3(
        [P(xr - 0.3, bottomY, -0.95), P(xo - 0.6, bottomY + 0.3), P(xo, bottomY + 1.8), P(xo, topY - 2), P(xo - 0.6, topY - 0.4), P(xr - 0.3, topY + 0.2, -0.95)],
        false,
        'centripetal',
      );
    kit.root.add(clayMesh(kit, kit.bag.add(new TubeGeometry(rod, kit.seg(160, 80), 0.08, kit.seg(10, 6), false)), theme.slot.embedding, { roughness: 0.7 }, 'tied-rod'));
    beads = instanced(kit, ballGeo(kit, 0.17), clayMat(kit, CLAY.cream, { roughness: 0.6 }), NB, 'tied-beads');
    kit.root.add(beads);
  }

  // Looked-up tokens: each rests near the far corner of its own sheet (where the fan opens up),
  // small enough to sit in the gap under the next sheet.
  const B = 4, RB = 0.08;
  const balls = instanced(kit, ballGeo(kit, RB), clayMat(kit, CLAY.cream, { roughness: 0.6 }), B, 'token-lookups');
  kit.root.add(balls);
  const sheetOf = new Int32Array(B);
  const lx = new Float32Array(B), lzs = new Float32Array(B);
  const farR = Math.hypot(fan.ox + W / 2, fan.oz + D / 2) + 0.3;
  const topSurface = fan.y0 + (nS - 1) * SHEET_GAP + SHEET_T;
  const pick = (s: number) => {
    for (let i = 0; i < B; i++) {
      sheetOf[i] = Math.min(nS - 1, Math.floor(hash01(s + 23, i) * nS));
      lx[i] = fan.ox + W / 2 - 0.45 - hash01(s, i) * 0.5;
      lzs[i] = fan.oz + D / 2 - 0.4 - hash01(s + 11, i) * 0.4;
    }
  };
  const glow = new Float32Array(nS);
  const hot = new Color(CLAY.cream), stmp = new Color();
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
      glow.fill(0);
      for (let i = 0; i < B; i++) {
        const k = sheetOf[i];
        const r = clamp01(rise * 1.3 - i * 0.1);
        const ang = fan.angle(k), ca = Math.cos(ang), sa = Math.sin(ang);
        // Slide out along the sheet's diagonal until clear of every sheet, then rise above the fan.
        const d0 = Math.hypot(lx[i], lzs[i]);
        const out = 1 + (Math.max(d0, farR) / d0 - 1) * smoothstep(0, 0.35, r);
        const sx = lx[i] * out, sz = lzs[i] * out;
        const y0 = fan.y0 + k * SHEET_GAP + SHEET_T + RB;
        const y = y0 + (topSurface + 0.4 + 1.2 * (0.4 + 0.6 * a.activity) - y0) * smoothstep(0.3, 1, r);
        setTRS(balls, i, fan.px + sx * ca + sz * sa, y + 0.02 * Math.sin(a.t * 3 + i), fan.pz - sx * sa + sz * ca);
        glow[k] = Math.max(glow[k], 1 - r);
      }
      commit(balls);
      for (let k = 0; k < nS; k++) setColor(fan.sheets, k, stmp.copy(fan.colors[k]).lerp(hot, 0.35 * glow[k]));
      commit(fan.sheets, true);
      // Logits: the target spikes in the loss phase, a gradient pulse runs back down it on backward.
      const target = Math.floor(hash01(s + 5, 7) * L);
      const kk = Math.min(1, a.dt * 8);
      for (let i = 0; i < L; i++) {
        const quiet = 0.1 + 0.14 * hash01(s + 31, i) * (0.4 + 0.6 * a.activity);
        let h = quiet;
        if (a.phase === 'loss') h = i === target ? 1.0 : 0.06;
        else if (a.phase === 'backward') h = i === target ? 1.0 * (1 - a.phaseT) + 0.1 : 0.06 + 0.06 * a.phaseT;
        lh[i] += (h - lh[i]) * kk;
        setTRS(logits, i, -W / 2 + ldx * (i + 0.5), topY + lh[i] / 2, lz, 0, 0, 0, ldx * 0.62, lh[i], 0.24);
        ltmp.copy(logitBase);
        if (i === target && a.phase === 'loss') ltmp.copy(lossCol);
        else if (i === target && a.phase === 'backward') ltmp.copy(lossCol).lerp(backCol, a.phaseT);
        setColor(logits, i, ltmp);
      }
      commit(logits, true);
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

/**
 * Embedding micro: the lookup and the LM head side by side on one bone plinth.
 * - Left, `embed-table`: V × d periwinkle cells (rows ∝ log₂ vocab, columns ∝ log₂ d_model) on a
 *   standing board. A cream token-id ball hops between rows; the indexed row pulls forward and its
 *   d-vector lifts out as a bar row in the centre.
 * - Right, `lm-table`: d × V cells (periwinkle when tied, gold otherwise) that project the vector into
 *   V `softmax-bars` above it; the target token's bar spikes in the loss colour.
 * - When tied, a clay `tied-bridge` arcs between the two tables with cream beads circulating on it.
 */
export function buildEmbeddingMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'embedding-micro');
  const vocab = num(params, 'vocabSize', 128000, 256, 1e7);
  const tied = bool(params, 'tied', false);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const V = clamp(Math.round(8 + (6 * (Math.log2(Math.max(1024, vocab)) - 10)) / 10), 8, 14);
  const Dv = clamp(Math.round(8 + (4 * (Math.log2(dModel) - 8)) / 6), 8, 12);
  const FLOOR = -4.6, TOP = FLOOR + 0.4;
  kit.root.add(plinth(kit, 14.0, 0.4, 2.6, FLOOR, CLAY.bone, 0.16, 'micro-plinth'));
  const C = 0.3;
  const EX = -4.4, LX = 4.3;
  // Embedding table: V rows (tokens) × Dv columns (channels).
  const eW = Dv * C + 0.3, eH = V * C + 0.3;
  const eBoard = clayMesh(kit, roundedBoxGeo(kit, eW, eH, 0.2, 0.08), CLAY.boneLight, { roughness: 0.85 }, 'embed-board');
  eBoard.position.set(EX, TOP + eH / 2, -0.2);
  kit.root.add(eBoard);
  const cellGeo = roundedBoxGeo(kit, 1, 1, 1, 0.2);
  const eCells = instanced(kit, cellGeo, instanceClay(kit, { roughness: 0.72 }), V * Dv, 'embed-table');
  kit.root.add(eCells);
  const rowY = (r: number) => TOP + eH - 0.15 - C * (r + 0.5);
  const val = (r: number, c: number) => hash01(r * 37 + 11, c);
  const per = new Color(theme.slot.embedding), tmp = new Color();
  const lift = new Float32Array(V);
  const layEmbed = () => {
    for (let r = 0; r < V; r++)
      for (let c = 0; c < Dv; c++) {
        const i = r * Dv + c;
        setTRS(eCells, i, EX - (Dv * C) / 2 + C * (c + 0.5), rowY(r), -0.05 + 0.08 + 0.3 * lift[r], 0, 0, 0, C * 0.8, C * 0.8, 0.16);
        setColor(eCells, i, tmp.copy(per).offsetHSL(0, 0, (val(r, c) - 0.5) * 0.22 + 0.06 * lift[r]));
      }
    commit(eCells, true);
  };
  layEmbed();
  // Token-id balls: the active one hops between rows beside the table, two more wait on the plinth.
  const ids = instanced(kit, ballGeo(kit, 0.13), clayMat(kit, CLAY.cream, { roughness: 0.6 }), 3, 'token-ids');
  kit.root.add(ids);
  const tokenRow = (k: number) => Math.floor(hash01(k + 101, 3) * V) % V;

  // Extracted d-vector in the centre.
  const VY = -1.2, vW = 2.8;
  const vShelf = clayMesh(kit, roundedBoxGeo(kit, vW + 0.4, 0.1, 0.55, 0.05), CLAY.bone, { roughness: 0.85 }, 'embed-vector-shelf');
  vShelf.position.set(0, VY, 0);
  const vPostH = VY - TOP;
  const vPost = clayMesh(kit, roundedBoxGeo(kit, 0.3, vPostH, 0.3, 0.08), CLAY.bone, { roughness: 0.85 }, 'embed-vector-post');
  vPost.position.set(0, TOP + vPostH / 2, -0.1);
  kit.root.add(vShelf, vPost);
  const vec = instanced(kit, cellGeo, clayMat(kit, theme.slot.embedding, { roughness: 0.72 }), Dv, 'embed-vector');
  kit.root.add(vec);

  // LM head: Dv rows × V columns, then softmax bars on a shelf above it.
  const lW = V * 0.26 + 0.3, lH = Dv * C + 0.3, lc = 0.26;
  const lBoard = clayMesh(kit, roundedBoxGeo(kit, lW, lH, 0.2, 0.08), CLAY.boneLight, { roughness: 0.85 }, 'lm-board');
  lBoard.position.set(LX, TOP + lH / 2, -0.2);
  kit.root.add(lBoard);
  const lCells = instanced(kit, cellGeo, instanceClay(kit, { roughness: 0.72 }), Dv * V, 'lm-table');
  const lmCol = new Color(tied ? theme.slot.embedding : theme.accent.gold);
  for (let r = 0; r < Dv; r++)
    for (let c = 0; c < V; c++) {
      const i = r * V + c;
      setTRS(lCells, i, LX - (V * lc) / 2 + lc * (c + 0.5), TOP + lH - 0.15 - C * (r + 0.5), 0.03, 0, 0, 0, lc * 0.8, C * 0.8, 0.16);
      // Tied: the head is the same table, so its cells repeat the embedding's shading (transposed).
      setColor(lCells, i, tmp.copy(lmCol).offsetHSL(0, 0, ((tied ? val(c, r) : hash01(c * 53 + 7, r)) - 0.5) * 0.22));
    }
  commit(lCells, true);
  kit.root.add(lCells);
  const SY = TOP + lH + 0.15;
  const sShelf = clayMesh(kit, roundedBoxGeo(kit, lW + 0.2, 0.1, 0.55, 0.05), CLAY.bone, { roughness: 0.85 }, 'softmax-shelf');
  sShelf.position.set(LX, SY - 0.05, 0);
  kit.root.add(sShelf);
  const probs = instanced(kit, cellGeo, instanceClay(kit, { roughness: 0.72 }), V, 'softmax-bars');
  kit.root.add(probs);
  const ph = new Float32Array(V).fill(0.1);
  const pv = new Float32Array(V);
  const lossCol = new Color(theme.phase.loss), barCol = new Color(theme.accent.violet);

  let bridge: CatmullRomCurve3 | null = null;
  let bBeads: InstancedMesh | null = null;
  const NB = 6;
  if (tied) {
    const y0 = TOP + Math.max(eH, lH) + 0.2;
    const Pt = (x: number, y: number) => new Vector3(x, y, -0.3);
    bridge = new CatmullRomCurve3([Pt(EX + 0.8, TOP + eH), Pt(EX + 2.2, y0 + 1.0), Pt(0, y0 + 1.5), Pt(LX - 2.2, y0 + 1.0), Pt(LX - 0.8, TOP + lH)], false, 'centripetal');
    kit.root.add(clayMesh(kit, kit.bag.add(new TubeGeometry(bridge, kit.seg(96, 48), 0.07, kit.seg(10, 6), false)), theme.slot.embedding, { roughness: 0.7 }, 'tied-bridge'));
    bBeads = instanced(kit, ballGeo(kit, 0.12), clayMat(kit, CLAY.cream, { roughness: 0.6 }), NB, 'tied-bridge-beads');
    kit.root.add(bBeads);
  }
  const p = new Vector3();
  return finishKit(kit, {
    radius: 6.6,
    update(a) {
      // Token ids hop row to row: the integer part of stepEase picks the token, the eased fraction moves the ball.
      const e = stepEase(a.flow * 1.2);
      const k = Math.floor(e), f = e - k;
      const r0 = tokenRow(k), r1 = tokenRow(k + 1);
      const settled = 1 - Math.min(1, f * 4) * (1 - Math.min(1, (1 - f) * 4));
      const yb = rowY(r0) + (rowY(r1) - rowY(r0)) * f;
      setTRS(ids, 0, EX - eW / 2 - 0.3, yb, 0.15);
      setTRS(ids, 1, EX - eW / 2 - 0.3 - 0.35 * f, TOP + 0.13, 0.55);
      setTRS(ids, 2, EX - eW / 2 - 0.3 - 0.35 * (1 + f), TOP + 0.13, 0.55);
      commit(ids);
      const row = f < 0.5 ? r0 : r1;
      const kk = Math.min(1, a.dt * 8);
      for (let r = 0; r < V; r++) lift[r] += ((r === row ? settled : 0) - lift[r]) * kk;
      layEmbed();
      // The indexed row's vector lifts out on the centre shelf.
      const up = 0.15 + 0.25 * settled;
      for (let c = 0; c < Dv; c++) {
        const v = val(row, c);
        const h = 0.15 + v * 0.9;
        setTRS(vec, c, -vW / 2 + (vW / Dv) * (c + 0.5), VY + 0.05 + up * 0.3 + h / 2, 0, 0, 0, 0, (vW / Dv) * 0.62, h, 0.3);
      }
      commit(vec);
      // Softmax over the head's columns: logits from the vector · column, the target spiking at loss.
      const target = tokenRow(k + 1);
      let mx = -Infinity;
      for (let c = 0; c < V; c++) {
        let z = 0;
        for (let r = 0; r < Dv; r++) z += (val(row, r) - 0.5) * ((tied ? val(c, r) : hash01(c * 53 + 7, r)) - 0.5);
        pv[c] = z * 4 + (c === target ? 1.2 : 0);
        mx = Math.max(mx, pv[c]);
      }
      let sum = 0;
      for (let c = 0; c < V; c++) sum += (pv[c] = Math.exp(pv[c] - mx));
      for (let c = 0; c < V; c++) {
        const spike = a.phase === 'loss' && c === target;
        const h = spike ? 1.5 : 0.08 + 1.1 * (pv[c] / sum);
        ph[c] += (h - ph[c]) * kk;
        setTRS(probs, c, LX - (V * lc) / 2 + lc * (c + 0.5), SY + ph[c] / 2, 0, 0, 0, 0, lc * 0.62, ph[c], 0.3);
        setColor(probs, c, c === target ? lossCol : barCol);
      }
      commit(probs, true);
      if (bridge && bBeads) {
        for (let i = 0; i < NB; i++) {
          bridge.getPointAt(wrap01(i / NB + a.flow * 0.15), p);
          setTRS(bBeads, i, p.x, p.y, p.z);
        }
        commit(bBeads);
      }
    },
  });
}
