import { BoxGeometry, CatmullRomCurve3, Color, CylinderGeometry, TubeGeometry, Vector3, type InstancedMesh } from 'three';
import type { Params, Theme, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { bool, clamp, clamp01, num, smoothstep } from '../lib/params';
import { hash01 } from '../lib/rng';
import { CLAY } from '../theme';
import { ballGeo, clayMesh, instanceClay, plinth, puckGeo, roundedBoxGeo, sheetGeo, stepEase, wrap01 } from '../lib/clay';
import { reducedMotion } from '@/ui/motion';

const SHEET_T = 0.12;
const SHEET_GAP = 0.3;
const FAN = 0.13;
/**
 * Standalone (module library): gap from the top sheet of the table up to the LM head's sheets. It
 * clears the looked-up tokens' rise (≤ 1.6 above the fan) under the LM-head plinth.
 */
const STANDALONE_RISE = 2.1;
/** Logit bars after the softmax: heights (above their 0.03 stub) always sum to this, so they renormalise. */
export const LOGIT_TOTAL = 1.15;
/** Softmax sharpness for the sculpture's logit bars (logits in clay units). */
const LOGIT_BETA = 2;

/*
 * Rows of the table. Each sheet is a page of ROWS rows stacked along its depth (the vocabulary
 * direction), ROW_PITCH apart, each row spanning the sheet's width (d_model). The ruling marks the
 * ROWS − 1 boundaries between them; a looked-up token's row is a strip that slides out of its sheet.
 */
/** Rows per sheet and their pitch along the sheet's depth (8 × 0.2 = 1.6 of the 2.2-deep sheet). */
export const ROWS = 8;
const ROW_PITCH = 0.2;
/** Ruling and row strips stop this far in from the sheet's left / right edges (clear of the rounded corners). */
const ROW_INSET = 0.28;
/** Rules: thin bars across the sheet, RULE_PROUD above its top face, RULE_DARK darker (HSL lightness) than the sheet. */
const RULE_W = 0.026, RULE_H = 0.02, RULE_PROUD = 0.01, RULE_DARK = 0.055;
/**
 * Row strip: one row deep (fits between two rules), set into the sheet with its top STRIP_PROUD
 * above the sheet's top face at rest (flush), STRIP_LIGHT lighter than the sheet so it stays quiet.
 */
const STRIP_D = 0.17, STRIP_T = 0.045, STRIP_PROUD = 0.012, STRIP_LIGHT = 0.025;
/** Share of its own length a looked-up strip slides out past the sheet's right edge. */
export const STRIP_PULL = 0.38;
/** First row a lookup can index: the front half of the sheet, where the fan opens up and the strip is in view. */
const LOOKUP_ROW0 = 4;
/** Row j's centre along the sheet's depth, from the sheet's centre (+ toward the fan's open front). */
const rowZ = (j: number) => (j + 0.5 - ROWS / 2) * ROW_PITCH;

/**
 * Gradient arrival on the weights over one step: 0 through forward and loss, rising early in
 * backward (`from` → `to` of phaseT), then consumed by the optimizer over sync.
 */
export function gradTint(phase: TrainingPhase, phaseT: number, from = 0, to = 0.25): number {
  if (phase === 'backward') return smoothstep(from, to, phaseT);
  if (phase === 'sync') return 1 - smoothstep(0.2, 1, phaseT);
  return 0;
}

/** Softmax of `z · beta` into `out` (allocation-free). */
function softmaxInto(z: Float32Array, beta: number, out: Float32Array): void {
  let mx = -Infinity;
  for (let i = 0; i < z.length; i++) mx = Math.max(mx, z[i]);
  let sum = 0;
  for (let i = 0; i < z.length; i++) sum += out[i] = Math.exp(beta * (z[i] - mx));
  for (let i = 0; i < z.length; i++) out[i] /= sum;
}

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

/** Top face of sheet `k` of a fan. */
const sheetTop = (fan: Fan, k: number) => fan.y0 + k * SHEET_GAP + SHEET_T;

/** Places a part lying on sheet `k` at (x, z) in the fan's pin frame (sheet space, origin at the pin), turned with the sheet. */
function onSheet(mesh: InstancedMesh, i: number, fan: Fan, k: number, x: number, y: number, z: number): void {
  const a = fan.angle(k), ca = Math.cos(a), sa = Math.sin(a);
  setTRS(mesh, i, fan.px + x * ca + z * sa, y, fan.pz - x * sa + z * ca, 0, a, 0);
}

/**
 * Row ruling: ROWS − 1 thin bars across each sheet's top face (one instanced set for the fan), so
 * the sheets read as pages of rows. Instance `k·(ROWS − 1) + j − 1` is the rule under row j of
 * sheet k; its colour follows the sheet's (RULE_DARK darker), set each frame by the caller.
 */
function ruleSheets(kit: Kit, fan: Fan, W: number, name: string): InstancedMesh {
  const per = ROWS - 1;
  const rules = instanced(kit, kit.bag.add(new BoxGeometry(W - 2 * ROW_INSET, RULE_H, RULE_W)), instanceClay(kit, { roughness: 0.82 }), fan.n * per, name);
  for (let k = 0; k < fan.n; k++)
    for (let j = 1; j < ROWS; j++) onSheet(rules, k * per + j - 1, fan, k, fan.ox, sheetTop(fan, k) + RULE_PROUD - RULE_H / 2, fan.oz + (j - ROWS / 2) * ROW_PITCH);
  commit(rules);
  kit.root.add(rules);
  return rules;
}

/** Sheet count for a vocabulary: 2 at 1K tokens up to 5 at 1M (∝ log₂ V; 5 keeps the LM-head fan inside the layer-top envelope). */
export function sheetCount(vocab: number): number {
  return clamp(Math.round(2 + (3 * (Math.log2(Math.max(1024, vocab)) - 10)) / 10), 2, 5);
}

/**
 * Embedding & LM head: the vocab × d_model table as a fanned stack of periwinkle sheets on a bone
 * plinth (sheet count grows with log vocab, sheet width with d_model). Each sheet is a page of ROWS
 * rows (faint ruling across its top face), one row per token id, each row spanning the sheet's
 * width (d_model). Each step a few cream token balls index one row each on different sheets
 * (vocabulary chunks): the row is a thin `row-strips` strip set flush into its sheet, the ball
 * resting on its right end. On forward the strip lights cream and slides out past the sheet's right
 * edge (STRIP_PULL of its length) with the ball riding its end; the ball then rises into the model
 * while the strip stays pulled out, like an index card, through the loss. The LM head sits at the top of the layer as the
 * same fan: periwinkle and linked by a clay rod behind the layer with beads riding it when the
 * weights are tied, gold and separate when they are not. A row of logit bars stands in front of the
 * head: the raw logits rise at the end of forward, the loss renormalises them as a softmax (heights
 * sum to LOGIT_TOTAL) with the target picked out in the loss colour, and backward shows the dense
 * gradient |p − y| on every bar.
 *
 * Backward is sparse on the input side: the tokens come back down in the backward colour onto their
 * own strips, which take the gradient first (the strongest tint in the table) and slide back into
 * their sheets, and only those sheets take the gradient tint, while every LM-head sheet takes the
 * dense head gradient. Tied, that dense gradient also runs down the rod (beads reverse and carry the
 * backward colour) and lands on the whole table, the one shared matrix. Sync consumes the tints and
 * leaves the strips flush. Reduced motion: strips out through forward and loss, in from backward on.
 * The ruling is on the table only: the head's rows are all touched every step, so nothing there
 * picks out a single row, and the logit bars already stand in front of it.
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
  const head = sheetFan(kit, nS, W, D, topY + 0.05, tied ? theme.slot.embedding : theme.accent.gold, 'lm-head');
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
  const lh = new Float32Array(L).fill(0.06);
  const logitBase = new Color(theme.accent.violet), lossCol = new Color(theme.phase.loss), backCol = new Color(theme.phase.backward), ltmp = new Color();
  // This step's logits z and their softmax p. The target is usually the model's top guess; every
  // fourth step a distractor outranks it (a high-loss token), so the target is picked out by colour.
  const z = new Float32Array(L), prob = new Float32Array(L);
  let target = 0;
  const pickLogits = (s: number) => {
    target = Math.floor(hash01(s + 5, 7) * L);
    for (let i = 0; i < L; i++) z[i] = 1.6 * hash01(s + 31, i);
    z[target] = 3.0 + 0.4 * hash01(s + 41, 1);
    if (((s % 4) + 4) % 4 === 3) z[(target + 1 + Math.floor(hash01(s + 43, 2) * (L - 1))) % L] = z[target] + 0.5;
    softmaxInto(z, LOGIT_BETA, prob);
  };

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
    beads = instanced(kit, ballGeo(kit, 0.17), instanceClay(kit, { roughness: 0.6 }), NB, 'tied-beads');
    kit.root.add(beads);
  }

  // Looked-up tokens: each indexes one row in the front half of its own sheet (where the fan opens
  // up). The row is a strip set flush into the ruling; the ball rests on its right (leading) end,
  // small enough to sit in the gap under the next sheet.
  const B = 4, RB = 0.08;
  const rules = ruleSheets(kit, fan, W, 'vocab-rules');
  const stripLen = W - 2 * ROW_INSET, pull = STRIP_PULL * stripLen;
  const strips = instanced(kit, sheetGeo(kit, stripLen, STRIP_D, STRIP_T, 0.06), instanceClay(kit, { roughness: 0.66 }), B, 'row-strips');
  const balls = instanced(kit, ballGeo(kit, RB), instanceClay(kit, { roughness: 0.6 }), B, 'token-lookups');
  kit.root.add(strips, balls);
  const sheetOf = new Int32Array(B), rowOf = new Int32Array(B);
  /** Ball rest x on its strip's leading end, and each lookup's row z (both in the fan's pin frame). */
  const lx = fan.ox + stripLen / 2 - RB - 0.05;
  const lzs = new Float32Array(B);
  const farR = Math.hypot(fan.ox + W / 2, fan.oz + D / 2) + 0.3;
  const topSurface = fan.y0 + (nS - 1) * SHEET_GAP + SHEET_T;
  const inBatch = new Uint8Array(nS);
  const nRows = ROWS - LOOKUP_ROW0;
  const taken = (i: number, k: number, j: number) => {
    for (let q = 0; q < i; q++) if (sheetOf[q] === k && rowOf[q] === j) return true;
    return false;
  };
  const pick = (s: number) => {
    inBatch.fill(0);
    for (let i = 0; i < B; i++) {
      const k = Math.min(nS - 1, Math.floor(hash01(s + 23, i) * nS));
      sheetOf[i] = k;
      inBatch[k] = 1;
      // One strip per row: a second token on the same sheet takes the next free row (B ≤ nRows, so one is always free).
      let j = LOOKUP_ROW0 + Math.min(nRows - 1, Math.floor(hash01(s + 11, i) * nRows));
      for (let n = 0; n < nRows && taken(i, k, j); n++) j = LOOKUP_ROW0 + ((j - LOOKUP_ROW0 + 1) % nRows);
      rowOf[i] = j;
      lzs[i] = fan.oz + rowZ(j);
    }
  };
  /** Strip i pulled out by `e` (0 flush … 1 out) along its sheet's width. */
  const layStrip = (i: number, e: number) => {
    const k = sheetOf[i];
    onSheet(strips, i, fan, k, fan.ox + pull * e, sheetTop(fan, k) + STRIP_PROUD - STRIP_T / 2, lzs[i]);
  };
  /** Live colour of each table sheet this frame (the strips and rules are shaded from it). */
  const sheetNow = fan.colors.map((c) => c.clone());
  const paintRules = (k: number, c: Color, tmp: Color) => {
    tmp.copy(c).offsetHSL(0, 0, -RULE_DARK);
    for (let j = 0; j < ROWS - 1; j++) setColor(rules, k * (ROWS - 1) + j, tmp);
  };
  // Per lookup, smoothed: `lit` while its row is out (forward, loss); `rowGrad` the sparse gradient
  // landing on the row as its token comes back (backward), consumed over sync.
  const lit = new Float32Array(B), rowGrad = new Float32Array(B);
  // Per sheet, smoothed: `look` brightens a sheet while its token leaves it (forward); `sparse` is
  // the gradient landing back on a looked-up sheet (backward), consumed over sync. `dense` is the LM
  // head's gradient, which covers every sheet; `tableDense` is that same gradient reaching the table
  // over the tie rod (tied only: one shared matrix).
  const look = new Float32Array(nS), sparse = new Float32Array(nS);
  const tLook = new Float32Array(nS), tSparse = new Float32Array(nS);
  let dense = 0, tableDense = 0, ballGrad = 0;
  const hot = new Color(CLAY.cream), cream = new Color(CLAY.cream), stmp = new Color();
  // Rest pose before the first frame: this step's rows flush in their sheets, balls on their ends.
  pick(3);
  pickLogits(0);
  let last = 0;
  for (let k = 0; k < nS; k++) paintRules(k, fan.colors[k], stmp);
  for (let i = 0; i < B; i++) {
    layStrip(i, 0);
    setColor(strips, i, stmp.copy(fan.colors[sheetOf[i]]).offsetHSL(0, 0, STRIP_LIGHT));
    onSheet(balls, i, fan, sheetOf[i], lx, sheetTop(fan, sheetOf[i]) + STRIP_PROUD + RB, lzs[i]);
    setColor(balls, i, cream);
  }
  commit(rules, true);
  commit(strips, true);
  commit(balls, true);
  const p = new Vector3();
  return finishKit(kit, {
    radius: 3.2,
    halo: { radius: Math.max(3.0, (W + 1.6) / 2 + 0.5), y: FLOOR + 0.02, color: theme.slot.embedding },
    update(a) {
      const reduced = reducedMotion();
      const s = a.stepIndex < 0 ? Math.floor(a.t / 2) : a.stepIndex;
      if (s !== last) {
        last = s;
        pick(s * 977 + 3);
        pickLogits(s);
      }
      const ph = a.phase, t = a.phaseT;
      // Tokens rise on forward, stay up in the model through the loss, come back down on backward.
      // Reduced motion: up through forward and loss, down from backward on (each phase's end pose).
      const rise = ph === 'forward' ? (reduced ? 1 : t) : ph === 'loss' ? 1 : ph === 'backward' ? (reduced ? 0 : 1 - t) : 0;
      const kk = reduced ? 1 : Math.min(1, a.dt * 8);
      tLook.fill(0);
      tSparse.fill(0);
      const litT = ph === 'forward' || ph === 'loss' ? 1 : 0;
      for (let i = 0; i < B; i++) {
        const k = sheetOf[i];
        // r: this token's progress out of the table (0 at rest … 1 up in the model), staggered per token.
        const r = clamp01(rise * 1.3 - i * 0.1);
        // The row strip slides out along the sheet's width over the first 0.3 of r (back in over
        // the last of the return), carrying the ball on its leading end.
        const e = smoothstep(0, 0.3, r);
        layStrip(i, e);
        const ang = fan.angle(k), ca = Math.cos(ang), sa = Math.sin(ang);
        // Off the strip's end, the ball steps out radially until clear of every sheet, then rises above the fan.
        const d1 = Math.hypot(lx + pull, lzs[i]);
        const out = 1 + (Math.max(d1, farR) / d1 - 1) * smoothstep(0.25, 0.45, r);
        const sx = (lx + pull * e) * out, sz = lzs[i] * out;
        const y0 = sheetTop(fan, k) + STRIP_PROUD + RB;
        const up = smoothstep(0.4, 1, r);
        const y = y0 + (topSurface + 0.4 + 1.2 * (0.4 + 0.6 * a.activity) - y0) * up;
        // Bob only once airborne (at rest the ball sits on its strip, just under the next sheet).
        setTRS(balls, i, fan.px + sx * ca + sz * sa, y + (reduced ? 0 : 0.02 * up * Math.sin(a.t * 3 + i)), fan.pz - sx * sa + sz * ca);
        if (ph === 'forward') tLook[k] = Math.max(tLook[k], 1 - r);
        // The sheet takes the sparse gradient as its strip slides back in.
        else if (ph === 'backward') tSparse[k] = Math.max(tSparse[k], 1 - e);
        // The row takes it first, as its token lands back on the strip; the optimizer consumes it over sync.
        const gT = ph === 'backward' ? 1 - smoothstep(0.35, 0.6, r) : ph === 'sync' ? gradTint(ph, t) : 0;
        lit[i] += (litT - lit[i]) * kk;
        rowGrad[i] += (gT - rowGrad[i]) * kk;
      }
      // Sparse input gradient: only the sheets looked up this step, consumed by the optimizer in sync.
      if (ph === 'sync') for (let k = 0; k < nS; k++) tSparse[k] = inBatch[k] ? 1 - smoothstep(0.2, 1, t) : 0;
      dense += (gradTint(ph, t) - dense) * kk;
      tableDense += ((tied ? gradTint(ph, t, 0.25, 0.55) : 0) - tableDense) * kk;
      ballGrad += ((ph === 'backward' ? 1 : 0) - ballGrad) * kk;
      for (let i = 0; i < B; i++) setColor(balls, i, stmp.copy(cream).lerp(backCol, 0.75 * ballGrad));
      commit(balls, true);
      for (let k = 0; k < nS; k++) {
        look[k] += (tLook[k] - look[k]) * kk;
        sparse[k] += (tSparse[k] - sparse[k]) * kk;
        sheetNow[k].copy(fan.colors[k]).lerp(hot, 0.35 * look[k]).lerp(backCol, 0.6 * Math.max(sparse[k], 0.45 * tableDense));
        setColor(fan.sheets, k, sheetNow[k]);
        paintRules(k, sheetNow[k], stmp);
        // Dense output gradient: every LM-head sheet takes it.
        setColor(head.sheets, k, stmp.copy(head.colors[k]).lerp(backCol, 0.5 * dense));
      }
      commit(fan.sheets, true);
      commit(head.sheets, true);
      commit(rules, true);
      // Strips: a shade lighter than their sheet at rest, cream while the row is out, and the
      // strongest backward tint in the table once the gradient lands on the row.
      for (let i = 0; i < B; i++)
        setColor(strips, i, stmp.copy(sheetNow[sheetOf[i]]).offsetHSL(0, 0, STRIP_LIGHT).lerp(hot, 0.85 * lit[i]).lerp(backCol, 0.9 * rowGrad[i]));
      commit(strips, true);
      // Logits: raw z rises at the end of forward; the loss renormalises them as a softmax (heights
      // sum to LOGIT_TOTAL) with the target in the loss colour; backward shows the dense gradient
      // |p − y| on every bar; sync clears them.
      for (let i = 0; i < L; i++) {
        const y = i === target ? 1 : 0;
        let h = 0.06;
        if (ph === 'forward') h = 0.06 + 0.1 * z[i] * (reduced ? 1 : smoothstep(0.55, 1, t));
        else if (ph === 'loss') h = 0.03 + LOGIT_TOTAL * prob[i];
        else if (ph === 'backward') h = 0.03 + LOGIT_TOTAL * Math.abs(prob[i] - y);
        lh[i] += (h - lh[i]) * kk;
        setTRS(logits, i, -W / 2 + ldx * (i + 0.5), topY + lh[i] / 2, lz, 0, 0, 0, ldx * 0.62, lh[i], 0.24);
        ltmp.copy(logitBase);
        if (i === target && ph === 'loss') ltmp.copy(lossCol);
        else if (ph === 'backward') ltmp.copy(i === target ? lossCol : logitBase).lerp(backCol, 0.75 * dense);
        setColor(logits, i, ltmp);
      }
      commit(logits, true);
      if (rod && beads) {
        // Forward the beads ride up to the head; backward the flow reverses and they carry the
        // head's gradient (backward colour) down to the shared table.
        for (let i = 0; i < NB; i++) {
          rod.getPointAt(wrap01(i / NB + a.flow * 0.08), p);
          setTRS(beads, i, p.x, p.y, p.z);
          setColor(beads, i, stmp.copy(cream).lerp(backCol, 0.8 * dense));
        }
        commit(beads, true);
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
 *   V `softmax-bars` above it. The bars are a true softmax (heights sum to a fixed total); the loss
 *   picks out the target token's bar in the loss colour, and backward shows the gradient |p − y|.
 * - Backward is sparse on the input side: only the rows looked up during this step's forward take
 *   the gradient tint, while every lm-table cell takes the dense head gradient. Tied, the head is the
 *   same matrix, so the dense tint lands on the whole embedding table too.
 * - When tied, a clay `tied-bridge` arcs between the two tables with cream beads circulating on it
 *   (carrying the backward colour from head to table on backward).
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
  const per = new Color(theme.slot.embedding), backCol = new Color(theme.phase.backward), tmp = new Color();
  const lift = new Float32Array(V);
  /** Rows looked up during this step's forward (the only rows the input side's gradient reaches). */
  const used = new Uint8Array(V);
  const rowGrad = new Float32Array(V);
  const layEmbed = () => {
    for (let r = 0; r < V; r++)
      for (let c = 0; c < Dv; c++) {
        const i = r * Dv + c;
        setTRS(eCells, i, EX - (Dv * C) / 2 + C * (c + 0.5), rowY(r), -0.05 + 0.08 + 0.3 * lift[r], 0, 0, 0, C * 0.8, C * 0.8, 0.16);
        setColor(eCells, i, tmp.copy(per).offsetHSL(0, 0, (val(r, c) - 0.5) * 0.22 + 0.06 * lift[r]).lerp(backCol, 0.6 * rowGrad[r]));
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
  const paintHead = (g: number) => {
    for (let r = 0; r < Dv; r++)
      for (let c = 0; c < V; c++)
        // Tied: the head is the same table, so its cells repeat the embedding's shading (transposed).
        setColor(lCells, r * V + c, tmp.copy(lmCol).offsetHSL(0, 0, ((tied ? val(c, r) : hash01(c * 53 + 7, r)) - 0.5) * 0.22).lerp(backCol, 0.5 * g));
    commit(lCells, true);
  };
  for (let r = 0; r < Dv; r++)
    for (let c = 0; c < V; c++)
      setTRS(lCells, r * V + c, LX - (V * lc) / 2 + lc * (c + 0.5), TOP + lH - 0.15 - C * (r + 0.5), 0.03, 0, 0, 0, lc * 0.8, C * 0.8, 0.16);
  paintHead(0);
  kit.root.add(lCells);
  const SY = TOP + lH + 0.15;
  const sShelf = clayMesh(kit, roundedBoxGeo(kit, lW + 0.2, 0.1, 0.55, 0.05), CLAY.bone, { roughness: 0.85 }, 'softmax-shelf');
  sShelf.position.set(LX, SY - 0.05, 0);
  kit.root.add(sShelf);
  const probs = instanced(kit, cellGeo, instanceClay(kit, { roughness: 0.72 }), V, 'softmax-bars');
  kit.root.add(probs);
  const ph = new Float32Array(V).fill(0.1);
  const pv = new Float32Array(V);
  const lossCol = new Color(theme.phase.loss), barCol = new Color(theme.accent.violet), dimBar = new Color(theme.accent.violet).lerp(new Color(CLAY.slate), 0.35);
  /** Softmax bars: heights above their stub always sum to this (they renormalise). */
  const P_TOTAL = 2.0;

  let bridge: CatmullRomCurve3 | null = null;
  let bBeads: InstancedMesh | null = null;
  const NB = 6;
  if (tied) {
    const y0 = TOP + Math.max(eH, lH) + 0.2;
    const Pt = (x: number, y: number) => new Vector3(x, y, -0.3);
    bridge = new CatmullRomCurve3([Pt(EX + 0.8, TOP + eH), Pt(EX + 2.2, y0 + 1.0), Pt(0, y0 + 1.5), Pt(LX - 2.2, y0 + 1.0), Pt(LX - 0.8, TOP + lH)], false, 'centripetal');
    kit.root.add(clayMesh(kit, kit.bag.add(new TubeGeometry(bridge, kit.seg(96, 48), 0.07, kit.seg(10, 6), false)), theme.slot.embedding, { roughness: 0.7 }, 'tied-bridge'));
    bBeads = instanced(kit, ballGeo(kit, 0.12), instanceClay(kit, { roughness: 0.6 }), NB, 'tied-bridge-beads');
    kit.root.add(bBeads);
  }
  const p = new Vector3();
  const cream = new Color(CLAY.cream);
  let dense = 0, painted = 0;
  const RM_TOKEN = 3;
  return finishKit(kit, {
    radius: 6.6,
    update(a) {
      const reduced = reducedMotion();
      const phase = a.phase;
      // Token ids hop row to row: the integer part of stepEase picks the token, the eased fraction moves the ball.
      // Reduced motion: the token holds on one row (settled); the rows it would have visited are marked.
      const e = reduced ? RM_TOKEN : stepEase(a.flow * 1.2);
      const k = Math.floor(e), f = e - k;
      const r0 = tokenRow(k), r1 = tokenRow(k + 1);
      const settled = 1 - Math.min(1, f * 4) * (1 - Math.min(1, (1 - f) * 4));
      const yb = rowY(r0) + (rowY(r1) - rowY(r0)) * f;
      setTRS(ids, 0, EX - eW / 2 - 0.3, yb, 0.15);
      setTRS(ids, 1, EX - eW / 2 - 0.3 - 0.35 * f, TOP + 0.13, 0.55);
      setTRS(ids, 2, EX - eW / 2 - 0.3 - 0.35 * (1 + f), TOP + 0.13, 0.55);
      commit(ids);
      const row = f < 0.5 ? r0 : r1;
      if (a.phaseChanged && phase === 'forward') used.fill(0);
      if (phase === 'forward' && settled > 0.5) used[row] = 1;
      if (reduced && phase === 'forward') for (let j = 0; j <= RM_TOKEN; j++) used[tokenRow(j)] = 1;
      const kk = reduced ? 1 : Math.min(1, a.dt * 8);
      dense += (gradTint(phase, a.phaseT) - dense) * kk;
      for (let r = 0; r < V; r++) {
        lift[r] += ((r === row ? settled : 0) - lift[r]) * kk;
        // Sparse: looked-up rows only. Tied, the head's dense gradient lands on the whole table too.
        rowGrad[r] = Math.max(used[r] ? dense : 0, tied ? 0.45 * dense : 0);
      }
      layEmbed();
      if (Math.abs(dense - painted) > 0.01 || (dense < 0.005 && painted > 0)) {
        painted = dense < 0.005 ? 0 : dense;
        paintHead(painted);
      }
      // The indexed row's vector lifts out on the centre shelf.
      const up = 0.15 + 0.25 * settled;
      for (let c = 0; c < Dv; c++) {
        const v = val(row, c);
        const h = 0.15 + v * 0.9;
        setTRS(vec, c, -vW / 2 + (vW / Dv) * (c + 0.5), VY + 0.05 + up * 0.3 + h / 2, 0, 0, 0, 0, (vW / Dv) * 0.62, h, 0.3);
      }
      commit(vec);
      // Softmax over the head's columns: logits from the vector · column, renormalised so the bars
      // always sum to P_TOTAL. Loss picks out the target; backward shows |p − y| on every bar.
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
        const pc = pv[c] / sum;
        const y = c === target ? 1 : 0;
        const h = 0.04 + P_TOTAL * (phase === 'backward' ? Math.abs(pc - y) : pc);
        ph[c] += (h - ph[c]) * kk;
        setTRS(probs, c, LX - (V * lc) / 2 + lc * (c + 0.5), SY + ph[c] / 2, 0, 0, 0, 0, lc * 0.62, ph[c], 0.3);
        if (phase === 'loss') tmp.copy(y ? lossCol : dimBar);
        else if (phase === 'backward') tmp.copy(y ? lossCol : barCol).lerp(backCol, 0.75 * dense);
        else tmp.copy(barCol);
        setColor(probs, c, tmp);
      }
      commit(probs, true);
      if (bridge && bBeads) {
        for (let i = 0; i < NB; i++) {
          bridge.getPointAt(wrap01(i / NB + (reduced ? 0 : a.flow * 0.15)), p);
          setTRS(bBeads, i, p.x, p.y, p.z);
          setColor(bBeads, i, tmp.copy(cream).lerp(backCol, 0.8 * dense));
        }
        commit(bBeads, true);
      }
    },
  });
}
