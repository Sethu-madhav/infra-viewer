import { Color, Mesh, TubeGeometry, Vector3, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { FnCurve } from '../lib/geo';
import { bool, clamp, clamp01, num } from '../lib/params';
import { hash01, pickK } from '../lib/rng';
import { CLAY } from '../theme';
import { reducedMotion } from '@/ui/motion';
import { CLAY_IDLE, ballGeo, clayMesh, instanceClay, plinth, roundedBoxGeo, wrap01 } from '../lib/clay';

import { ACT, type Act } from './ffn';

const SHELF_W = 10.4;

interface BarRow {
  mesh: InstancedMesh;
  n: number;
  x0: number;
  dx: number;
  y: number;
  z: number;
  color: Color;
}

/**
 * One activation vector as clay bars on a bone shelf: positive values stand up from the shelf,
 * negative ones hang below it.
 */
function barRow(kit: Kit, n: number, width: number, y: number, z: number, color: string, name: string): BarRow {
  // Every shelf spans the full bookcase so it meets both posts, whatever the vector length.
  const shelf = clayMesh(kit, roundedBoxGeo(kit, SHELF_W, 0.1, 0.55, 0.05), CLAY.bone, { roughness: 0.85 }, `${name}-shelf`);
  shelf.position.set(0, y, z);
  kit.root.add(shelf);
  const mesh = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.18), instanceClay(kit, { roughness: 0.72 }), n, name);
  kit.root.add(mesh);
  const dx = width / n;
  return { mesh, n, x0: -width / 2 + dx / 2, dx, y, z, color: new Color(color) };
}

const _dim = new Color(CLAY_IDLE);
const _tmp = new Color();
/**
 * How `setBars` draws the channels flagged in `mask`: 0 ignore the mask, 1 a flat bone stub (the
 * value is exactly zero: ReLU), 2 idle-tinted at their true height (a shut gate / GELU's small
 * negative tail: nearly, but not exactly, zero). `fade` (0..1 per bar) lerps the rest toward idle.
 */
function setBars(r: BarRow, vals: Float32Array, scale: number, mask: Uint8Array | null = null, mode: 0 | 1 | 2 = 0, fade: Float32Array | null = null): void {
  for (let i = 0; i < r.n; i++) {
    const v = vals[i] * scale;
    const m = mask !== null && mask[i] === 1 ? mode : 0;
    const flat = m === 1;
    const h = flat ? 0.08 : Math.max(0.06, Math.abs(v));
    const y = r.y + 0.05 + (v >= 0 || flat ? h / 2 : -h / 2 - 0.1);
    setTRS(r.mesh, i, r.x0 + i * r.dx, y, r.z, 0, 0, 0, r.dx * 0.66, h, 0.3);
    setColor(r.mesh, i, m !== 0 ? _dim : fade !== null ? _tmp.copy(r.color).lerp(_dim, fade[i]) : r.color);
  }
  commit(r.mesh, true);
}

/**
 * FFN micro: x → Up (and Gate) → act ⊙ Up → Down, each vector a shelf of clay bars, re-sampled every
 * step from deterministic per-channel pre-activations. The hidden shelves widen with d_ff / d_model.
 * Gated (SwiGLU / GeGLU, Shazeer 2020): Up stands in front and Gate (pre-activation g) behind, and a
 * cream ball per unit rises from each, converging onto its product bar. Half-way up they cross the
 * activation: each ball leaves scaled by |act(g)| / act(2), so channels with g < 0 (SiLU dips to
 * −0.278 at g ≈ −1.28, GELU to −0.17 at g ≈ −0.75) shrink to about zero, and their product bars
 * (Up · act(g), true height) are idle-tinted: the gate is shut. Ungated (plain MLP): one Up shelf
 * whose balls rise into act(Up); ReLU zeroes every non-positive channel (its ball vanishes at the
 * activation and its product sits flat as a bone stub), GELU passes Φ(u) of each value. Backward
 * (balls descending) scales each gradient by the local derivative: dead ReLU channels pass nothing
 * and their Up bars go idle (no gradient reaches those W_up columns), GELU's negative channels a
 * small gradient; gated, the Up gradient is scaled by act(g) and the Gate gradient by u·act′(g).
 * With biases on, thin gold bias bars line the Up and Down shelves. The activation curve stands at
 * the side as a clay tube on a little board with a ball riding it; at high quality every channel's
 * pre-activation sits on the curve as a dot (cream when open / positive, idle when shut / negative).
 */
export function buildFfnMicro(params: Params, theme: Theme, ctx: VisualBuildContext, act: Act, gated: boolean): VisualHandle {
  const kit = createKit(theme, ctx, `${act}-${gated ? 'glu' : 'mlp'}-micro`);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * (gated ? 2.67 : 4), 16, 1e6);
  const D = kit.low ? 8 : 10;
  const F = clamp(Math.round(D * (ffnDim / dModel) * 0.55), 6, kit.low ? 16 : 24);
  const bias = !gated && bool(params, 'bias', true);
  const gateColor = act === 'silu' ? theme.accent.gold : act === 'gelu' ? theme.accent.teal : CLAY.navy;
  const FLOOR = -5.0, TOP = FLOOR + 0.4;
  const base = plinth(kit, 14.2, 0.4, 2.2, FLOOR, CLAY.bone, 0.16, 'micro-plinth');
  base.position.x = 0.6;
  kit.root.add(base);
  const xRow = barRow(kit, D, 6, -3.5, 0, theme.slot.embedding, 'x');
  const upRow = barRow(kit, F, 9, -1.6, gated ? 0.6 : 0, theme.slot.ffn, 'up');
  const gateRow = gated ? barRow(kit, F, 9, -1.6, -0.6, gateColor, 'gate') : null;
  const prodRow = barRow(kit, F, 9, 1.2, 0, theme.accent.gold, 'product');
  const downRow = barRow(kit, D, 6, 3.8, 0, theme.accent.violet, 'down');
  // Two posts make the shelves one bookcase standing on the plinth instead of floating strips.
  const postH = 3.9 - TOP;
  const posts = instanced(kit, roundedBoxGeo(kit, 0.3, postH, 0.3, 0.08), clayMat(kit, CLAY.bone, { roughness: 0.85 }), 2, 'shelf-posts');
  setTRS(posts, 0, -SHELF_W / 2 - 0.15, TOP + postH / 2, 0);
  setTRS(posts, 1, SHELF_W / 2 + 0.15, TOP + postH / 2, 0);
  commit(posts);
  kit.root.add(posts);
  if (bias) {
    // b₁ along the Up shelf and b₂ along the Down shelf: thin gold strips on the shelves' front edge.
    const biasBars = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.3), clayMat(kit, theme.accent.gold, { roughness: 0.7 }), F + D, 'ffn-bias');
    [upRow, downRow].forEach((r, k) => {
      for (let i = 0; i < r.n; i++) {
        const h = 0.04 + 0.12 * hash01(k + 17, i);
        setTRS(biasBars, k * F + i, r.x0 + i * r.dx, r.y + 0.05 + h / 2, r.z + 0.24, 0, 0, 0, r.dx * 0.6, h, 0.06);
      }
    });
    commit(biasBars);
    kit.root.add(biasBars);
  }
  const xv = new Float32Array(D), uv = new Float32Array(F), gv = new Float32Array(F), pv = new Float32Array(F), dv = new Float32Array(D);
  const f = ACT[act];
  const clip = act === 'relu';
  /** act′(x): exact for ReLU (0 / 1), a central difference for SiLU / GELU. */
  const dAct = (x: number) => (clip ? (x > 0 ? 1 : 0) : (f(x + 1e-3) - f(x - 1e-3)) / 2e-3);
  // Largest |act(g)| over the sampled gate range g ∈ [−2, 2] (SiLU 1.76, GELU 1.95): the open gate.
  const ACT_MAX = Math.abs(f(2));
  /** Per channel: 1 when the gate is shut (g < 0) or the pre-activation is negative (ungated). */
  const closed = new Uint8Array(F);
  /** Forward factor a value leaves the activation with (0..1). */
  const pass = new Float32Array(F);
  /** Backward factor on the Up / Gate gradient (0..1), and 1 − Up factor (how dark W_up's column stays). */
  const gUp = new Float32Array(F), gGate = new Float32Array(F), upFade = new Float32Array(F);
  // At high quality every channel's pre-activation is marked on the activation curve.
  const actPts = kit.low ? null : instanced(kit, ballGeo(kit, 0.065), instanceClay(kit, { roughness: 0.6 }), F, 'act-points');
  const PX = 6.6, PY = 0.4;
  const plotPoint = (x: number, out: { set(x: number, y: number, z: number): unknown }) => out.set(PX + x * 0.2, PY + f(x) * 0.32, 0);
  const pt = new Vector3();
  const idleC = new Color(CLAY_IDLE), creamC = new Color(CLAY.cream);
  let upDark = false;
  const resample = (seed: number) => {
    for (let i = 0; i < D; i++) xv[i] = (hash01(seed, i) - 0.5) * 2;
    for (let i = 0; i < F; i++) {
      uv[i] = (hash01(seed + 7, i) - 0.5) * 2.4;
      gv[i] = (hash01(seed + 13, i) - 0.5) * 4;
      if (gated) {
        const ag = f(gv[i]);
        pv[i] = uv[i] * ag;
        closed[i] = gv[i] < 0 ? 1 : 0;
        // ∂(u·act(g))/∂u = act(g) and ∂/∂g = u·act′(g) (|u|·|act′| ≤ 1.2 · 1.1).
        pass[i] = Math.min(1, Math.abs(ag) / ACT_MAX);
        gUp[i] = pass[i];
        gGate[i] = Math.min(1, Math.abs(uv[i] * dAct(gv[i])) / 1.3);
      } else {
        pv[i] = f(uv[i]);
        closed[i] = uv[i] <= 0 ? 1 : 0;
        // ReLU passes 0 or 1; GELU(u) / u = Φ(u), the share of the value that gets through.
        pass[i] = clip ? (uv[i] > 0 ? 1 : 0) : Math.abs(uv[i]) < 1e-6 ? 0.5 : Math.min(1, pv[i] / uv[i]);
        gUp[i] = Math.min(1, Math.abs(dAct(uv[i])));
        gGate[i] = 0;
      }
      upFade[i] = 1 - gUp[i];
    }
    for (let i = 0; i < D; i++) {
      let s = 0;
      for (let j = 0; j < F; j++) s += pv[j] * (hash01(i, j) - 0.5);
      dv[i] = s * 0.6 * Math.sqrt(16 / F);
    }
    setBars(xRow, xv, 0.7);
    setBars(upRow, uv, 0.7, null, 0, upDark ? upFade : null);
    if (gateRow) setBars(gateRow, gv, 0.35);
    // ReLU zeroes every non-positive pre-activation (flat bone stubs); a shut gate or GELU's negative
    // tail leaves a small true value, idle-tinted.
    setBars(prodRow, pv, 0.7, closed, clip && !gated ? 1 : 2);
    setBars(downRow, dv, 0.9);
    if (actPts) {
      for (let i = 0; i < F; i++) {
        plotPoint(gated ? gv[i] : uv[i], pt);
        setTRS(actPts, i, pt.x, pt.y, 0.09);
        setColor(actPts, i, closed[i] ? idleC : creamC);
      }
      commit(actPts, true);
    }
  };
  resample(0);
  // ⊙ tokens: one cream ball per hidden unit (two when gated: one from Up, one from Gate).
  const NB = gated ? 2 * F : F;
  const balls = instanced(kit, ballGeo(kit, 0.09), clayMat(kit, CLAY.cream, { roughness: 0.6 }), NB, 'product-balls');
  kit.root.add(balls);
  // Activation plot: the curve as a clay tube on a small standing board.
  const board = clayMesh(kit, roundedBoxGeo(kit, 2.0, 2.0, 0.16, 0.07), CLAY.boneLight, { roughness: 0.85 }, 'plot-board');
  board.position.set(PX, PY + 0.3, -0.2);
  const standH = PY - 0.7 - TOP;
  const stand = clayMesh(kit, roundedBoxGeo(kit, 0.3, standH, 0.3, 0.08), CLAY.bone, { roughness: 0.85 }, 'plot-stand');
  stand.position.set(PX, TOP + standH / 2, -0.2);
  kit.root.add(board, stand);
  if (actPts) kit.root.add(actPts);
  const plot = new FnCurve((t, out) => {
    plotPoint(-4 + 8 * t, out);
    return out;
  });
  kit.root.add(clayMesh(kit, kit.bag.add(new TubeGeometry(plot, kit.seg(64, 32), 0.05, kit.seg(8, 5), false)), gateColor, { roughness: 0.65 }, 'act-curve'));
  const axis = clayMesh(kit, roundedBoxGeo(kit, 1.7, 0.04, 0.04, 0.015), CLAY.ink, { roughness: 0.8 }, 'act-axis');
  axis.position.set(PX, PY, -0.05);
  kit.root.add(axis);
  const dot = clayMesh(kit, ballGeo(kit, 0.1), CLAY.cream, { roughness: 0.6 }, 'act-ball');
  kit.root.add(dot);
  const Y0 = -1.35, Y1 = prodRow.y;
  let last = -1;
  return finishKit(kit, {
    radius: 6.5,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 3) : a.stepIndex;
      const dark = a.phase === 'backward';
      if (s !== last) {
        last = s;
        upDark = dark;
        resample(s + 1);
      } else if (dark !== upDark) {
        // Backward: W_up columns whose activation passes no gradient stay dark.
        upDark = dark;
        setBars(upRow, uv, 0.7, null, 0, upDark ? upFade : null);
      }
      const down = a.dir < 0;
      // Reduced motion holds the end of the pass: every ball just past the activation (forward) or
      // just below it (backward), sized by what got through.
      const u = reducedMotion() ? (down ? 0.05 : 0.62) : wrap01(a.flow * 0.45);
      for (let i = 0; i < F; i++) {
        const t = wrap01(u + hash01(i, 5) * 0.35);
        const x = upRow.x0 + i * upRow.dx;
        const y = Y0 + t * (Y1 - Y0);
        // Half-way up the balls cross the activation: forward values leave it scaled by `pass`;
        // backward gradients (descending) leave it scaled by the local derivative.
        const k = clamp01((t - 0.48) / 0.14);
        const past = k * k * (3 - 2 * k);
        const sUp = Math.max(0.001, down ? gUp[i] + (1 - gUp[i]) * past : 1 + (pass[i] - 1) * past);
        if (gated) {
          const sGate = Math.max(0.001, down ? gGate[i] + (1 - gGate[i]) * past : sUp);
          // Up (front) and Gate (back) balls converge in z as they rise and meet on the product bar.
          setTRS(balls, i, x, y, 0.6 * (1 - t), 0, 0, 0, sUp);
          setTRS(balls, F + i, x, y, -0.6 * (1 - t), 0, 0, 0, sGate);
        } else setTRS(balls, i, x, y, 0.45 * Math.sin(t * Math.PI) + 0.3 * (1 - t), 0, 0, 0, sUp);
      }
      commit(balls);
      const x = -4 + 8 * wrap01(a.flow * 0.25);
      plotPoint(x, dot.position);
      dot.position.y += 0.1;
    },
  });
}

/**
 * MoE micro: the token × expert routing matrix as a standing pegboard, cream token balls down the
 * left, and per-expert load as stacked cubes on a shelf above with a navy capacity bar. Expert
 * popularity is Zipf-skewed (a few hot experts, a long tail), so with a tight capacity factor the
 * hot experts' stacks cross the bar: those cubes turn coral and so do their matrix cells (the token
 * is dropped). Each token's top-k cells pop forward in gold, deeper for larger gate weights. Shared
 * experts are coral columns on the right, past a gap, where every token's cell pops forward.
 * Load is counted per micro-batch, because capacity C·T·K/E is a per-batch buffer (Switch, Fedus et
 * al. 2021). Backward only reaches the experts a token was kept by: kept cells turn the backward
 * colour, dropped (overflow) cells go slate grey (that token skipped the expert, residual only) and
 * unpicked cells stay idle; the shared columns pop on forward and backward alike.
 * When E is larger than the board (24 columns), top-k scales with it.
 */
export function buildMoeMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'moe-micro');
  const Etrue = Math.max(2, Math.round(num(params, 'numExperts', 64, 1, 4096)));
  const Ktrue = Math.max(1, Math.min(Math.round(num(params, 'topK', 8, 1, 64)), Etrue));
  const E = Math.min(Etrue, 24);
  const K = Etrue > E ? Math.max(1, Math.round((Ktrue * E) / Etrue)) : Math.min(Ktrue, E);
  const S = Math.max(0, Math.min(Math.round(num(params, 'numShared', 1, 0, 16)), 4));
  const cap = num(params, 'capacityFactor', 1.25, 0.1, 8);
  const T = 12;
  const SGAP = S > 0 ? 0.8 : 0;
  const cw = 8.4 / (E + S + SGAP), ch = 0.36;
  const x0 = -4.2 + cw / 2, yTop = 1.6;
  const boardH = T * ch + 0.5;
  const board = clayMesh(kit, roundedBoxGeo(kit, 9.6, boardH, 0.3, 0.12), CLAY.boneLight, { roughness: 0.85 }, 'routing-board');
  board.position.set(-0.3, yTop - ((T - 1) * ch) / 2, -0.2);
  const boardTop = board.position.y + boardH / 2;
  kit.root.add(board, plinthAt(kit, -0.3, board.position.y - boardH / 2));
  const cells = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.72 }), T * E, 'routing-matrix');
  kit.root.add(cells);
  let sharedCols: InstancedMesh | null = null;
  if (S > 0) {
    sharedCols = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.2), clayMat(kit, theme.slot.ffn, { roughness: 0.72 }), T * S, 'shared-columns');
    kit.root.add(sharedCols);
  }
  const sharedX = (j: number) => x0 + (E + SGAP + j) * cw;
  const toks = instanced(kit, ballGeo(kit, 0.13), clayMat(kit, CLAY.cream, { roughness: 0.6 }), T, 'tokens');
  for (let t = 0; t < T; t++) setTRS(toks, t, -4.75, yTop - t * ch, 0.05);
  commit(toks);
  kit.root.add(toks);
  // The load shelf rests on the board's top edge.
  const SHELF = boardTop + 0.12, PITCH = 0.22;
  const shelf = clayMesh(kit, roundedBoxGeo(kit, 9.0, 0.12, 0.7, 0.05), CLAY.bone, { roughness: 0.85 }, 'load-shelf');
  shelf.position.set(0, SHELF - 0.06, 0);
  kit.root.add(shelf);
  const loadCubes = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.72 }), T * K, 'expert-load');
  kit.root.add(loadCubes);
  const capacity = (cap * T * K) / E;
  const capLine = clayMesh(kit, roundedBoxGeo(kit, 8.8, 0.07, 0.07, 0.03), CLAY.navy, { roughness: 0.7 }, 'capacity');
  capLine.position.set(0, Math.min(5.6, SHELF + capacity * PITCH), 0.32);
  kit.root.add(capLine);
  const idle = new Color(CLAY_IDLE), hot = new Color(theme.accent.gold), load = new Color(theme.accent.teal), over = new Color(theme.accent.coral);
  const grad = new Color(theme.phase.backward), skipped = new Color(CLAY.slate);
  /** Per cell: 0 not picked, 1 picked and kept, 2 picked but over capacity (dropped). */
  const state = new Uint8Array(T * E);
  let bwdPaint = false;
  const paintCells = () => {
    for (let i = 0; i < T * E; i++) setColor(cells, i, state[i] === 1 ? (bwdPaint ? grad : hot) : state[i] === 2 ? (bwdPaint ? skipped : over) : idle);
    commit(cells, true);
  };
  // Zipf popularity: expert of rank r has weight 1 / (r + 1); ranks are a fixed shuffle so the hot
  // experts are spread across the board.
  const logW = new Float32Array(E);
  const rankScratch = new Int32Array(E), rank = new Int32Array(E);
  pickK(E, E, 0x51f, rankScratch, rank);
  for (let r = 0; r < E; r++) logW[rank[r]] = -Math.log(r + 1);
  const counts = new Float32Array(E);
  const key = new Float32Array(E), w = new Float32Array(K);
  const picked = new Int32Array(K);
  let last = -1;
  const route = (seed: number) => {
    counts.fill(0);
    state.fill(0);
    for (let t = 0; t < T; t++)
      for (let e = 0; e < E; e++) {
        setTRS(cells, t * E + e, x0 + e * cw, yTop - t * ch, 0, 0, 0, 0, cw * 0.78, ch * 0.76, 0.14);
        setColor(cells, t * E + e, idle);
      }
    for (let t = 0; t < T; t++) {
      // Weighted top-k without replacement (Gumbel race): key = log w + Gumbel noise.
      for (let e = 0; e < E; e++) key[e] = logW[e] - Math.log(-Math.log(Math.min(0.999999, Math.max(1e-6, hash01(seed * 131 + t, e)))));
      let wMax = 0;
      for (let i = 0; i < K; i++) {
        let best = -1;
        for (let e = 0; e < E; e++) if (best < 0 || key[e] > key[best]) best = e;
        picked[i] = best;
        w[i] = Math.exp(key[best] * 0.5);
        wMax = Math.max(wMax, w[i]);
        key[best] = -Infinity;
      }
      for (let i = 0; i < K; i++) {
        const e = picked[i];
        counts[e]++;
        // Gate weight sets how far the cell pops out; overflow past capacity tints it coral (dropped).
        const depth = 0.18 + 0.16 * (w[i] / wMax);
        setTRS(cells, t * E + e, x0 + e * cw, yTop - t * ch, depth / 2 - 0.01, 0, 0, 0, cw * 0.78, ch * 0.76, depth);
        state[t * E + e] = counts[e] > capacity ? 2 : 1;
      }
    }
    paintCells();
    let j = 0;
    const s = Math.min(cw * 0.66, PITCH * 0.86);
    for (let e = 0; e < E; e++)
      for (let c = 0; c < counts[e] && j < T * K; c++, j++) {
        setTRS(loadCubes, j, x0 + e * cw, SHELF + PITCH * (c + 0.5), 0, 0, 0, 0, s, PITCH * 0.86, s);
        setColor(loadCubes, j, c + 1 > capacity ? over : load);
      }
    loadCubes.count = j;
    commit(loadCubes, true);
  };
  route(1);
  const placeShared = (pop: number) => {
    if (!sharedCols) return;
    const d = 0.26 + 0.08 * pop;
    for (let t = 0; t < T; t++)
      for (let j = 0; j < S; j++) setTRS(sharedCols, t * S + j, sharedX(j), yTop - t * ch, d / 2 - 0.01, 0, 0, 0, cw * 0.78, ch * 0.76, d);
    commit(sharedCols);
  };
  placeShared(0);
  return finishKit(kit, {
    radius: 6,
    update(a) {
      // Forward re-routes each third (three micro-batches); loss / backward / sync keep the last one.
      // Reduced motion routes once per step (the last micro-batch) rather than flicking three times.
      const s = a.stepIndex < 0 ? Math.floor(a.t / 2) : a.stepIndex * 3 + (a.phase === 'forward' && !reducedMotion() ? Math.min(2, Math.floor(a.phaseT * 3)) : 2);
      const bwd = a.phase === 'backward';
      if (s !== last) {
        last = s;
        bwdPaint = bwd;
        route(s + 2);
      } else if (bwd !== bwdPaint) {
        bwdPaint = bwd;
        paintCells();
      }
      // Tokens nudge towards the board while they are being routed.
      const fwd = a.phase === 'forward' ? 1 : 0.2;
      const rm = reducedMotion();
      for (let t = 0; t < T; t++) setTRS(toks, t, -4.75 + (rm ? 0 : 0.12 * fwd * Math.max(0, Math.sin(a.t * 3 - t * 0.5))), yTop - t * ch, 0.05);
      commit(toks);
      // Shared experts see every token on the way in and take every token's gradient on the way back.
      const busy = a.phase === 'forward' || bwd ? 1 : 0.2;
      placeShared(rm ? busy * 0.6 : busy * Math.max(0, Math.sin(a.t * 3)));
    },
  });
}

/** Bone plinth under a standing board, top face at `top`. */
function plinthAt(kit: Kit, x: number, top: number): Mesh {
  const m = plinth(kit, 10.2, 0.45, 1.4, top - 0.45, CLAY.bone, 0.16, 'board-plinth');
  m.position.x = x;
  return m;
}
