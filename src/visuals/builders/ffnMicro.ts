import { Color, Mesh, TubeGeometry, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { FnCurve } from '../lib/geo';
import { num } from '../lib/params';
import { hash01, pickK } from '../lib/rng';
import { CLAY } from '../theme';
import { CLAY_IDLE, ballGeo, clayMesh, instanceClay, plinth, roundedBoxGeo, wrap01 } from './clay-forms';

type Act = 'silu' | 'gelu' | 'relu';
const ACT: Record<Act, (x: number) => number> = {
  silu: (x) => x / (1 + Math.exp(-x)),
  gelu: (x) => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x))),
  relu: (x) => Math.max(0, x),
};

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
function setBars(r: BarRow, vals: Float32Array, scale: number, dim: (v: number) => boolean = () => false): void {
  for (let i = 0; i < r.n; i++) {
    const v = vals[i] * scale;
    const off = dim(vals[i]);
    const h = off ? 0.08 : Math.max(0.06, Math.abs(v));
    const y = r.y + 0.05 + (v >= 0 || off ? h / 2 : -h / 2 - 0.1);
    setTRS(r.mesh, i, r.x0 + i * r.dx, y, r.z, 0, 0, 0, r.dx * 0.66, h, 0.3);
    setColor(r.mesh, i, off ? _dim : r.color);
  }
  commit(r.mesh, true);
}

/**
 * Gated FFN micro (SwiGLU / GeGLU) or ReLU MLP: x → Up (and Gate) → act(Gate) ⊙ Up → Down, each
 * vector a shelf of clay bars, re-sampled every step. Cream balls ride from Up/Gate to the product
 * (the elementwise ⊙), and the activation curve stands at the side as a clay tube on a little
 * board with a ball riding it. ReLU's clipped negatives sit flat as bone stubs.
 */
export function buildFfnMicro(_params: Params, theme: Theme, ctx: VisualBuildContext, act: Act): VisualHandle {
  const kit = createKit(theme, ctx, `${act}-micro`);
  const gated = act !== 'relu';
  const D = 10, F = 16;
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
  const xv = new Float32Array(D), uv = new Float32Array(F), gv = new Float32Array(F), pv = new Float32Array(F), dv = new Float32Array(D);
  const f = ACT[act];
  const resample = (seed: number) => {
    for (let i = 0; i < D; i++) xv[i] = (hash01(seed, i) - 0.5) * 2;
    for (let i = 0; i < F; i++) {
      uv[i] = (hash01(seed + 7, i) - 0.5) * 2.4;
      gv[i] = (hash01(seed + 13, i) - 0.5) * 4;
      pv[i] = gated ? uv[i] * f(gv[i]) : f(uv[i]);
    }
    for (let i = 0; i < D; i++) {
      let s = 0;
      for (let j = 0; j < F; j++) s += pv[j] * (hash01(i, j) - 0.5);
      dv[i] = s * 0.6;
    }
    setBars(xRow, xv, 0.7);
    setBars(upRow, uv, 0.7, gated ? undefined : (v) => v < 0);
    if (gateRow) setBars(gateRow, gv, 0.35);
    setBars(prodRow, pv, 0.7);
    setBars(downRow, dv, 0.9);
  };
  resample(0);
  // ⊙ tokens: one cream ball per hidden unit rides from the Up/Gate shelf to the product shelf.
  const balls = instanced(kit, ballGeo(kit, 0.09), clayMat(kit, CLAY.cream, { roughness: 0.6 }), F, 'product-balls');
  kit.root.add(balls);
  // Activation plot: the curve as a clay tube on a small standing board.
  const PX = 6.6, PY = 0.4;
  const board = clayMesh(kit, roundedBoxGeo(kit, 2.0, 2.0, 0.16, 0.07), CLAY.boneLight, { roughness: 0.85 }, 'plot-board');
  board.position.set(PX, PY + 0.3, -0.2);
  const standH = PY - 0.7 - TOP;
  const stand = clayMesh(kit, roundedBoxGeo(kit, 0.3, standH, 0.3, 0.08), CLAY.bone, { roughness: 0.85 }, 'plot-stand');
  stand.position.set(PX, TOP + standH / 2, -0.2);
  kit.root.add(board, stand);
  const plotPoint = (x: number, out: { set(x: number, y: number, z: number): unknown }) => out.set(PX + x * 0.2, PY + f(x) * 0.32, 0);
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
  let last = -1;
  return finishKit(kit, {
    radius: 6.5,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 3) : a.stepIndex;
      if (s !== last) {
        last = s;
        resample(s + 1);
      }
      const u = wrap01(a.flow * 0.45);
      for (let i = 0; i < F; i++) {
        const t = wrap01(u + hash01(i, 5) * 0.35);
        const x = upRow.x0 + i * upRow.dx;
        setTRS(balls, i, x, -1.35 + t * 2.5, (gated ? 0 : 0.45) + Math.sin(t * Math.PI) * 0.35);
      }
      commit(balls);
      const x = -4 + 8 * wrap01(a.t * 0.2);
      plotPoint(x, dot.position);
      dot.position.y += 0.1;
    },
  });
}

/**
 * MoE micro: the token × expert routing matrix as a standing pegboard (the top-k cells per token pop
 * forward in gold), cream token balls down the left, and per-expert load as stacked cubes on a
 * shelf above with a navy capacity bar; cubes over capacity turn coral (those tokens are dropped).
 */
export function buildMoeMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'moe-micro');
  const E = Math.max(2, Math.min(Math.round(num(params, 'numExperts', 64, 1, 4096)), 24));
  const K = Math.max(1, Math.min(Math.round(num(params, 'topK', 8, 1, 64)), E));
  const cap = num(params, 'capacityFactor', 1.25, 0.1, 8);
  const T = 12;
  const cw = 8.4 / E, ch = 0.36;
  const x0 = -4.2 + cw / 2, yTop = 1.6;
  const boardH = T * ch + 0.5;
  const board = clayMesh(kit, roundedBoxGeo(kit, 9.6, boardH, 0.3, 0.12), CLAY.boneLight, { roughness: 0.85 }, 'routing-board');
  board.position.set(-0.3, yTop - ((T - 1) * ch) / 2, -0.2);
  const boardTop = board.position.y + boardH / 2;
  kit.root.add(board, plinthAt(kit, -0.3, board.position.y - boardH / 2));
  const cells = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.72 }), T * E, 'routing-matrix');
  kit.root.add(cells);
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
  const counts = new Float32Array(E);
  const scratch = new Int32Array(E), picked = new Int32Array(K);
  let last = -1;
  const route = (seed: number) => {
    counts.fill(0);
    for (let t = 0; t < T; t++)
      for (let e = 0; e < E; e++) {
        setTRS(cells, t * E + e, x0 + e * cw, yTop - t * ch, 0, 0, 0, 0, cw * 0.78, ch * 0.76, 0.14);
        setColor(cells, t * E + e, idle);
      }
    for (let t = 0; t < T; t++) {
      const n = pickK(E, K, seed * 131 + t, scratch, picked);
      for (let i = 0; i < n; i++) {
        const e = picked[i];
        setTRS(cells, t * E + e, x0 + e * cw, yTop - t * ch, 0.14, 0, 0, 0, cw * 0.78, ch * 0.76, 0.3);
        setColor(cells, t * E + e, hot);
        counts[e]++;
      }
    }
    commit(cells, true);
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
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 2) : a.stepIndex * 3 + (a.phase === 'forward' ? Math.min(2, Math.floor(a.phaseT * 3)) : 0);
      if (s !== last) {
        last = s;
        route(s + 2);
      }
      // Tokens nudge towards the board while they are being routed.
      const fwd = a.phase === 'forward' ? 1 : 0.2;
      for (let t = 0; t < T; t++) setTRS(toks, t, -4.75 + 0.12 * fwd * Math.max(0, Math.sin(a.t * 3 - t * 0.5)), yTop - t * ch, 0.05);
      commit(toks);
    },
  });
}

/** Bone plinth under a standing board, top face at `top`. */
function plinthAt(kit: Kit, x: number, top: number): Mesh {
  const m = plinth(kit, 10.2, 0.45, 1.4, top - 0.45, CLAY.bone, 0.16, 'board-plinth');
  m.position.x = x;
  return m;
}
