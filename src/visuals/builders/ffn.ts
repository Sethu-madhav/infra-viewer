import { Color, TorusGeometry, TubeGeometry, Vector3, type InstancedMesh, type Mesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { clayMat } from '../lib/materials';
import { FnCurve } from '../lib/geo';
import { bool, clamp, clamp01, num, str } from '../lib/params';
import { hash01, pickK } from '../lib/rng';
import { reducedMotion } from '@/ui/motion';
import { CLAY } from '../theme';
import {
  CLAY_IDLE,
  ballGeo,
  beanGeo,
  gaussBump,
  clayMesh,
  instanceClay,
  phaseClay,
  plinth,
  puckGeo,
  roundedBoxGeo,
  wrap01,
} from '../lib/clay';

/** Bottom of every FFN diorama (the selection ring sits here). */
const FLOOR_Y = -2.5;
const PLINTH_H = 0.42;
const PLINTH_TOP = FLOOR_Y + PLINTH_H;

/** Activation functions, shared with the micro view. */
export const ACT = {
  silu: (x: number) => x / (1 + Math.exp(-x)),
  gelu: (x: number) => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x))),
  relu: (x: number) => Math.max(0, x),
} as const;
export type Act = keyof typeof ACT;

/** Expansion d_ff / d_model as a slab count: two slabs per d_model of width, 2–10 slabs. */
export function slabCount(ffnDim: number, dModel: number): number {
  return Math.max(2, Math.min(10, Math.round((2 * ffnDim) / dModel)));
}

interface SlabStack {
  slabs: InstancedMesh;
  n: number;
  /** y of the top face of the top slab at rest. */
  top: number;
  /** Re-lays the stack with the phase band at `w` (0..1 up the stack); returns the accumulated lift. */
  update(w: number, activity: number, tint: Color | null): number;
}

/**
 * A stack of chunky clay slabs, one per half d_model of hidden width. A phase-coloured band travels
 * through it (up on forward, down on backward, because `w` follows `flow`) and the slabs above it
 * lift a touch, like an accordion opening.
 */
function slabStack(kit: Kit, n: number, color: string, o: { x: number; y0: number; W: number; D: number; name: string }): SlabStack {
  const H = 0.26, PITCH = 0.31;
  const slabs = instanced(kit, roundedBoxGeo(kit, o.W, H, o.D, 0.11), instanceClay(kit, { roughness: 0.75 }), n, o.name);
  const base = new Color(color);
  const tmp = new Color();
  const place = (w: number, activity: number, tint: Color | null) => {
    let lift = 0;
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n;
      // Shortest distance on the loop so the band wraps cleanly from top back to bottom.
      const d = Math.min(Math.abs(t - w), 1 - Math.abs(t - w));
      const b = tint ? gaussBump(d, 60) * (0.3 + 0.7 * activity) : 0;
      lift += b * 0.07;
      setTRS(slabs, i, o.x, o.y0 + PITCH * (i + 0.5) + lift, 0);
      tmp.copy(base);
      if (tint) tmp.lerp(tint, b * 0.75);
      setColor(slabs, i, tmp);
    }
    commit(slabs, true);
    return lift;
  };
  place(0, 0, null);
  kit.root.add(slabs);
  return { slabs, n, top: o.y0 + PITCH * n - (PITCH - H) / 2, update: place };
}

interface ActPlot {
  /** Moves the cream ball along the curve: `u` 0..1 sweeps x across the plotted domain. */
  ride(u: number): void;
}

/**
 * Plotted activation domain. Wide on the negative side so SiLU's long shallow dip (still −0.07 at
 * x = −4) reads against GELU's quick return to zero (−0.0001 there); the positive branch stops at 3.
 */
export const PLOT_X0 = -6;
export const PLOT_X1 = 3;
/** Plaque width (fits on one gated tower's face, TW = 1.5) and the curve's tube radius. */
const PLAQUE_W = 1.4;
const CURVE_R = 0.05;
/** Down projection slab: W_down maps d_ff back to d_model, so it is the narrowest slab on the FFN. */
const DOWN_H = 0.26, DOWN_D = 1.3;
/** Width of the W_down slab: ∝ d_model / d_ff against a 3.0-wide hidden stack, clamped to stay visible. */
export function downWidth(dModel: number, ffnDim: number): number {
  return clamp((3.0 * dModel) / Math.max(1, ffnDim), 0.45, 0.95);
}

/** Where a plaque hangs: centred on a tower's front face (`faceZ`), as tall as the tower allows. */
function plaqueOn(x: number, faceZ: number, y0: number, top: number): { x: number; z: number; yMid: number; h: number } {
  const h = clamp(top - y0 - 0.16, 0.8, 1.2);
  return { x, z: faceZ, h, yMid: Math.max(y0 + 0.08 + h / 2, (y0 + top) / 2) };
}

/**
 * The activation plaque every dense FFN shares: a bone board on a tower's front face carrying the
 * true activation curve as a raised clay tube over x ∈ [PLOT_X0, PLOT_X1], an ink zero axis with a
 * tick at x = 0, and a cream token riding the curve.
 */
function actPlot(kit: Kit, act: Act, color: string, at: { x: number; z: number; yMid: number; h: number }, name: string): ActPlot {
  const f = ACT[act];
  const W = PLAQUE_W, H = at.h, BD = 0.12;
  const yb = at.yMid - H / 2;
  // Room under the axis for SiLU's −0.28 dip; the top margin holds f(3) ≈ 3.
  const base = yb + 0.2;
  const SX = (W - 0.16) / (PLOT_X1 - PLOT_X0), SY = (H - 0.3) / PLOT_X1;
  const board = clayMesh(kit, roundedBoxGeo(kit, W, H, BD, 0.05), CLAY.boneLight, { roughness: 0.85 }, 'act-board');
  board.position.set(at.x, at.yMid, at.z + BD / 2 + 0.01);
  kit.root.add(board);
  const zc = at.z + BD + 0.02;
  const px = (x: number) => at.x + (x - (PLOT_X0 + PLOT_X1) / 2) * SX;
  const curve = new FnCurve((t, out) => {
    const x = PLOT_X0 + (PLOT_X1 - PLOT_X0) * t;
    return out.set(px(x), base + f(x) * SY, zc);
  });
  kit.root.add(clayMesh(kit, kit.bag.add(new TubeGeometry(curve, kit.seg(96, 48), CURVE_R, kit.seg(8, 5), false)), color, { roughness: 0.65 }, name));
  const axis = clayMesh(kit, roundedBoxGeo(kit, W - 0.1, 0.024, 0.03, 0.01), CLAY.ink, { roughness: 0.8 }, 'act-axis');
  axis.position.set(at.x, base, zc - 0.02);
  const tick = clayMesh(kit, roundedBoxGeo(kit, 0.024, 0.14, 0.03, 0.01), CLAY.ink, { roughness: 0.8 }, 'act-axis-zero');
  tick.position.set(px(0), base, zc - 0.02);
  kit.root.add(axis, tick);
  const rb = 0.075;
  const ball = clayMesh(kit, ballGeo(kit, rb), CLAY.cream, { roughness: 0.6 }, 'token');
  kit.root.add(ball);
  const ride = (u: number) => {
    const x = PLOT_X0 + (PLOT_X1 - PLOT_X0) * u;
    ball.position.set(px(x), base + f(x) * SY + CURVE_R + rb * 0.85, zc + 0.02);
  };
  ride(0);
  return { ride };
}

/** The narrow W_down slab (d_ff → d_model) that ends every dense FFN. */
function downSlab(kit: Kit, color: string, dModel: number, ffnDim: number): Mesh {
  const m = clayMesh(kit, roundedBoxGeo(kit, downWidth(dModel, ffnDim), DOWN_H, DOWN_D, 0.1), color, { roughness: 0.72 }, 'w-down');
  kit.root.add(m);
  return m;
}

/** Ping-pong 0..1..0 from a flow value (the token rides back and forth along the curve). */
const pingPong = (x: number) => 0.5 - 0.5 * Math.cos(wrap01(x) * Math.PI * 2);

/**
 * Dense gated FFN (SwiGLU / GeGLU): twin towers on one bone plinth, `w-up` (coral) on the left and
 * `w-gate` on the right (gold for SwiGLU, teal for GeGLU), each with one slab per half d_model of
 * hidden width, joined across the top by the rounded violet ⊙ cap `gate-product` (the elementwise
 * product of both branches), with the narrow coral `w-down` slab on top (width ∝ d_model / d_ff: the
 * projection back down to d_model). Twin phase waves run up both towers in parallel (down on
 * backward) and the cap pinches as each wave reaches it. The true activation (SiLU with its long
 * shallow dip, or GELU returning to zero quickly) is plotted on a plaque on the gate tower's face,
 * since it acts on the gate branch only, with a cream token riding it.
 */
export function buildGatedFfn(params: Params, theme: Theme, ctx: VisualBuildContext, variant: 'swiglu' | 'geglu'): VisualHandle {
  const kit = createKit(theme, ctx, variant);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * 2.67, 16, 1e6);
  const n = slabCount(ffnDim, dModel);
  const gateColor = variant === 'swiglu' ? theme.accent.gold : theme.accent.teal;
  kit.root.add(plinth(kit, 5.0, PLINTH_H, 3.8, FLOOR_Y, CLAY.bone, 0.18, 'ffn-plinth'));
  const TX = 0.95, TW = 1.5, TD = 2.0;
  const up = slabStack(kit, n, theme.slot.ffn, { x: -TX, y0: PLINTH_TOP, W: TW, D: TD, name: 'w-up' });
  const gate = slabStack(kit, n, gateColor, { x: TX, y0: PLINTH_TOP, W: TW, D: TD, name: 'w-gate' });
  // The ⊙ cap: a rounded violet bridge joining both branches with a cream ⊙ inlaid on its front.
  const CH = 0.42;
  const prod = clayMesh(kit, roundedBoxGeo(kit, 2 * TX + TW + 0.2, CH, TD + 0.1, 0.17), theme.accent.violet, { roughness: 0.7 }, 'gate-product');
  const odot = clayMesh(kit, kit.bag.add(new TorusGeometry(0.16, 0.045, kit.seg(10, 6), kit.seg(28, 14))), CLAY.cream, { roughness: 0.6 }, 'gate-product-odot');
  const dot = clayMesh(kit, ballGeo(kit, 0.055), CLAY.cream, { roughness: 0.6 }, 'gate-product-dot');
  odot.position.set(0, 0, (TD + 0.1) / 2 + 0.01);
  dot.position.set(0, 0, (TD + 0.1) / 2 + 0.02);
  prod.add(odot, dot);
  prod.position.set(0, up.top + 0.04 + CH / 2, 0);
  kit.root.add(prod);
  const down = downSlab(kit, theme.slot.ffn, dModel, ffnDim);
  const plot = actPlot(kit, variant === 'swiglu' ? 'silu' : 'gelu', gateColor, plaqueOn(TX, TD / 2, PLINTH_TOP, gate.top), 'act-curve');
  const tint = new Color();
  const place = (lift: number, pulse: number) => {
    prod.scale.set(1 + 0.04 * pulse, 1 - 0.18 * pulse, 1 + 0.03 * pulse);
    const capTop = up.top + lift + 0.04 + CH * (1 - 0.18 * pulse);
    prod.position.y = capTop - (CH / 2) * (1 - 0.18 * pulse);
    down.position.set(0, capTop + 0.04 + DOWN_H / 2, 0);
  };
  place(0, 0);
  return finishKit(kit, {
    radius: 3.0,
    halo: { radius: 2.9, y: FLOOR_Y + 0.02, color: gateColor },
    update(a) {
      const w = wrap01(a.flow * 0.35);
      const c = phaseClay(a, tint);
      const lift = Math.max(up.update(w, a.activity, c), gate.update(w, a.activity, c));
      // The cap pinches as the twin waves reach the top of the towers.
      place(lift, gaussBump(Math.min(1 - w, w), 40) * (0.3 + 0.7 * a.activity));
      plot.ride(pingPong(a.flow * 0.3));
    },
  });
}

/**
 * Plain MLP (ReLU or GELU): one wide central coral stack (slab count = expansion, default 4×) with
 * no gate, ending in the narrow `w-down` slab (d_ff → d_model). The activation sits on the same
 * plaque the gated FFNs use, on the stack's front face: ReLU in navy, GELU in teal, with a cream
 * token riding the curve. With biases on, a gold collar sits under the stack.
 */
export function buildReluMlp(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'relu-mlp');
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * 4, 16, 1e6);
  const act = str(params, 'activation', 'relu') === 'gelu' ? 'gelu' : 'relu';
  const bias = bool(params, 'bias', true);
  kit.root.add(plinth(kit, 5.0, PLINTH_H, 3.8, FLOOR_Y, CLAY.bone, 0.18, 'ffn-plinth'));
  let y0 = PLINTH_TOP;
  if (bias) {
    const collar = clayMesh(kit, roundedBoxGeo(kit, 3.4, 0.14, 2.8, 0.06), theme.accent.gold, { roughness: 0.7 }, 'ffn-bias');
    collar.position.set(0, y0 + 0.07, 0);
    kit.root.add(collar);
    y0 += 0.14;
  }
  const SD = 2.4;
  const stack = slabStack(kit, slabCount(ffnDim, dModel), theme.slot.ffn, { x: 0, y0, W: 3.0, D: SD, name: 'ffn-width-slabs' });
  const down = downSlab(kit, theme.slot.ffn, dModel, ffnDim);
  down.position.set(0, stack.top + 0.05 + DOWN_H / 2, 0);
  const plot = actPlot(kit, act, act === 'relu' ? CLAY.navy : theme.accent.teal, plaqueOn(0, SD / 2, y0, stack.top), 'act-curve');
  const tint = new Color();
  return finishKit(kit, {
    radius: 2.9,
    halo: { radius: 2.9, y: FLOOR_Y + 0.02, color: theme.slot.ffn },
    update(a) {
      const lift = stack.update(wrap01(a.flow * 0.35), a.activity, phaseClay(a, tint));
      down.position.y = stack.top + lift + 0.05 + DOWN_H / 2;
      plot.ride(pingPong(a.flow * 0.35));
    },
  });
}

/** Point on the quadratic Bézier a → c → b at t. */
function bezier(out: Vector3, a: Vector3, c: Vector3, b: Vector3, t: number): Vector3 {
  const s = 1 - t;
  return out.set(s * s * a.x + 2 * s * t * c.x + t * t * b.x, s * s * a.y + 2 * s * t * c.y + t * t * b.y, s * s * a.z + 2 * s * t * c.z + t * t * b.z);
}

/**
 * MoE: a terraced bone tray of experts as beans (bean size ∝ √expert width). Routed experts are idle
 * bone beans; the top-k picked for the current micro-batch lift, stretch and turn gold, re-picked
 * each forward third. The router is skewed (expert popularity ∝ 1 / rank^0.6, a weighted top-k
 * without replacement) as a router is before load balancing. In each third, K cream dispatch beads
 * arc from the navy router to the picked experts, then from those experts into the gold combine
 * puck (reversed on backward). Backward and sync light only the experts this step's tokens picked,
 * in the phase colour: unpicked experts take no gradient. Each bean stands for E / beans experts
 * when E is larger than the tray (64 beans, 32 at low quality), and top-k scales with it.
 * With expert parallelism the tray splits into EP islands (ranks): each token starts from a home
 * rank (a navy chip on the ledge in front of its island), and the beads that leave for another
 * island turn cobalt, the all-to-all dispatch and combine across ranks. With node-limited routing
 * the islands are nodes and a token's picks stay inside `nodeLimit` of them (DeepSeek-V3).
 * At high quality a thin load meter stands in front of every bean: picks per micro-batch accumulated
 * over the recent steps (an EMA), relative to the balanced share K / E, with a navy tick at the
 * capacity factor; meters past the tick turn coral (that expert would drop tokens).
 * Shared experts are coral beans in one or two rows on the front ledge that pulse on every forward
 * and backward (they see, and take the gradient of, every token); a small coral stack front-left
 * counts the leading dense layers.
 */
export function buildMoe(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'moe');
  const Etrue = Math.max(1, Math.round(num(params, 'numExperts', 64, 1, 4096)));
  const Ktrue = Math.max(1, Math.min(Math.round(num(params, 'topK', 8, 1, 64)), Etrue));
  const E = Math.min(Etrue, kit.low ? 32 : 64);
  const K = Etrue > E ? Math.max(1, Math.round((Ktrue * E) / Etrue)) : Ktrue;
  const S = Math.max(0, Math.min(Math.round(num(params, 'numShared', 1, 0, 16)), 8));
  const fs = clamp(Math.sqrt(num(params, 'expertDim', 1408, 64, 65536) / 1408), 0.72, 1.32);
  const denseLayers = Math.max(0, Math.round(num(params, 'denseLayers', 1, 0, 64)));
  const nodeLimit = Math.max(0, Math.round(num(params, 'nodeLimit', 0, 0, 64)));
  const ep = Math.max(1, Math.round(ctx.sim?.context.parallel?.ep ?? num(ctx.config.slots.parallelism?.params, 'ep', 1, 1, 4096)));
  const capFactor = num(params, 'capacityFactor', 1.25, 0.1, 8);

  const PW = 5.8, PD = 3.8;
  kit.root.add(plinth(kit, PW, 0.5, PD, FLOOR_Y, CLAY.bone, 0.2, 'moe-plinth'));
  const y0 = FLOOR_Y + 0.5;
  // Terraces: rows step up towards the back so every row stays visible from a low camera.
  const rows = Math.max(1, Math.min(4, Math.round(Math.sqrt(E / 4))));
  const cols = Math.ceil(E / rows);
  const TW = 5.3, zFront = 0.35, zBack = -1.7;
  const rowD = (zFront - zBack) / rows;
  const STEP = 0.24;
  const terraceH = (r: number) => 0.18 + r * STEP;
  const terraces = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), instanceClay(kit, { roughness: 0.85 }), rows, 'terraces');
  for (let r = 0; r < rows; r++) {
    const h = terraceH(r);
    setTRS(terraces, r, 0, y0 + h / 2, zFront - (r + 0.5) * rowD, 0, 0, 0, TW, h, rowD * 0.98);
    setColor(terraces, r, CLAY.boneLight);
  }
  commit(terraces, true);
  kit.root.add(terraces);

  // Islands: EP ranks (or nodes for node-limited routing) as vertical strips of columns with gaps.
  const G = ep > 1 || nodeLimit > 0 ? Math.max(1, Math.min(8, cols, ep > 1 ? ep : nodeLimit * 2)) : 1;
  const GAP = G > 1 ? 0.2 : 0;
  const pitch = Math.min(0.62, (TW - 0.2 - (G - 1) * GAP) / cols);
  const br = Math.min(0.2, pitch * 0.34, rowD * 0.3) * fs;
  const bh = br * 2.6;
  const pods = instanced(kit, beanGeo(kit, br, bh), instanceClay(kit, { roughness: 0.7 }), E, 'expert-pods');
  const px = new Float32Array(E), py = new Float32Array(E), pz = new Float32Array(E);
  const island = new Int32Array(E);
  const colIsland = (c: number) => Math.min(G - 1, Math.floor((c * G) / cols));
  for (let i = 0; i < E; i++) {
    const r = Math.floor(i / cols), c = i % cols;
    island[i] = colIsland(c);
    px[i] = (c - (cols - 1) / 2) * pitch + (island[i] - (G - 1) / 2) * GAP;
    py[i] = y0 + terraceH(r);
    pz[i] = zFront - (r + 0.5) * rowD;
    setTRS(pods, i, px[i], py[i], pz[i]);
  }
  commit(pods);
  kit.root.add(pods);
  const islandX = new Float32Array(G);
  if (G > 1) {
    // A darker bone tile under each island strip on every terrace.
    const tiles = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.1), clayMat(kit, CLAY.bone, { roughness: 0.85 }), G * rows, 'expert-islands');
    const per = cols / G;
    for (let g = 0; g < G; g++) {
      const c0 = Math.ceil(g * per - 1e-9), c1 = Math.ceil((g + 1) * per - 1e-9) - 1;
      const x0 = (c0 - (cols - 1) / 2) * pitch + (g - (G - 1) / 2) * GAP, x1 = (c1 - (cols - 1) / 2) * pitch + (g - (G - 1) / 2) * GAP;
      islandX[g] = (x0 + x1) / 2;
      for (let r = 0; r < rows; r++)
        setTRS(tiles, g * rows + r, (x0 + x1) / 2, y0 + terraceH(r) + 0.012, zFront - (r + 0.5) * rowD, 0, 0, 0, Math.max(pitch * 0.8, x1 - x0 + pitch * 0.9), 0.03, rowD * 0.86);
    }
    commit(tiles);
    kit.root.add(tiles);
  }

  // Router (navy) and combine (gold) pucks on the front ledge; shared experts flank them.
  const ZL = 1.15;
  const router = clayMesh(kit, puckGeo(kit, 0.36, 0.22), CLAY.navy, { roughness: 0.7 }, 'router');
  router.position.set(-0.45, y0 + 0.11, ZL);
  const combine = clayMesh(kit, puckGeo(kit, 0.36, 0.22), theme.accent.gold, { roughness: 0.7 }, 'combine-puck');
  combine.position.set(0.45, y0 + 0.11, ZL);
  const token = clayMesh(kit, ballGeo(kit, 0.15), CLAY.cream, { roughness: 0.6 }, 'router-token');
  kit.root.add(router, combine, token);
  let shared: InstancedMesh | null = null;
  const sx = new Float32Array(S), sz = new Float32Array(S);
  if (S > 0) {
    shared = instanced(kit, beanGeo(kit, 0.22, 0.85), clayMat(kit, theme.slot.ffn, { roughness: 0.7 }), S, 'shared-experts');
    for (let s = 0; s < S; s++) {
      const row = Math.floor(s / 4), j = s % 4;
      const side = j % 2 === 0 ? 1 : -1;
      sx[s] = side * (1.25 + Math.floor(j / 2) * 0.58);
      sz[s] = row === 0 ? ZL : ZL + 0.5;
      setTRS(shared, s, sx[s], y0, sz[s]);
    }
    commit(shared);
    kit.root.add(shared);
  }
  if (denseLayers > 0) {
    // Leading dense layers: a mini coral slab stack (one slab per layer, up to 4) front-left.
    const nd = Math.min(4, denseLayers);
    const badge = instanced(kit, roundedBoxGeo(kit, 0.5, 0.12, 0.42, 0.05), clayMat(kit, theme.slot.ffn, { roughness: 0.75 }), nd, 'dense-layers-badge');
    for (let i = 0; i < nd; i++) setTRS(badge, i, -2.45, y0 + 0.07 + i * 0.15, 1.55);
    commit(badge);
    kit.root.add(badge);
  }

  // Dispatch beads: one per routed slot (cream inside the token's rank, cobalt across ranks).
  const beads = instanced(kit, ballGeo(kit, 0.075), instanceClay(kit, { roughness: 0.55 }), K, 'dispatch-beads');
  kit.root.add(beads);
  const R0 = new Vector3(router.position.x, y0 + 0.3, ZL), C0 = new Vector3(combine.position.x, y0 + 0.3, ZL);
  const H0 = new Vector3(0, y0 + 0.3, 0.6);
  const ctl = new Vector3(), pod = new Vector3(), p = new Vector3();
  // EP: the token's home rank, a navy chip on the ledge in front of its island.
  const epIslands = ep > 1 && G > 1;
  const home = epIslands ? clayMesh(kit, roundedBoxGeo(kit, 0.36, 0.06, 0.2, 0.03), CLAY.navy, { roughness: 0.7 }, 'token-home') : null;
  if (home) kit.root.add(home);

  const idle = new Color(CLAY_IDLE), on = new Color(theme.accent.gold), tmp = new Color();
  const cream = new Color(CLAY.cream), cross = new Color(theme.accent.cobalt);
  const target = new Float32Array(E);
  const level = new Float32Array(E);
  /** Experts any token picked this step: the only ones backward reaches. */
  const seen = new Uint8Array(E);
  const picked = new Int32Array(Math.max(K, E));
  const gScratch = new Int32Array(G), gPicked = new Int32Array(G);
  const allowed = new Uint8Array(G);
  // Skewed popularity: the expert of rank r has weight 1 / (r + 1)^0.6; ranks are a fixed shuffle.
  const logW = new Float32Array(E), key = new Float32Array(E);
  {
    const rs = new Int32Array(E), rank = new Int32Array(E);
    pickK(E, E, 0x51f, rs, rank);
    for (let r = 0; r < E; r++) logW[rank[r]] = -0.6 * Math.log(r + 1);
  }
  let nPicked = 0;
  let homeIsland = 0;
  let tick = -1;
  const L = nodeLimit > 0 ? Math.min(nodeLimit, G) : G;
  const repick = (seed: number) => {
    target.fill(0);
    allowed.fill(L >= G ? 1 : 0);
    if (L < G) {
      const ng = pickK(G, L, seed ^ 0x9e37, gScratch, gPicked);
      for (let i = 0; i < ng; i++) allowed[gPicked[i]] = 1;
    }
    // Weighted top-k without replacement (Gumbel race) over the experts on allowed islands.
    let nc = 0;
    for (let e = 0; e < E; e++) {
      if (allowed[island[e]]) {
        nc++;
        key[e] = logW[e] - Math.log(-Math.log(clamp(hash01(seed, e), 1e-6, 0.999999)));
      } else key[e] = -Infinity;
    }
    nPicked = Math.min(K, nc);
    for (let i = 0; i < nPicked; i++) {
      let best = -1;
      for (let e = 0; e < E; e++) if (key[e] > -Infinity && (best < 0 || key[e] > key[best])) best = e;
      picked[i] = best;
      target[best] = 1;
      key[best] = -Infinity;
    }
    homeIsland = epIslands ? Math.min(G - 1, Math.floor(hash01(seed, 0x51) * G)) : 0;
    for (let i = 0; i < K; i++) setColor(beads, i, epIslands && i < nPicked && island[picked[i]] !== homeIsland ? cross : cream);
    commit(beads, true);
  };

  // Load meters (high quality): EMA of picks per micro-batch over the recent steps, ÷ the balanced K / E.
  const MU = 0.13, MAXR = 3, EMA = 1 / 16;
  const meters = kit.low ? null : instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.3), instanceClay(kit, { roughness: 0.72 }), E, 'expert-load-meters');
  const ticks = kit.low ? null : instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.3), clayMat(kit, CLAY.navy, { roughness: 0.7 }), E, 'capacity-ticks');
  const load = new Float32Array(E);
  const loadC = new Color(theme.accent.teal), overC = new Color(theme.accent.coral);
  // Each meter stands just in front of its bean, on the same terrace.
  const mz = (i: number) => pz[i] + br + 0.06;
  const accumulate = () => {
    for (let e = 0; e < E; e++) load[e] *= 1 - EMA;
    for (let i = 0; i < nPicked; i++) load[picked[i]] += EMA;
  };
  const paintMeters = () => {
    if (!meters) return;
    const fair = K / E;
    for (let e = 0; e < E; e++) {
      const ratio = load[e] / fair;
      const h = Math.max(0.02, Math.min(ratio, MAXR) * MU);
      setTRS(meters, e, px[e], py[e] + h / 2, mz(e), 0, 0, 0, 0.05, h, 0.05);
      setColor(meters, e, ratio > capFactor ? overC : loadC);
    }
    commit(meters, true);
  };
  if (meters && ticks) {
    for (let e = 0; e < E; e++) setTRS(ticks, e, px[e], py[e] + Math.min(capFactor, MAXR) * MU, mz(e), 0, 0, 0, 0.11, 0.025, 0.08);
    commit(ticks);
    kit.root.add(meters, ticks);
    // Warm the meters up on earlier micro-batches so they open on a settled load, not on one pick.
    for (let i = 0; i < 48; i++) {
      repick(0x7f4a7c15 ^ (i * 2654435761));
      accumulate();
    }
  }
  const paint = (onC: Color) => {
    for (let i = 0; i < E; i++) {
      const l = level[i];
      setTRS(pods, i, px[i], py[i] + l * 0.3, pz[i], 0, 0, 0, 1, 1 + l * 0.45, 1);
      setColor(pods, i, tmp.copy(idle).lerp(onC, l));
    }
    commit(pods, true);
  };
  repick(1);
  accumulate();
  paintMeters();
  for (let i = 0; i < nPicked; i++) seen[picked[i]] = 1;
  level.set(target);
  paint(on);
  if (home) home.position.set(islandX[homeIsland], y0 + 0.03, H0.z);
  return finishKit(kit, {
    radius: 3.2,
    halo: { radius: 3.4, y: FLOOR_Y + 0.02, color: theme.slot.ffn },
    update(a) {
      const fwd = a.phase === 'forward', bwd = a.phase === 'backward';
      const rm = reducedMotion();
      // Reduced motion routes once per step instead of once per third of forward.
      const sub = fwd ? (rm ? 0 : Math.min(2, Math.floor(a.phaseT * 3))) : -1;
      const nt = a.stepIndex * 4 + (sub < 0 ? 3 : sub);
      if (a.stepChanged) seen.fill(0);
      if ((fwd && nt !== tick) || a.stepChanged) {
        tick = nt;
        if (fwd || tick < 0) {
          repick(nt * 2654435761);
          // Reduced motion holds the warmed-up meters still.
          if (!rm) {
            accumulate();
            paintMeters();
          }
        }
      }
      for (let i = 0; i < nPicked; i++) seen[picked[i]] = 1;
      // Backward and sync reach only the experts this step's tokens were routed to.
      const grad = bwd || a.phase === 'sync';
      const k = rm ? 1 : Math.min(1, a.dt * 6);
      for (let i = 0; i < E; i++) level[i] += ((grad ? seen[i] : target[i]) - level[i]) * k;
      paint(grad ? a.phaseColor : on);
      if (home) home.position.set(islandX[homeIsland], y0 + 0.03, H0.z);
      // Beads: within each third of forward, router → experts in the first half, experts → combine in
      // the second; backward runs the same path in reverse (combine → experts → router).
      // Reduced motion holds them mid-leg: forward on the way to combine, backward on the way back to the experts.
      const u = fwd || bwd ? (rm ? (fwd ? 0.75 : 0.25) : (a.phaseT * 3) % 1) : 0;
      const live = fwd || bwd;
      const first = u < 0.5;
      const hu = first ? u * 2 : (u - 0.5) * 2;
      for (let i = 0; i < K; i++) {
        if (!live || i >= nPicked) {
          setTRS(beads, i, R0.x, R0.y - 0.2, R0.z, 0, 0, 0, 0.001);
          continue;
        }
        const e = picked[i];
        pod.set(px[e], py[e] + bh * 1.45 + 0.35, pz[e]);
        const t = clamp01(hu * 1.2 - (i / Math.max(1, K)) * 0.2);
        // Forward: R0 → pod, then pod → C0. Backward: C0 → pod, then pod → R0. With EP both legs
        // start and end at the token's home rank (dispatch all-to-all out, combine all-to-all back).
        if (epIslands) H0.x = islandX[homeIsland];
        const src = epIslands ? H0 : R0, dst = epIslands ? H0 : C0;
        const from = fwd ? (first ? src : pod) : first ? dst : pod;
        const to = fwd ? (first ? pod : dst) : first ? pod : src;
        ctl.copy(from).add(to).multiplyScalar(0.5);
        ctl.y += 0.8 + from.distanceTo(to) * 0.25;
        bezier(p, from, ctl, to, t);
        setTRS(beads, i, p.x, p.y, p.z);
      }
      commit(beads);
      // The combine puck swells as the beads land in it.
      const land = fwd && !first ? gaussBump(1 - hu, 20) : 0;
      combine.scale.set(1 + 0.12 * land, 1 + 0.3 * land, 1 + 0.12 * land);
      if (shared) {
        // Shared experts process every token forward and take every token's gradient backward.
        const pulse = (fwd || bwd) && !rm ? Math.sin(Math.PI * ((a.phaseT * 3) % 1)) * (0.3 + 0.7 * a.activity) : 0;
        for (let s = 0; s < S; s++) setTRS(shared, s, sx[s], y0, sz[s], 0, 0, 0, 1 + 0.06 * pulse, 1 + 0.22 * pulse, 1 + 0.06 * pulse);
        commit(shared);
      }
      // The routed token bobs on the router; it hops on each re-pick.
      const hop = fwd ? (rm ? 0.5 : Math.abs(Math.sin(a.phaseT * Math.PI * 3))) : 0.15 * Math.abs(Math.sin(a.t * 2));
      token.position.set(router.position.x, y0 + 0.22 + 0.15 + hop * 0.35 * (0.3 + 0.7 * a.activity), ZL);
    },
  });
}
