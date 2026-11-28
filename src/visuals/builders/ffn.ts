import { Color, Shape, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { clayMat } from '../lib/materials';
import { num } from '../lib/params';
import { pickK } from '../lib/rng';
import { CLAY } from '../theme';
import {
  CLAY_IDLE,
  archShape,
  ballGeo,
  beanGeo,
  gaussBump,
  clayMesh,
  halfDiscShape,
  instanceClay,
  phaseClay,
  plinth,
  puckGeo,
  roundedBoxGeo,
  slabFromShape,
  wrap01,
} from '../lib/clay';

/** Bottom of every FFN diorama (the selection ring sits here). */
const FLOOR_Y = -2.5;
const PLINTH_H = 0.42;

/** Expansion d_ff / d_model as a slab count: two slabs per d_model of width, 2–10 slabs. */
function slabCount(ffnDim: number, dModel: number): number {
  return Math.max(2, Math.min(10, Math.round((2 * ffnDim) / dModel)));
}

interface PillowStack {
  slabs: InstancedMesh;
  n: number;
  /** y of the top face of the top slab at rest. */
  top: number;
  update(flow: number, activity: number, tint: Color): number;
}

/**
 * The FFN "pillow": a stack of chunky coral slabs on a bone plinth, one slab per half d_model of
 * hidden width. A phase-coloured band travels through the stack (up on forward, down on backward
 * because it follows `flow`) and the slabs above it lift a touch, like an accordion opening.
 */
function pillowStack(kit: Kit, n: number, color: string): PillowStack {
  const W = 3.0, D = 2.4, H = 0.26, PITCH = 0.31;
  const base = plinth(kit, 5.0, PLINTH_H, 3.8, FLOOR_Y, CLAY.bone, 0.18, 'ffn-plinth');
  kit.root.add(base);
  const y0 = FLOOR_Y + PLINTH_H;
  const slabs = instanced(kit, roundedBoxGeo(kit, W, H, D, 0.11), instanceClay(kit, { roughness: 0.75 }), n, 'ffn-width-slabs');
  const coral = new Color(color);
  const tmp = new Color();
  const band = new Float32Array(n);
  const place = (flow: number, activity: number, tint: Color | null) => {
    const w = wrap01(flow * 0.35);
    let lift = 0;
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n;
      // Shortest distance on the loop so the band wraps cleanly from top back to bottom.
      const d = Math.min(Math.abs(t - w), 1 - Math.abs(t - w));
      band[i] = tint ? gaussBump(d, 60) * (0.3 + 0.7 * activity) : 0;
      lift += band[i] * 0.07;
      setTRS(slabs, i, 0, y0 + PITCH * (i + 0.5) + lift, 0);
      tmp.copy(coral);
      if (tint) tmp.lerp(tint, band[i] * 0.75);
      setColor(slabs, i, tmp);
    }
    commit(slabs, true);
    return lift;
  };
  place(0, 0, null);
  kit.root.add(slabs);
  return {
    slabs,
    n,
    top: y0 + PITCH * n - (PITCH - H) / 2,
    update: (flow, activity, tint) => place(flow, activity, tint),
  };
}

/**
 * Dense gated FFN (SwiGLU / GeGLU): a coral pillow of stacked slabs (count = expansion d_ff/d_model)
 * with the gate standing on top. SwiGLU's gate is a solid gold half disc (SiLU's smooth curve);
 * GeGLU's is a teal arch. A cream ball rolls over the gate as tokens pass through it.
 */
export function buildGatedFfn(params: Params, theme: Theme, ctx: VisualBuildContext, variant: 'swiglu' | 'geglu'): VisualHandle {
  const kit = createKit(theme, ctx, variant);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * 2.67, 16, 1e6);
  const stack = pillowStack(kit, slabCount(ffnDim, dModel), theme.slot.ffn);
  const R = 0.85, T = 0.42;
  const gateColor = variant === 'swiglu' ? theme.accent.gold : theme.accent.teal;
  const shape = variant === 'swiglu' ? halfDiscShape(R, 0.06) : archShape(R, 0.42, 0.06);
  const gate = clayMesh(kit, slabFromShape(kit, shape, T, 0.06), gateColor, { roughness: 0.7 }, 'gate');
  gate.position.set(0, stack.top, 0.1);
  kit.root.add(gate);
  const rb = 0.15;
  const ball = clayMesh(kit, ballGeo(kit, rb), CLAY.cream, { roughness: 0.6 }, 'token');
  gate.add(ball);
  const tint = new Color();
  return finishKit(kit, {
    radius: 3.0,
    halo: { radius: 2.9, y: FLOOR_Y + 0.02, color: gateColor },
    update(a) {
      const lift = stack.update(a.flow, a.activity, phaseClay(a, tint));
      gate.position.y = stack.top + lift;
      // The gate rocks open a little while tokens flow; the ball rolls over its rim.
      gate.rotation.x = -0.12 * Math.sin(a.t * 1.6) * (0.3 + 0.7 * a.activity);
      const u = wrap01(a.flow * 0.4);
      const ang = Math.PI * (1 - u);
      ball.position.set(Math.cos(ang) * (R + rb * 0.9), Math.sin(ang) * (R + rb * 0.9), 0);
    },
  });
}

/** ReLU's kinked response as an outline in the XY plane: flat for x < 0, a 45° ramp after. */
function reluShape(): Shape {
  const s = new Shape();
  s.moveTo(-0.95, 0);
  s.lineTo(0.04, 0);
  s.lineTo(0.92, 0.8);
  s.lineTo(0.78, 0.96);
  s.lineTo(-0.05, 0.2);
  s.lineTo(-0.95, 0.2);
  s.lineTo(-0.95, 0);
  return s;
}

/**
 * ReLU / GeLU MLP: the same coral pillow (slab count = expansion, default 4×) with no gate. A navy
 * hockey-stick (the ReLU kink) stands on top and a cream ball rides it: flat while x < 0, climbing after.
 */
export function buildReluMlp(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'relu-mlp');
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * 4, 16, 1e6);
  const stack = pillowStack(kit, slabCount(ffnDim, dModel), theme.slot.ffn);
  const kink = clayMesh(kit, slabFromShape(kit, reluShape(), 0.4, 0.05), CLAY.navy, { roughness: 0.7 }, 'relu-kink');
  kink.position.set(0, stack.top, 0.1);
  kit.root.add(kink);
  const rb = 0.15;
  const ball = clayMesh(kit, ballGeo(kit, rb), CLAY.cream, { roughness: 0.6 }, 'token');
  kink.add(ball);
  const tint = new Color();
  return finishKit(kit, {
    radius: 2.9,
    halo: { radius: 2.9, y: FLOOR_Y + 0.02, color: theme.slot.ffn },
    update(a) {
      const lift = stack.update(a.flow, a.activity, phaseClay(a, tint));
      kink.position.y = stack.top + lift;
      // Ride the top edge of the kink: y = max(0, x) with the ball's radius pushed out along the normal.
      const x = -0.85 + 1.65 * (0.5 - 0.5 * Math.cos(wrap01(a.flow * 0.35) * Math.PI * 2));
      const ramp = Math.max(0, x + 0.04) * 0.906;
      const k = Math.min(1, Math.max(0, (x + 0.1) * 5));
      ball.position.set(x, 0.2 + ramp + rb * (1 + 0.35 * k), 0);
    },
  });
}

/**
 * MoE: a terraced bone tray of experts as beans. Routed experts are idle bone beans; the top-k
 * picked for the current micro-batch lift, stretch and turn gold (re-picked each forward third, so
 * routing visibly changes). Each bean stands for E / beans experts when E is larger than the tray
 * (64 beans, 32 at low quality), and top-k scales with it. Shared experts are tall coral beans on
 * the front ledge either side of the navy router puck, always on.
 */
export function buildMoe(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'moe');
  const Etrue = Math.max(1, Math.round(num(params, 'numExperts', 64, 1, 4096)));
  const Ktrue = Math.max(1, Math.min(Math.round(num(params, 'topK', 8, 1, 64)), Etrue));
  const E = Math.min(Etrue, kit.low ? 32 : 64);
  const K = Etrue > E ? Math.max(1, Math.round((Ktrue * E) / Etrue)) : Ktrue;
  const S = Math.max(0, Math.min(Math.round(num(params, 'numShared', 1, 0, 16)), 4));

  const PW = 5.8, PD = 3.8;
  const base = plinth(kit, PW, 0.5, PD, FLOOR_Y, CLAY.bone, 0.2, 'moe-plinth');
  kit.root.add(base);
  const y0 = FLOOR_Y + 0.5;
  // Terraces: rows step up towards the back so every row stays visible from a low camera.
  const rows = Math.max(1, Math.min(4, Math.round(Math.sqrt(E / 4))));
  const cols = Math.ceil(E / rows);
  const TW = 5.3, zFront = 0.35, zBack = -1.7;
  const rowD = (zFront - zBack) / rows;
  const STEP = 0.24;
  const terraceH = (r: number) => 0.18 + r * STEP;
  const terraceMat = instanceClay(kit, { roughness: 0.85 });
  const terraces = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), terraceMat, rows, 'terraces');
  for (let r = 0; r < rows; r++) {
    const h = terraceH(r);
    setTRS(terraces, r, 0, y0 + h / 2, zFront - (r + 0.5) * rowD, 0, 0, 0, TW, h, rowD * 0.98);
    setColor(terraces, r, CLAY.boneLight);
  }
  commit(terraces, true);
  kit.root.add(terraces);

  const pitch = Math.min(0.62, TW / cols);
  const br = Math.min(0.2, pitch * 0.34, rowD * 0.3);
  const bh = br * 2.6;
  const pods = instanced(kit, beanGeo(kit, br, bh), instanceClay(kit, { roughness: 0.7 }), E, 'expert-pods');
  const px = new Float32Array(E), py = new Float32Array(E), pz = new Float32Array(E);
  for (let i = 0; i < E; i++) {
    const r = Math.floor(i / cols), c = i % cols;
    const inRow = r === rows - 1 ? E - r * cols : cols;
    px[i] = (c - (inRow - 1) / 2) * pitch;
    py[i] = y0 + terraceH(r);
    pz[i] = zFront - (r + 0.5) * rowD;
    setTRS(pods, i, px[i], py[i], pz[i]);
  }
  commit(pods);
  kit.root.add(pods);

  // Router puck with a token ball on the front ledge; shared experts flank it.
  const router = clayMesh(kit, puckGeo(kit, 0.42, 0.22), CLAY.navy, { roughness: 0.7 }, 'router');
  router.position.set(0, y0 + 0.11, 1.15);
  const token = clayMesh(kit, ballGeo(kit, 0.17), CLAY.cream, { roughness: 0.6 }, 'router-token');
  kit.root.add(router, token);
  if (S > 0) {
    const shared = instanced(kit, beanGeo(kit, 0.24, 0.95), clayMat(kit, theme.slot.ffn, { roughness: 0.7 }), S, 'shared-experts');
    for (let s = 0; s < S; s++) {
      const side = s % 2 === 0 ? 1 : -1;
      setTRS(shared, s, side * (0.95 + Math.floor(s / 2) * 0.6), y0, 1.15);
    }
    commit(shared);
    kit.root.add(shared);
  }

  const idle = new Color(CLAY_IDLE), on = new Color(theme.accent.gold), tmp = new Color();
  const target = new Float32Array(E);
  const level = new Float32Array(E);
  const scratch = new Int32Array(E);
  const picked = new Int32Array(K);
  let tick = -1;
  const repick = (seed: number) => {
    target.fill(0);
    const n = pickK(E, K, seed, scratch, picked);
    for (let i = 0; i < n; i++) target[picked[i]] = 1;
  };
  const paint = () => {
    for (let i = 0; i < E; i++) {
      const l = level[i];
      setTRS(pods, i, px[i], py[i] + l * 0.3, pz[i], 0, 0, 0, 1, 1 + l * 0.45, 1);
      setColor(pods, i, tmp.copy(idle).lerp(on, l));
    }
    commit(pods, true);
  };
  repick(1);
  level.set(target);
  paint();
  return finishKit(kit, {
    radius: 3.2,
    halo: { radius: 3.4, y: FLOOR_Y + 0.02, color: theme.slot.ffn },
    update(a) {
      const sub = a.phase === 'forward' ? Math.min(2, Math.floor(a.phaseT * 3)) : -1;
      const nt = a.stepIndex * 4 + (sub < 0 ? 3 : sub);
      if ((a.phase === 'forward' && nt !== tick) || a.stepChanged) {
        tick = nt;
        if (a.phase === 'forward' || tick < 0) repick(nt * 2654435761);
      }
      const k = Math.min(1, a.dt * 6);
      for (let i = 0; i < E; i++) level[i] += (target[i] - level[i]) * k;
      paint();
      // The routed token bobs on the router; it hops on each re-pick.
      const hop = a.phase === 'forward' ? Math.abs(Math.sin(a.phaseT * Math.PI * 3)) : 0.15 * Math.abs(Math.sin(a.t * 2));
      token.position.set(0, y0 + 0.22 + 0.17 + hop * 0.35 * (0.3 + 0.7 * a.activity), 1.15);
    },
  });
}
