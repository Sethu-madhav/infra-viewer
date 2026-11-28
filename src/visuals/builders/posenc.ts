import { Color, TorusGeometry } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { num, numAny } from '../lib/params';
import { seeded } from '../lib/rng';
import { CLAY } from '../theme';
import { ballGeo, bump, clayMesh, instanceClay, phaseClay, plinth, roundedBoxGeo, stepEase, wrap01 } from './clay-forms';

/** Every positional-encoding visual stands on a plinth whose bottom is here (the slot's floor). */
const FLOOR = -0.82;

/**
 * Turns per token for N rings, ring 0 = highest frequency. Real RoPE frequencies span θ^(−2i/d)
 * over many orders of magnitude; the visual compresses the exponent so the slowest ring still
 * visibly moves while a larger base θ still slows the outer rings down.
 */
function ropeTurns(n: number, theta: number): number[] {
  const lnB = Math.log(Math.max(2, theta));
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(0.28 * Math.exp(-(i / Math.max(1, n - 1)) * (lnB / 4)));
  return out;
}

/**
 * RoPE (and YaRN when `yarnScale` > 1): a row of upright pink clay rings on a bone plinth, one per
 * frequency band, the fastest (smallest) on the right. Each ring has a navy hand and a cream ball
 * that hop forward by θ_i per token, so the right ring spins quickly and the left barely creeps.
 * YaRN stretches the low-frequency rings into violet ovals and slows them by the scale factor.
 */
export function buildRotary(params: Params, theme: Theme, ctx: VisualBuildContext, yarnScale = 1): VisualHandle {
  const kit = createKit(theme, ctx, yarnScale > 1 ? 'yarn' : 'rope');
  const theta = num(params, 'theta', 10000, 2, 1e9);
  const isYarn = yarnScale > 1;
  const N = kit.low ? 3 : 4;
  const base = ropeTurns(N, theta);
  // YaRN leaves the high-frequency bands alone and interpolates the low ones.
  const ramp = (i: number) => {
    const x = i / Math.max(1, N - 1);
    const t = Math.min(1, Math.max(0, (x - 0.3) / 0.45));
    return t * t * (3 - 2 * t);
  };
  const turns = base.map((f, i) => (isYarn ? f * (1 - ramp(i) + ramp(i) / yarnScale) : f));
  const stretch = (i: number) => (isYarn ? 1 + ramp(i) * Math.min(0.25, Math.log2(yarnScale) / 12) : 1);

  const PH = 0.22;
  const top = FLOOR + PH;
  // Ring 0 (fastest) is the smallest; the slowest band is the largest, on the left.
  const R = Array.from({ length: N }, (_, i) => 0.3 + (0.38 * i) / Math.max(1, N - 1));
  const order = Array.from({ length: N }, (_, k) => N - 1 - k); // left → right: ring N-1 … ring 0
  const gap = 0.2;
  const widths = order.map((i) => 2 * R[i] * stretch(i) + 0.13);
  const total = widths.reduce((s, w) => s + w, 0) + gap * (N - 1);
  kit.root.add(plinth(kit, total + 0.5, PH, 1.5, FLOOR, CLAY.bone, 0.1, 'rope-plinth'));
  let x = -total / 2;
  const cx: number[] = new Array(N), cy: number[] = new Array(N);
  const pink = new Color(theme.slot.posenc), violet = new Color(theme.accent.violet), tmp = new Color();
  const cradle = roundedBoxGeo(kit, 0.5, 0.16, 0.42, 0.06);
  const cradles = instanced(kit, cradle, clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), N, 'ring-cradles');
  kit.root.add(cradles);
  order.forEach((i, k) => {
    cx[i] = x + widths[k] / 2;
    x += widths[k] + gap;
    cy[i] = top + 0.1 + R[i];
    const ring = clayMesh(kit, kit.bag.add(new TorusGeometry(R[i], 0.065, kit.seg(14, 8), kit.seg(64, 32))), tmp.copy(pink).lerp(violet, isYarn ? ramp(i) : 0), { roughness: 0.65 }, `rotary-ring-${i}`);
    ring.position.set(cx[i], cy[i], 0);
    ring.scale.x = stretch(i);
    kit.root.add(ring);
    setTRS(cradles, k, cx[i], top + 0.06, 0);
  });
  commit(cradles);

  const hubs = instanced(kit, ballGeo(kit, 0.085), clayMat(kit, CLAY.navy, { roughness: 0.7 }), N, 'ring-hubs');
  const hands = instanced(kit, roundedBoxGeo(kit, 1, 0.05, 0.05, 0.02), clayMat(kit, CLAY.navy, { roughness: 0.7 }), N, 'ring-hands');
  const balls = instanced(kit, ballGeo(kit, 0.12), instanceClay(kit, { roughness: 0.6 }), N, 'rotary-balls');
  for (let i = 0; i < N; i++) setTRS(hubs, i, cx[i], cy[i], 0.07);
  commit(hubs);
  kit.root.add(hubs, hands, balls);
  const cream = new Color(CLAY.cream), pc = new Color();
  return finishKit(kit, {
    radius: Math.max(2.6, total / 2 + 0.3),
    halo: { radius: Math.max(2.7, total / 2 + 0.35), y: FLOOR + 0.02, color: theme.slot.posenc },
    update(a) {
      // One token per hop; each ring advances by its own θ_i (in turns).
      const tok = stepEase(a.flow * 1.5);
      const hop = bump(wrap01(a.flow * 1.5) - 0.78, 60);
      phaseClay(a, pc);
      for (let i = 0; i < N; i++) {
        const ang = Math.PI / 2 - tok * turns[i] * Math.PI * 2;
        const sx = stretch(i);
        const bx = Math.cos(ang) * R[i] * sx, by = Math.sin(ang) * R[i];
        const len = Math.hypot(bx, by) - 0.1;
        setTRS(hands, i, cx[i] + (bx * len) / (2 * (len + 0.1)), cy[i] + (by * len) / (2 * (len + 0.1)), 0.05, 0, 0, Math.atan2(by, bx), len, 1, 1);
        setTRS(balls, i, cx[i] + bx, cy[i] + by, 0.02, 0, 0, 0, 1 + 0.18 * hop * a.activity);
        setColor(balls, i, tmp.copy(cream).lerp(pc, 0.35 * hop * a.activity));
      }
      commit(hands);
      commit(balls, true);
    },
  });
}

/**
 * ALiBi: one staircase of clay cubes per head on a terraced bone tray. Cube height is the bias at
 * that query–key distance, falling linearly at the head's slope m_h, so the steep heads (front,
 * coral) drop off quickly and the shallow heads (back, amber, raised) stay tall. A cream ball per
 * head hops down its staircase as tokens stream in.
 */
export function buildAlibi(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'alibi');
  const H = Math.max(2, Math.min(ctx.config.model.nHeads || 16, kit.low ? 4 : 8));
  const S = kit.low ? 5 : 7;
  const slopeBase = num(params, 'slopeBase', 8, 1, 16);
  const m0 = Math.pow(2, -slopeBase / H);
  // Row 0 (front) is the steepest head.
  const slope = (h: number) => (0.94 * Math.pow(2, (-slopeBase * (h + 1)) / H)) / m0;
  const TH = 0.2;
  const pitchX = 0.5, pitchZ = Math.min(0.36, 2.6 / H), rise = 0.72 / H;
  kit.root.add(plinth(kit, S * pitchX + 0.8, TH, H * pitchZ + 0.6, FLOOR, CLAY.bone, 0.1, 'alibi-tray'));
  const terraces = instanced(kit, roundedBoxGeo(kit, S * pitchX + 0.4, 1, pitchZ, 0.04), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), H, 'alibi-terraces');
  const z0 = ((H - 1) * pitchZ) / 2;
  const rowZ = (h: number) => z0 - h * pitchZ;
  const rowY = (h: number) => FLOOR + TH + h * rise;
  for (let h = 0; h < H; h++) {
    // Each terrace runs from the tray top up to its row's base so the back rows read above the front.
    const hh = Math.max(0.02, h * rise);
    setTRS(terraces, h, 0, FLOOR + TH + hh / 2 - 0.01, rowZ(h), 0, 0, 0, 1, hh + 0.02, 1);
  }
  commit(terraces);
  kit.root.add(terraces);

  const cubes = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), instanceClay(kit, { roughness: 0.75 }), H * S, 'alibi-steps');
  const amber = new Color(theme.accent.amber), coral = new Color(theme.accent.coral), tmp = new Color();
  const heights = new Float32Array(H * S);
  const x0 = -((S - 1) * pitchX) / 2;
  for (let h = 0; h < H; h++) {
    tmp.copy(coral).lerp(amber, h / (H - 1));
    for (let j = 0; j < S; j++) {
      const i = h * S + j;
      const hg = Math.max(0.08, 1 - slope(h) * (j / (S - 1))) * 0.85;
      heights[i] = hg;
      setTRS(cubes, i, x0 + j * pitchX, rowY(h) + hg / 2, rowZ(h), 0, 0, 0, pitchX * 0.82, hg, pitchZ * 0.78);
      setColor(cubes, i, tmp);
    }
  }
  commit(cubes, true);
  kit.root.add(cubes);
  const balls = instanced(kit, ballGeo(kit, Math.min(0.11, pitchZ * 0.32)), clayMat(kit, CLAY.cream, { roughness: 0.6 }), H, 'alibi-balls');
  kit.root.add(balls);
  const br = Math.min(0.11, pitchZ * 0.32);
  return finishKit(kit, {
    radius: 2.6,
    halo: { radius: 2.7, y: FLOOR + 0.02, color: theme.accent.amber },
    update(a) {
      for (let h = 0; h < H; h++) {
        const s = stepEase(wrap01(a.flow * 0.3 + h * 0.07) * S, 0.5);
        const j = Math.min(S - 1, Math.floor(s)), f = s - j;
        const jn = Math.min(S - 1, j + 1);
        // Hop: a small arc between consecutive cube tops.
        const yTop = heights[h * S + j] * (1 - f) + heights[h * S + jn] * f;
        const arc = Math.sin(Math.PI * f) * 0.18 * (0.4 + 0.6 * a.activity);
        setTRS(balls, h, x0 + Math.min(S - 1, s) * pitchX, rowY(h) + yTop + br + arc, rowZ(h));
      }
      commit(balls);
    },
  });
}

/**
 * NoPE: deliberately plain. A mint plate with three bare rails on a bone plinth; cream tokens roll
 * straight along them with nothing marking where they are, because the model gets no position
 * signal beyond the causal mask.
 */
export function buildNope(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'nope');
  const PH = 0.22;
  kit.root.add(plinth(kit, 4.6, PH, 2.2, FLOOR, CLAY.bone, 0.1, 'nope-plinth'));
  const RAILS = 3;
  const plate = plinth(kit, 4.0, 0.12, 1.7, FLOOR + PH, theme.accent.ice, 0.06, 'nope-plate');
  kit.root.add(plate);
  const railTop = FLOOR + PH + 0.12;
  const rails = instanced(kit, roundedBoxGeo(kit, 3.7, 1, 0.18, 0.05), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), RAILS, 'nope-rails');
  const rz = (i: number) => 0.55 - i * 0.55;
  // Back rails stand taller so all three read from the low, frontal camera.
  const rh = (i: number) => 0.1 + i * 0.16;
  for (let i = 0; i < RAILS; i++) setTRS(rails, i, 0, railTop + rh(i) / 2, rz(i), 0, 0, 0, 1, rh(i), 1);
  commit(rails);
  kit.root.add(rails);
  const PER = 2;
  const balls = instanced(kit, ballGeo(kit, 0.15), clayMat(kit, CLAY.cream, { roughness: 0.6 }), RAILS * PER, 'nope-tokens');
  kit.root.add(balls);
  return finishKit(kit, {
    radius: 2.5,
    halo: { radius: 2.6, y: FLOOR + 0.02, color: theme.accent.ice },
    update(a) {
      for (let i = 0; i < RAILS; i++)
        for (let k = 0; k < PER; k++) {
          const u = wrap01(a.flow * 0.22 + i * 0.21 + k / PER);
          // Shrink in and out at the rail ends instead of popping.
          const s = Math.min(1, u * 8, (1 - u) * 8);
          setTRS(balls, i * PER + k, -1.7 + 3.4 * u, railTop + rh(i) + 0.15 * s, rz(i), 0, 0, -u * 22, s);
        }
      commit(balls);
    },
  });
}

/**
 * Learned absolute: a xylophone of clay bars, one per trained position (count ∝ log max positions),
 * each bar's height its own learned value, rose → violet along the sequence. The current position's
 * bar lifts and takes the phase colour while a cream ball hops from bar to bar.
 */
export function buildLearnedAbsolute(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'learned-absolute');
  const maxPos = numAny(params, ['maxPositions', 'maxPos', 'maxSeqLen'], ctx.config.training.seqLen || 4096, 16, 1e7);
  const P = Math.round(Math.min(10, Math.max(5, Math.log2(maxPos) - 4)));
  const rand = seeded('learned-abs');
  const PH = 0.22;
  const top = FLOOR + PH;
  kit.root.add(plinth(kit, 4.8, PH, 1.8, FLOOR, CLAY.bone, 0.1, 'learned-plinth'));
  // Two navy rails under the bars, as on a xylophone frame.
  const rails = instanced(kit, roundedBoxGeo(kit, 4.2, 0.1, 0.12, 0.04), clayMat(kit, CLAY.navy, { roughness: 0.7 }), 2, 'learned-rails');
  setTRS(rails, 0, 0, top + 0.05, 0.42);
  setTRS(rails, 1, 0, top + 0.05, -0.42);
  commit(rails);
  kit.root.add(rails);
  const pitch = 4.0 / P;
  const w = pitch * 0.78;
  const bars = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.1), instanceClay(kit, { roughness: 0.75 }), P, 'pos-tiles');
  const H = new Float32Array(P);
  const colors: Color[] = [];
  const rose = new Color(theme.accent.rose), violet = new Color(theme.accent.violet);
  for (let p = 0; p < P; p++) {
    H[p] = 0.35 + 0.95 * rand();
    colors.push(new Color().copy(rose).lerp(violet, p / (P - 1)));
  }
  kit.root.add(bars);
  const ball = instanced(kit, ballGeo(kit, Math.min(0.14, w * 0.35)), clayMat(kit, CLAY.cream, { roughness: 0.6 }), 1, 'learned-ball');
  kit.root.add(ball);
  const x0 = -((P - 1) * pitch) / 2;
  const br = Math.min(0.14, w * 0.35);
  const pc = new Color(), tmp = new Color();
  return finishKit(kit, {
    radius: 2.6,
    halo: { radius: 2.7, y: FLOOR + 0.02, color: theme.accent.rose },
    update(a) {
      const s = stepEase(wrap01(a.flow * 0.2) * P, 0.5);
      const cur = Math.min(P - 1, Math.floor(s)), f = s - cur;
      phaseClay(a, pc);
      for (let p = 0; p < P; p++) {
        const lift = p === cur ? 0.12 * (1 - f) : p === cur + 1 ? 0.12 * f : 0;
        setTRS(bars, p, x0 + p * pitch, top + 0.1 + lift + H[p] / 2, 0, 0, 0, 0, w, H[p], 1.1);
        const k = p === cur ? 0.55 * (1 - f) * (0.4 + 0.6 * a.activity) : 0;
        setColor(bars, p, tmp.copy(colors[p]).lerp(pc, k));
      }
      commit(bars, true);
      const nx = Math.min(P - 1, cur + 1);
      const y0 = top + 0.22 + H[cur], y1 = top + 0.22 + H[nx];
      setTRS(ball, 0, x0 + (cur + (nx > cur ? f : 0)) * pitch, y0 + (y1 - y0) * f + br + Math.sin(Math.PI * f) * 0.3, 0);
      commit(ball);
    },
  });
}
