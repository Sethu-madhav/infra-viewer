import { Color, Group, Mesh, Shape, TorusGeometry, type BufferGeometry, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setColor, setTRS } from '../lib/instancing';
import { num, numAny } from '../lib/params';
import { seeded } from '../lib/rng';
import { CLAY } from '../theme';
import { CLAY_IDLE, ballGeo, gaussBump, clayMesh, instanceClay, phaseClay, plinth, roundedBoxGeo, slabFromShape, stepEase, washerGeo, wrap01 } from '../lib/clay';
import { reducedMotion } from '@/ui/motion';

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
 * YaRN "NTK-by-parts" ramp for `count` sampled frequency pairs (i = 0 fastest). Pair i stands for
 * dimension pair d_i spread over the head, with wavelength λ_i = 2π·θ^(2d_i/headDim); r_i =
 * L_orig / λ_i is how many full turns it makes over the original context and
 * γ_i = clamp((r_i − α) / (β − α), 0, 1) with α = 1, β = 32. γ = 1: high-frequency pair, left
 * untouched; γ = 0: low-frequency pair, fully interpolated (slowed by 1/s).
 */
export function yarnGamma(count: number, theta: number, originalContext: number, headDim: number): number[] {
  return yarnTurns(count, theta, originalContext, headDim).map((r) => Math.min(1, Math.max(0, (r - 1) / 31)));
}

/**
 * r_i = L_orig / λ_i for the same sampled pairs as `yarnGamma`: how many full turns pair i makes over
 * the original context. r ≥ 1: training saw every angle of that ring. r < 1: training only saw the
 * arc [0, 2π·r] — exactly the pairs YaRN fully interpolates (γ = 0), because unscaled they would run
 * to s·r turns at the extended context, into angles the model never saw.
 */
export function yarnTurns(count: number, theta: number, originalContext: number, headDim: number): number[] {
  const half = Math.max(1, Math.floor(headDim / 2));
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const d = count > 1 ? Math.round((i / (count - 1)) * (half - 1)) : 0;
    const lambda = 2 * Math.PI * Math.pow(Math.max(2, theta), (2 * d) / Math.max(2, headDim));
    out.push(originalContext / lambda);
  }
  return out;
}

/**
 * Position sweep through one sequence for the YaRN rings: `x` hops (stepEase'd) map to u ∈ [0, 1]
 * over `hops` tokens (0 = first token, 1 = the end of the extended context), then one eased hop back
 * to 0 for the next sequence.
 */
export function contextSweep(x: number, hops: number): number {
  const c = ((x % (hops + 1)) + hops + 1) % (hops + 1);
  return c <= hops ? c / hops : 1 - (c - hops);
}

/** Ring colour for a YaRN ramp value: rose untouched, pink → violet as interpolation takes over. */
export function yarnTint(theme: Theme, gamma: number, out: Color): Color {
  if (gamma >= 0.999) return out.set(theme.accent.rose);
  return out.set(theme.accent.violet).lerp(new Color(theme.slot.posenc), gamma);
}

/** Tokens in one YaRN sweep through the extended context (the hand reaches the stop on the last). */
export const SWEEP_HOPS = 8;
/** Largest recoil (radians) of a swept YaRN hand off its stop. */
const BAND_RECOIL = 0.16;
/** Inner / outer radius of the YaRN seen / out-of-range band inside a ring of radius R (tube 0.065). */
export function bandRadii(R: number): [number, number] {
  return [Math.max(0.06, R - 0.245), R - 0.08];
}

/**
 * Filled annular band in the XY plane (facing +Z), from angle `phi0` counter-clockwise by `arc`
 * radians, `depth` thick: the whole washer when `arc` closes the circle.
 */
function bandGeo(kit: Kit, rIn: number, rOut: number, phi0: number, arc: number, depth = 0.05): BufferGeometry {
  if (arc >= Math.PI * 2 - 1e-3) {
    const g = washerGeo(kit, rIn, rOut, depth, 0.015);
    g.rotateX(Math.PI / 2);
    return g;
  }
  const b = 0.012;
  const shape = new Shape();
  shape.absarc(0, 0, rOut - b, phi0, phi0 + arc, false);
  shape.absarc(0, 0, rIn + b, phi0 + arc, phi0, true);
  shape.closePath();
  return slabFromShape(kit, shape, depth, b);
}

/**
 * Pose u ∈ [0, 1] of a swept YaRN hand at token clock `x`: SWEEP_HOPS eased hops out to the end of
 * the extended context, one token dwelling there, then one eased hop back. With `hard` the last hop
 * accelerates into the stop instead of easing out (the hand hits it rather than gliding to rest).
 */
export function stopSweep(x: number, hard: boolean): number {
  const P = SWEEP_HOPS + 2;
  const c = ((x % P) + P) % P;
  const i = Math.floor(c);
  const t = Math.min(1, Math.max(0, (c - i - 0.55) / 0.45));
  const ease = t * t * (3 - 2 * t);
  if (i < SWEEP_HOPS - 1) return (i + ease) / SWEEP_HOPS;
  if (i === SWEEP_HOPS - 1) return (i + (hard ? t * t : ease)) / SWEEP_HOPS;
  if (i === SWEEP_HOPS) return 1;
  return 1 - ease;
}

/** Recoil share (0..1) right after a swept hand hits its stop: a quick bounce back and return. */
export function stopRecoil(x: number): number {
  const P = SWEEP_HOPS + 2;
  const c = ((x % P) + P) % P;
  const fr = c - SWEEP_HOPS;
  return fr >= 0 && fr < 0.3 ? Math.sin((Math.PI * fr) / 0.3) : 0;
}

/**
 * RoPE (and YaRN when `yarnScale` is given): a row of upright clay rings on a bone plinth, one per
 * frequency band, the fastest (smallest) on the left as in the micro view. Each ring has a navy
 * hand and a cream ball that hop forward by θ_i per token, so the left ring spins quickly and the
 * right one barely creeps. With `rotaryPct` < 1 only the first bands rotate; the rest are idle
 * pass-through rings whose hands never move. YaRN tints each ring by its NTK-by-parts ramp (rose
 * untouched → violet interpolated, slowed by 1/s), adds rim ticks spaced by the effective
 * wavelength and a gold attention-temperature collar on the plinth (height ∝ 0.1·ln s).
 *
 * YaRN also fills, inside each ring, a thick band over the angular range training saw at
 * `originalContext` (`seen-arcs`, teal: the whole ring when the pair turns at least once, a sector
 * of 2π·r otherwise) and, on those slow rings, a coral band over the range an unscaled hand would
 * reach at the extended context (`ood-arcs`, out to 2π·s·r). On those rings the hand follows one
 * sweep through the extended context (`stopSweep`): interpolated by 1/s, it runs into a dark teal
 * stop at the end of the teal band (`seen-stops`), recoils a little and dwells there; on 'high' a
 * translucent violet ghost hand at the original frequency glides on into the coral.
 */
export function buildRotary(params: Params, theme: Theme, ctx: VisualBuildContext, yarnScale: number | null = null): VisualHandle {
  const kit = createKit(theme, ctx, yarnScale !== null ? 'yarn' : 'rope');
  const theta = num(params, 'theta', 10000, 2, 1e9);
  const isYarn = yarnScale !== null;
  const s = Math.max(1, yarnScale ?? 1);
  const N = kit.low ? 3 : 4;
  const active = Math.max(1, Math.round(N * num(params, 'rotaryPct', 1, 0.05, 1)));
  const base = ropeTurns(N, theta);
  // scaleFactor 1 means no interpolation: every band keeps its original frequency (γ = 1).
  const gamma = isYarn && s > 1
    ? yarnGamma(N, theta, num(params, 'originalContext', 4096, 64, 1e7), ctx.config.model.headDim || 128)
    : base.map(() => 1);
  const turns = base.map((f, i) => (i < active ? f * (gamma[i] + (1 - gamma[i]) / s) : 0));
  // Turns over the original context; rings with r < 1 follow the context sweep (YaRN only).
  const rTurns = isYarn ? yarnTurns(N, theta, num(params, 'originalContext', 4096, 64, 1e7), ctx.config.model.headDim || 128) : base.map(() => Infinity);
  const sweepRing = rTurns.map((r, i) => isYarn && i < active && r < 1);
  const effTurns = rTurns.map((r, i) => (sweepRing[i] ? r * (s * gamma[i] + 1 - gamma[i]) : 0));

  const PH = 0.22;
  const top = FLOOR + PH;
  // Ring 0 (fastest) is the smallest, on the left; the slowest band is the largest, on the right.
  const R = Array.from({ length: N }, (_, i) => 0.3 + (0.38 * i) / Math.max(1, N - 1));
  const gap = 0.2;
  const widths = R.map((r) => 2 * r + 0.13);
  const total = widths.reduce((sum, w) => sum + w, 0) + gap * (N - 1);
  kit.root.add(plinth(kit, total + 0.5, PH, 1.5, FLOOR, CLAY.bone, 0.1, 'rope-plinth'));
  if (isYarn && s > 1) {
    // √t = 0.1·ln s + 1: a gold band around the plinth, taller for a larger scale factor.
    const hc = Math.min(PH * 0.9, 0.04 + 0.4 * 0.1 * Math.log(s));
    const collar = clayMesh(kit, roundedBoxGeo(kit, total + 0.58, hc, 1.58, Math.min(0.04, hc * 0.4)), theme.accent.gold, { roughness: 0.6 }, 'temperature-collar');
    collar.position.y = FLOOR + PH / 2;
    kit.root.add(collar);
  }
  let x = -total / 2;
  const cx: number[] = new Array(N), cy: number[] = new Array(N);
  const pink = new Color(theme.slot.posenc), idle = new Color(CLAY_IDLE), tmp = new Color();
  const cradle = roundedBoxGeo(kit, 0.5, 0.16, 0.42, 0.06);
  const cradles = instanced(kit, cradle, clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), N, 'ring-cradles');
  kit.root.add(cradles);
  for (let i = 0; i < N; i++) {
    cx[i] = x + widths[i] / 2;
    x += widths[i] + gap;
    cy[i] = top + 0.1 + R[i];
    const color = i >= active ? idle : isYarn ? yarnTint(theme, gamma[i], tmp) : pink;
    const ring = clayMesh(kit, kit.bag.add(new TorusGeometry(R[i], 0.065, kit.seg(14, 8), kit.seg(64, 32))), color, { roughness: 0.65 }, `rotary-ring-${i}`);
    ring.position.set(cx[i], cy[i], 0);
    kit.root.add(ring);
    setTRS(cradles, i, cx[i], top + 0.06, 0);
  }
  commit(cradles);

  if (isYarn) {
    // Rim ticks, spaced by the effective wavelength: dense on untouched rings, sparse once slowed.
    const counts = gamma.map((g, i) => (i < active ? Math.min(16, Math.max(4, Math.round(16 * (g + (1 - g) / s) * (kit.low ? 0.6 : 1)))) : 0));
    const totalTicks = counts.reduce((sum, c) => sum + c, 0);
    if (totalTicks > 0) {
      const ticks = instanced(kit, roundedBoxGeo(kit, 0.1, 0.035, 0.08, 0.012), clayMat(kit, CLAY.navy, { roughness: 0.7 }), totalTicks, 'rim-ticks');
      let k = 0;
      for (let i = 0; i < N; i++)
        for (let j = 0; j < counts[i]; j++) {
          const a = Math.PI / 2 + (j / counts[i]) * Math.PI * 2;
          const rr = R[i] + 0.085;
          setTRS(ticks, k++, cx[i] + Math.cos(a) * rr, cy[i] + Math.sin(a) * rr, 0, 0, 0, a);
        }
      commit(ticks);
      kit.root.add(ticks);
    }
  }

  // Swept rings: the hand's recoil (radians) when it hits the stop at the end of its teal band.
  const recoil = R.map((_, i) => (sweepRing[i] ? Math.min(BAND_RECOIL, 0.25 * Math.PI * 2 * Math.min(1, rTurns[i])) : 0));
  if (isYarn) {
    // Seen-in-training range inside each ring (a filled teal band), from 12 o'clock clockwise; the
    // coral band beyond it is where an unscaled slow hand would run at the extended context. On the
    // swept rings a dark teal stop closes the seen band: the interpolated hand runs into it.
    const seenMat = clayMat(kit, theme.accent.teal, { roughness: 0.7 });
    const oodMat = clayMat(kit, theme.accent.coral, { roughness: 0.7 });
    const seen = new Group();
    seen.name = 'seen-arcs';
    const ood = new Group();
    ood.name = 'ood-arcs';
    const nStops = sweepRing.filter((b) => b).length;
    const stops = nStops ? instanced(kit, roundedBoxGeo(kit, 1, 0.07, 0.12, 0.025), clayMat(kit, new Color(theme.accent.teal).lerp(new Color(CLAY.navy), 0.55), { roughness: 0.7 }), nStops, 'seen-stops') : null;
    let k = 0;
    for (let i = 0; i < active; i++) {
      const [rIn, rOut] = bandRadii(R[i]);
      const a0 = Math.max(0.04, Math.PI * 2 * Math.min(1, rTurns[i]));
      const seenArc = new Mesh(bandGeo(kit, rIn, rOut, Math.PI / 2 - a0, a0), seenMat);
      seenArc.name = `seen-arc-${i}`;
      seenArc.position.set(cx[i], cy[i], -0.01);
      seen.add(seenArc);
      const a1 = Math.PI * 2 * Math.min(1, rTurns[i] * s);
      if (rTurns[i] < 1 && a1 - a0 > 0.02) {
        const o = new Mesh(bandGeo(kit, rIn, rOut, Math.PI / 2 - a1, a1 - a0), oodMat);
        o.name = `ood-arc-${i}`;
        o.position.set(cx[i], cy[i], -0.01);
        ood.add(o);
      }
      if (stops && sweepRing[i]) {
        // Just past the arc end, so the hand comes to rest against its face.
        const rm = (rIn + rOut) / 2;
        const phi = Math.PI / 2 - a0 - 0.055 / rm;
        setTRS(stops, k++, cx[i] + Math.cos(phi) * rm, cy[i] + Math.sin(phi) * rm, 0.0, 0, 0, phi, rOut - rIn + 0.05, 1, 1);
      }
    }
    kit.root.add(seen);
    if (ood.children.length) kit.root.add(ood);
    if (stops) {
      commit(stops);
      kit.root.add(stops);
    }
  }
  // Ghost hands (YaRN, 'high'): the original frequency on the swept rings, running past the teal arc.
  let ghosts: InstancedMesh | null = null;
  if (isYarn && s > 1 && !kit.low && sweepRing.some((b) => b)) {
    ghosts = instanced(kit, roundedBoxGeo(kit, 1, 0.04, 0.04, 0.015), clayMat(kit, theme.accent.violet, { opacity: 0.5, roughness: 0.7 }), N, 'ghost-hands');
    kit.root.add(ghosts);
  }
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
      // One token per hop; each ring advances by its own θ_i (in turns). Idle rings stay at 12 o'clock.
      // Reduced motion: hands hold still, the swept YaRN rings at the end of the extended context.
      const still = reducedMotion();
      const tok = still ? 2 : stepEase(a.flow * 1.5);
      const hop = still ? 0 : gaussBump(wrap01(a.flow * 1.5) - 0.78, 60);
      // Swept rings: the real hand runs into the stop (accelerating, then a small recoil) and
      // dwells there; the ghost glides on at the original frequency.
      const u = still ? 1 : stopSweep(a.flow * 1.5, true);
      const ug = still ? 1 : stopSweep(a.flow * 1.5, false);
      const bump = still ? 0 : stopRecoil(a.flow * 1.5);
      phaseClay(a, pc);
      for (let i = 0; i < N; i++) {
        const on = i < active;
        const ang = Math.PI / 2 - (sweepRing[i] ? u * effTurns[i] * Math.PI * 2 - bump * recoil[i] : tok * turns[i] * Math.PI * 2);
        if (ghosts) {
          // Unscaled: θ_i·m runs to s·r turns at the end of the extended context.
          const ga = Math.PI / 2 - ug * rTurns[i] * s * Math.PI * 2;
          const gl = R[i] - 0.16;
          const show = sweepRing[i] ? 1 : 0;
          setTRS(ghosts, i, cx[i] + (Math.cos(ga) * gl) / 2, cy[i] + (Math.sin(ga) * gl) / 2, 0.035, 0, 0, ga, gl * show, show, show);
        }
        const bx = Math.cos(ang) * R[i], by = Math.sin(ang) * R[i];
        const len = R[i] - 0.1;
        setTRS(hands, i, cx[i] + (bx * len) / (2 * R[i]), cy[i] + (by * len) / (2 * R[i]), 0.05, 0, 0, ang, len, 1, 1);
        const lift = on ? hop * a.activity : 0;
        setTRS(balls, i, cx[i] + bx, cy[i] + by, 0.02, 0, 0, 0, 1 + 0.18 * lift);
        setColor(balls, i, on ? tmp.copy(cream).lerp(pc, 0.35 * lift) : idle);
      }
      commit(hands);
      commit(balls, true);
      if (ghosts) commit(ghosts);
    },
  });
}

/**
 * ALiBi: one staircase of clay cubes per head on a terraced bone tray. Cube height is the score
 * kept at that query–key distance once the bias is added, 1 − m_h·d, falling linearly as the
 * penalty grows at the head's slope m_h = 2^(−slopeBase·h/H), so the
 * steep heads (front, coral) drop off quickly and the shallow heads (back, amber, raised) stay
 * tall. A cream ball per head hops down its staircase as tokens stream in.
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

/** Segments per learned-absolute position stack on 'high' ('low' draws 3). */
export const LEARNED_SEGMENTS = 4;

/** Index of tile (query i, key j ≤ i) in the NoPE causal field. */
export const nopeTile = (i: number, j: number) => (i * (i + 1)) / 2 + j;

/**
 * NoPE: deliberately empty. The causal mask, built in the ALiBi staircase's footprint language but
 * with slope 0: a lower-triangular field of flat, equal-height ice tiles on terraced bone rows
 * (`nope-mask-tiles`; query i along x, keys j ≤ i running back in z, so later queries reach
 * further back), with a row of identical, unmarked cream tokens along the query edge in front. As
 * the current query steps along, its strip lights: every earlier key, all equally, no decay,
 * because nothing is added to the scores. That mask is the only cue to order the model gets. No
 * parameters, so nothing takes a gradient tint on backward. Reduced motion holds the last query
 * lit (the full row).
 */
export function buildNope(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'nope');
  const PH = 0.22;
  const top = FLOOR + PH;
  kit.root.add(plinth(kit, 4.6, PH, 2.2, FLOOR, CLAY.bone, 0.1, 'nope-plinth'));
  const L = kit.low ? 5 : 6;
  const pitchX = 0.6, pitchZ = 0.25, rise = 0.08, TILE_H = 0.07, LIT_LIFT = 0.05;
  const x0 = -((L - 1) * pitchX) / 2;
  const zKey = (j: number) => 0.4 - j * pitchZ;
  const rowY = (j: number) => top + j * rise;
  // Bone terraces under the key rows, back rows raised so the triangle reads from the low camera.
  const terraces = instanced(kit, roundedBoxGeo(kit, L * pitchX + 0.2, 1, pitchZ, 0.04), clayMat(kit, CLAY.boneLight, { roughness: 0.85 }), L, 'nope-terraces');
  for (let j = 0; j < L; j++) {
    const hh = Math.max(0.02, j * rise);
    setTRS(terraces, j, 0, top + hh / 2 - 0.01, zKey(j), 0, 0, 0, 1, hh + 0.02, 1);
  }
  commit(terraces);
  kit.root.add(terraces);
  const n = (L * (L + 1)) / 2;
  const tiles = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), instanceClay(kit, { roughness: 0.8 }), n, 'nope-mask-tiles');
  kit.root.add(tiles);
  const tokens = instanced(kit, ballGeo(kit, 0.13), clayMat(kit, CLAY.cream, { roughness: 0.6 }), L, 'nope-tokens');
  kit.root.add(tokens);
  const rest = new Color(theme.accent.ice).lerp(new Color(CLAY.slate), 0.15);
  const lit = new Color(CLAY.cream).lerp(new Color(theme.accent.ice), 0.15);
  const tmp = new Color();
  const amt = new Float32Array(L);
  const tokY = top + 0.13;
  const tokZ = zKey(0) + pitchZ / 2 + 0.2;
  const layout = () => {
    for (let i = 0; i < L; i++) {
      const k = amt[i];
      tmp.copy(rest).lerp(lit, k);
      for (let j = 0; j <= i; j++) {
        const t = nopeTile(i, j);
        setTRS(tiles, t, x0 + i * pitchX, rowY(j) + TILE_H / 2 + LIT_LIFT * k, zKey(j), 0, 0, 0, pitchX * 0.82, TILE_H, pitchZ * 0.78);
        setColor(tiles, t, tmp);
      }
      setTRS(tokens, i, x0 + i * pitchX, tokY + 0.1 * k, tokZ);
    }
    commit(tiles, true);
    commit(tokens);
  };
  layout();
  return finishKit(kit, {
    radius: 2.5,
    halo: { radius: 2.6, y: FLOOR + 0.02, color: theme.accent.ice },
    update(a) {
      // The current query hops along the token row; its whole strip lights at once, then the next.
      const s = reducedMotion() ? L - 1 : stepEase(wrap01(a.flow * 0.25) * L, 0.5);
      const cur = Math.min(L - 1, Math.floor(s)), f = s - cur;
      amt.fill(0);
      amt[cur] = 1 - f;
      if (f > 0) amt[(cur + 1) % L] = f;
      layout();
    },
  });
}

/**
 * How many of `slots` evenly spread table slots (positions 0 … maxPos) a seqLen-long sequence uses:
 * slot p covers positions [p·maxPos/slots, (p+1)·maxPos/slots). All of them when seqLen ≥ maxPos
 * (or unknown), at least one.
 */
export function usedPositions(slots: number, seqLen: number, maxPos: number): number {
  if (!(seqLen > 0) || seqLen >= maxPos) return slots;
  return Math.max(1, Math.min(slots, Math.ceil((seqLen / maxPos) * slots - 1e-9)));
}

/**
 * Learned absolute: a xylophone of clay stacks, one per trained position (count ∝ log max
 * positions), closed on the right by a chunky navy L_max end-stop. Each position is a vector, so
 * each stack is one row of the position table cut short: SEG coloured segments (`pos-segments`,
 * position-major), height ∝ |value|, rose for positive and cyan for negative values as in the
 * close-up's pegboard. A cream token ball hops from stack to stack; the current stack lifts, and on
 * forward the token lands on it and takes its strongest segment's colour (the position row is added
 * to the token embedding), fading back to cream between hops and outside forward. When the training
 * sequence is longer than the table, the stop turns coral, one or two ghost positions stand beyond
 * it (positions with no embedding) and the ball slams into the stop instead of resting on the last
 * stack.
 *
 * When the training sequence is shorter than the table, the stacks past seqLen (`usedPositions`)
 * are never looked up and never receive gradient: they stand idle grey, the ball only walks the
 * used stacks, and on backward only the used stacks take the gradient tint (every position < seqLen
 * is in every sequence, so they all get one).
 */
export function buildLearnedAbsolute(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'learned-absolute');
  const seqLen = ctx.config.training.seqLen || 0;
  const maxPos = numAny(params, ['maxPositions', 'maxPos', 'maxSeqLen'], seqLen || 4096, 16, 1e7);
  const overflow = seqLen > maxPos;
  const ghosts = overflow ? (seqLen >= 2 * maxPos ? 2 : 1) : 0;
  const P = Math.round(Math.min(10, Math.max(5, Math.log2(maxPos) - 4)));
  const U = usedPositions(P, seqLen, maxPos);
  const rand = seeded('learned-abs');
  const PH = 0.22;
  const top = FLOOR + PH;
  kit.root.add(plinth(kit, 5.4, PH, 1.8, FLOOR, CLAY.bone, 0.1, 'learned-plinth'));
  const SPAN = 3.6, LEFT = -2.4;
  const pitch = SPAN / P;
  const w = pitch * 0.78;
  const x0 = LEFT + pitch / 2;
  const wallX = LEFT + SPAN + 0.14;
  // Two navy rails under the stacks, as on a xylophone frame.
  const rails = instanced(kit, roundedBoxGeo(kit, SPAN + 0.3, 0.1, 0.12, 0.04), clayMat(kit, CLAY.navy, { roughness: 0.7 }), 2, 'learned-rails');
  setTRS(rails, 0, LEFT + SPAN / 2, top + 0.05, 0.42);
  setTRS(rails, 1, LEFT + SPAN / 2, top + 0.05, -0.42);
  commit(rails);
  kit.root.add(rails);
  // L_max end-stop: coral when the sequence runs past the table.
  const wallH = 1.65;
  const wall = clayMesh(kit, roundedBoxGeo(kit, 0.22, wallH, 1.3, 0.07), overflow ? theme.accent.coral : CLAY.navy, { roughness: 0.7 }, 'lmax-stop');
  wall.position.set(wallX, top + wallH / 2, 0);
  kit.root.add(wall);
  const SEG = kit.low ? 3 : LEARNED_SEGMENTS;
  const GAP = 0.03;
  const segs = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.06), instanceClay(kit, { roughness: 0.75 }), P * SEG, 'pos-segments');
  /** Segment heights (position-major) and each stack's total height including the gaps. */
  const SH = new Float32Array(P * SEG);
  const H = new Float32Array(P);
  const colors: Color[] = [];
  /** The colour each position adds to the token: its strongest (tallest) segment. */
  const tokCol: Color[] = [];
  const rose = new Color(theme.accent.rose), cyan = new Color(theme.accent.cyan), violet = new Color(theme.accent.violet);
  const unit = (4 / SEG) * 0.18;
  for (let p = 0; p < P; p++) {
    let tallest = 0;
    H[p] = GAP * (SEG - 1);
    for (let d = 0; d < SEG; d++) {
      const v = rand() * 2 - 1;
      const i = p * SEG + d;
      SH[i] = (4 / SEG) * 0.1 + unit * Math.abs(v);
      H[p] += SH[i];
      colors.push(new Color().copy(violet).lerp(v > 0 ? rose : cyan, 0.45 + 0.55 * Math.abs(v)));
      if (SH[i] > SH[p * SEG + tallest]) tallest = d;
    }
    tokCol.push(colors[p * SEG + tallest].clone());
  }
  kit.root.add(segs);
  if (ghosts > 0) {
    // Positions past L_max: see-through stubs with no learned value behind the wall.
    const gp = Math.min(pitch, 0.5);
    const g = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.1), clayMat(kit, new Color(theme.accent.coral).lerp(new Color(CLAY.bone), 0.4), { opacity: 0.4, roughness: 0.8 }), ghosts, 'overflow-ghosts');
    for (let k = 0; k < ghosts; k++) {
      const gh = 0.5 - 0.15 * k;
      setTRS(g, k, wallX + 0.11 + 0.1 + gp * (k + 0.5), top + 0.1 + gh / 2, 0, 0, 0, 0, gp * 0.78, gh, 1.1);
    }
    commit(g);
    kit.root.add(g);
  }
  const ball = instanced(kit, ballGeo(kit, Math.min(0.14, w * 0.35)), instanceClay(kit, { roughness: 0.6 }), 1, 'learned-ball');
  kit.root.add(ball);
  const br = Math.min(0.14, w * 0.35);
  const tmp = new Color(), cream = new Color(CLAY.cream), idle = new Color(CLAY_IDLE), backCol = new Color(theme.phase.backward);
  // Stacks past seqLen: never trained at this sequence length.
  for (let i = U * SEG; i < P * SEG; i++) colors[i].lerp(idle, 0.7);
  let grad = 0, tint = 0;
  const placeStacks = (cur: number, f: number) => {
    for (let p = 0; p < P; p++) {
      const used = p < U;
      const lift = !used ? 0 : p === cur ? 0.12 * (1 - f) : p === cur + 1 && p < U ? 0.12 * f : 0;
      let y = top + 0.1 + lift;
      for (let d = 0; d < SEG; d++) {
        const i = p * SEG + d;
        setTRS(segs, i, x0 + p * pitch, y + SH[i] / 2, 0, 0, 0, 0, w, SH[i], 1.1);
        y += SH[i] + GAP;
        tmp.copy(colors[i]);
        if (used) tmp.lerp(backCol, 0.4 * grad);
        setColor(segs, i, tmp);
      }
    }
    commit(segs, true);
  };
  placeStacks(0, 0);
  return finishKit(kit, {
    radius: 2.8,
    halo: { radius: 2.9, y: FLOOR + 0.02, color: theme.accent.rose },
    update(a) {
      const still = reducedMotion();
      const s = still ? 0 : stepEase(wrap01(a.flow * 0.2) * U, 0.5);
      const cur = Math.min(U - 1, Math.floor(s)), f = s - cur;
      const ease = still ? 1 : Math.min(1, a.dt * 6);
      grad += ((a.phase === 'backward' ? 1 : a.phase === 'sync' ? 1 - a.phaseT : 0) - grad) * ease;
      tint += ((a.phase === 'forward' ? 1 : 0) - tint) * ease;
      placeStacks(cur, f);
      const y0 = top + 0.22 + H[cur];
      if (cur === U - 1 && overflow) {
        // The hop past the last bar hits the stop and bounces back.
        const reach = Math.sin(Math.PI * f);
        const xb = x0 + cur * pitch;
        setTRS(ball, 0, xb + (wallX - 0.11 - br - xb) * reach, y0 + br + reach * 0.3, 0);
        wall.position.x = wallX + 0.05 * gaussBump(f - 0.5, 40);
      } else {
        const nx = Math.min(U - 1, cur + 1);
        const y1 = top + 0.22 + H[nx];
        setTRS(ball, 0, x0 + (cur + (nx > cur ? f : 0)) * pitch, y0 + (y1 - y0) * f + br + Math.sin(Math.PI * f) * 0.3, 0);
        wall.position.x = wallX;
      }
      // The token takes the position's colour as it lands: from the stack it left (fading out over
      // the first half of the hop) to the one it lands on (fading in), cream in between.
      // At the overflow stop it hits the wall, where there is no row to add, and turns cream.
      const land = Math.min(U - 1, cur + 1);
      if (cur === U - 1) tmp.copy(cream).lerp(tokCol[cur], tint * (overflow ? 1 - Math.sin(Math.PI * f) : 1));
      else if (f < 0.5) tmp.copy(cream).lerp(tokCol[cur], tint * (1 - 2 * f));
      else tmp.copy(cream).lerp(tokCol[land], tint * (2 * f - 1));
      setColor(ball, 0, tmp);
      commit(ball, true);
    },
  });
}
