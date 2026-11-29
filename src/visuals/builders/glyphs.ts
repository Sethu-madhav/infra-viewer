import {
  BoxGeometry,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  EdgesGeometry,
  Euler,
  Float32BufferAttribute,
  Group,
  LatheGeometry,
  LineSegments,
  Matrix4,
  Mesh,
  type MeshPhysicalMaterial,
  Shape,
  TorusGeometry,
  Vector2,
  Vector3,
  type InstancedMesh,
} from 'three';
import { reducedMotion } from '@/ui/motion';
import type { Params, Theme, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat, glassMat, lineMat } from '../lib/materials';
import { commit, instanced, setAlong, setColor, setTRS } from '../lib/instancing';
import { mesh } from '../lib/meshes';
import { particleStream } from '../lib/particles';
import { bool, lerp, num, smoothstep, str } from '../lib/params';
import { seeded } from '../lib/rng';
import { CLAY } from '../theme';
import { coreOrb } from './common';
import { CLAY_IDLE, ballGeo, gaussBump, clayMesh, instanceClay, puckGeo, roundPlinth, roundedBoxGeo, slabFromShape } from '../lib/clay';

/**
 * Policy glyphs (precision, optimizer, recompute, parallelism): small clay dioramas on a round bone
 * plinth, sized to the slot's 1.3-unit footprint. The plinth's bottom sits on the halo ring.
 *
 * Glyph envelope: every glyph stays inside y ∈ [−1.15, 2.35], |x| ≤ 1.35, |z| ≤ 1.35 (local) for
 * every parameter value and animation frame, so it sits on its runtime-bench pad, clears its
 * neighbours and the labels, and stays under the camera's sightline to the embedding.
 */
const GLYPH_HALO = { radius: 1.3, y: -1.15 };
const PLINTH_H = 0.16;
const BASE = GLYPH_HALO.y + PLINTH_H; // top of the plinth

function glyphPlinth(kit: Kit, name: string): void {
  kit.root.add(roundPlinth(kit, 1.12, PLINTH_H, GLYPH_HALO.y, CLAY.bone, `${name}-plinth`));
}

/** Thin slate orbit ring (a clay hoop) for moons to ride on. */
function orbitRing(kit: Kit, r: number, tiltX: number, tube = 0.014): Mesh {
  const m = clayMesh(kit, kit.bag.add(new TorusGeometry(r, tube, 6, kit.seg(96, 48))), CLAY.slate, { roughness: 0.8 });
  m.rotation.set(Math.PI / 2 + tiltX, 0, 0);
  kit.root.add(m);
  return m;
}

/** Point on an `orbitRing(r, tilt)` hoop centred at height `cy`, at angle `ang`. */
function onHoop(r: number, tilt: number, cy: number, ang: number): [number, number, number] {
  const x = Math.cos(ang) * r;
  const z = Math.sin(ang) * r;
  return [x, cy - z * Math.sin(tilt), z * Math.cos(tilt)];
}

/** Allocation-free `onHoop`: writes the hoop point into `out`. */
function hoopInto(out: Vector3, r: number, tilt: number, cy: number, ang: number): Vector3 {
  const x = Math.cos(ang) * r;
  const z = Math.sin(ang) * r;
  return out.set(x, cy - z * Math.sin(tilt), z * Math.cos(tilt));
}

/** Deterministic hash in [0, 1) (per training step / per cell), allocation-free. */
export function h01(k: number): number {
  const s = Math.sin(k * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
}

/** Gold FP32 master-weight ring lying on the plinth (or at height `y`). */
function masterRing(kit: Kit, theme: Theme, r: number, y: number, tube = 0.035): Mesh {
  const m = clayMesh(kit, kit.bag.add(new TorusGeometry(r, tube, kit.seg(10, 6), kit.seg(96, 48))), theme.accent.gold, { roughness: 0.6 }, 'master-ring');
  m.rotation.x = Math.PI / 2;
  m.position.y = y;
  kit.root.add(m);
  return m;
}

/** Per-glyph clock that runs `rate`× the visual clock (so a phase can speed the choreography up). */
function phaseClock() {
  let v = 0;
  let last: number | null = null;
  return (a: Anim, rate: number): number => {
    if (last !== null) v += Math.max(0, a.t - last) * rate;
    last = a.t;
    return v;
  };
}

/* ───────────────────────────── Precision ───────────────────────────── */

type Field = 0 | 1 | 2; // sign, exponent, mantissa
interface Cell {
  x: number;
  y: number;
  z: number;
  field: Field;
  /** Mantissa bits TF32 tensor cores drop (FP32 storage, 10-bit mantissa compute). */
  truncated: boolean;
  /** Index within its word (FP8's E4M3 ↔ E5M2 boundary is bit 5). */
  bit: number;
}

/** Field of bit `b` (0 = sign) for an `e`-bit exponent. */
const fieldOf = (b: number, e: number): Field => (b === 0 ? 0 : b <= e ? 1 : 2);

/**
 * Structured IEEE bit-field layout inside the 4×4×4 lattice (two words per format, sign → exponent
 * → mantissa in reading order), so the bit layout reads at a glance instead of random noise:
 * - FP32: two dense 32-bit words, two layers each;
 * - BF16: two 16-bit words on a 3D checkerboard (same 16 gold exponent cells as FP32);
 * - FP8: two 8-bit words, four cells per layer;
 * - NVFP4: two E2M1 nibbles on the cage corners.
 */
function bitLayout(fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4', tf32: boolean): Cell[] {
  const cells: Cell[] = [];
  const put = (x: number, y: number, z: number, bit: number, e: number, truncated = false) => cells.push({ x: x - 1.5, y: y - 1.5, z: z - 1.5, field: fieldOf(bit, e), truncated, bit });
  for (let w = 0; w < 2; w++) {
    if (fmt === 'fp32')
      for (let b = 0; b < 32; b++) {
        const idx = b % 16;
        put(idx % 4, 2 * w + Math.floor(b / 16), Math.floor(idx / 4), b, 8, tf32 && b >= 19);
      }
    else if (fmt === 'bf16')
      for (let b = 0; b < 16; b++) {
        const layer = 2 * w + Math.floor(b / 8);
        const k = b % 8;
        const z = Math.floor(k / 2);
        put(((k % 2) * 2 + ((layer + z) % 2)) % 4, layer, z, b, 8);
      }
    else if (fmt === 'fp8')
      for (let b = 0; b < 8; b++) {
        const layer = 2 * w + Math.floor(b / 4);
        const k = b % 4;
        const o = layer % 2;
        put((k % 2) * 2 + o, layer, Math.floor(k / 2) * 2 + o, b, 4);
      }
    else {
      const corners: [number, number][] = [[0, 0], [3, 0], [3, 3], [0, 3]];
      for (let b = 0; b < 4; b++) put(corners[b][0], w * 3, corners[b][1], b, 2);
    }
  }
  return cells;
}

/**
 * A low-bit float format in "top-binade" code units: values are scaled so the largest binade is
 * [4, 8), so every format shares one rail and only the mantissa width (`m`, ticks per binade 2^m),
 * the smallest normal exponent (`emin`) and the largest finite code (`cmax`) differ.
 * E4M3 max 448 = 7·2⁶, E5M2 max 57344 = 7·2¹³, E2M1 max 6 (OCP FP8 / MX spec).
 */
export interface RailFormat {
  m: number;
  emin: number;
  cmax: number;
}
export const E4M3: RailFormat = { m: 3, emin: -12, cmax: 7 };
export const E5M2: RailFormat = { m: 2, emin: -27, cmax: 7 };
export const E2M1: RailFormat = { m: 1, emin: 0, cmax: 6 };

/** Round-to-nearest onto the format's representable codes (saturating at cmax). Allocation-free. */
export function quantizeCode(c: number, f: RailFormat): number {
  if (!(c > 0)) return 0;
  if (c >= f.cmax) return f.cmax;
  const e = Math.max(f.emin, Math.floor(Math.log2(c)));
  const step = Math.pow(2, e - f.m);
  return Math.min(f.cmax, Math.round(c / step) * step);
}

/**
 * Representable codes drawn as ticks (largest first, down to where neighbours would sit closer than
 * `minStep` code units) and the code below which the ticks merge into a dense comb.
 */
export function railCodes(f: RailFormat, minStep: number): { codes: number[]; combTo: number } {
  const codes: number[] = [];
  const per = Math.pow(2, f.m);
  for (let e = 2; e >= f.emin; e--) {
    const step = Math.pow(2, e - f.m);
    if (step < minStep) return { codes, combTo: Math.pow(2, e + 1) };
    for (let j = per - 1; j >= 0; j--) {
      const v = (per + j) * step;
      if (v <= f.cmax + 1e-9) codes.push(v);
    }
  }
  // Reached the subnormals: uniform spacing 2^(emin−m) down to zero.
  const sub = Math.pow(2, f.emin - f.m);
  if (sub < minStep) return { codes, combTo: Math.pow(2, f.emin) };
  for (let j = per - 1; j >= 0; j--) codes.push(j * sub);
  return { codes, combTo: 0 };
}

/** Rail geometry (glyph-local): the quantiser stands on a stem above the bit lattice. */
const RAIL_Y = 1.62;
const RAIL_X0 = -0.9;
const RAIL_X1 = 0.9;
const RAIL_H = 0.045;
/** Ticks closer than this (world units, at full scale) merge into the comb. */
const TICK_MIN = 0.03;
/** BF16 rail: one tick per BF16 ULP around the weight, this many ULPs across. */
const ULP_SPAN = 6;
/** BF16 rail: an optimizer update of this many ULPs per step (below half an ULP → lost in BF16). */
const ULP_UPDATE = 0.3;
/** Per-step block amax (rail fraction, 0.3..0.92) of the tensor the quantiser bead belongs to. */
export const railAmax = (k: number): number => 0.3 + 0.62 * h01(k * 0.731 + 5.1);

/**
 * Precision: a lattice of clay bit-cubes laid out as the format's real bit fields (sign magenta /
 * exponent gold / mantissa cyan), two words per format. A dial on the plinth paints the active bits
 * of 32; mixed-precision formats add the gold FP32 master-weight ring.
 * - FP32: with TF32 the 13 trailing mantissa bits of each word recess into unpainted clay (19/32
 *   active) and the matmul wave runs twice as fast.
 * - BF16: FP32 gradient accumulation adds a coral ring that swells in backward / sync.
 * - FP8: E4M3 in forward flips to E5M2 in backward (one mantissa bit per word turns exponent); the
 *   scaling recipe shows as one tensor orb, eight block studs or four MX brackets; the activation
 *   cache wafer is thin FP8 or a thicker BF16 slab.
 * - NVFP4: eight E2M1 shards, E4M3 micro-block scales under an FP32 tensor-scale apex, a BF16 cap
 *   for the high-precision layers, an optional Hadamard frame that twists 45° in backward, and
 *   stochastic-rounding pips that dither the shards in backward.
 * - Quantiser rail (above the lattice): FP8 / NVFP4 draw the format's representable codes (finer
 *   E4M3 in forward, coarser E5M2 in backward, eight E2M1 codes); a cream true value snaps to the
 *   nearest code (coral rounding error) against an amber scale stop at the tensor / block amax.
 *   Tensorwise delayed scaling sets the stop from the amax history, so a new spike clips at it
 *   until the next step rescales; MXFP8 rounds the stop up to a power of two. BF16 instead shows
 *   the master-weight story: one tick per BF16 ULP, a gold FP32 master accumulating 0.3-ULP
 *   updates and a BF16 bead that only moves when the master crosses half an ULP, while a grey
 *   "no master" cube keeps rounding each update away. FP32 shows a continuous comb.
 */
export function buildPrecision(params: Params, theme: Theme, ctx: VisualBuildContext, fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4'): VisualHandle {
  const kit = createKit(theme, ctx, `precision-${fmt}`);
  const bits = fmt === 'fp32' ? 32 : fmt === 'bf16' ? 16 : fmt === 'fp8' ? 8 : 4;
  const tf32Param = bool(params, 'tf32', true);
  const tf32 = fmt === 'fp32' && (ctx.sim ? ctx.sim.context.numerics?.computeDtype === 'tf32' : tf32Param);
  const layout = bitLayout(fmt, tf32);
  const n = layout.length;
  const spacing = 0.36;
  const cellSize = fmt === 'fp32' ? 0.3 : fmt === 'bf16' ? 0.27 : fmt === 'fp8' ? 0.22 : 0.26;
  const tall = fmt === 'nvfp4' ? 1.3 : 1;
  const waveRate = tf32 ? 2 : 1;
  glyphPlinth(kit, 'precision');

  const cells = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.7 }), n, 'bit-cells');
  const paint = [new Color(theme.accent.magenta), new Color(theme.accent.gold), new Color(theme.accent.cyan)];
  const idle = new Color(CLAY_IDLE);
  let e5m2 = false;
  const paintCells = () => {
    for (let k = 0; k < n; k++) {
      const c = layout[k];
      const f = fmt === 'fp8' && e5m2 && c.bit === 5 ? 1 : c.field;
      setColor(cells, k, c.truncated ? idle : paint[f]);
    }
    commit(cells, true);
  };
  paintCells();
  cells.userData.truncated = layout.filter((c) => c.truncated).length;

  const lattice = new Group();
  lattice.name = 'bit-lattice';
  lattice.position.y = BASE + 0.3 + 2 * spacing;
  lattice.userData.waveRate = waveRate;
  // The Hadamard twist turns the data (cells + frame), not the cage or scales.
  const twist = new Group();
  twist.name = 'hadamard-twist';
  twist.add(cells);
  lattice.add(twist);
  // Hairline cage, ink on light stages: reads like the HUD's rules rather than a glowing wire.
  const cageSize = 4 * spacing + 0.06;
  const e = cageSize / 2;
  lattice.add(new LineSegments(kit.bag.add(new EdgesGeometry(kit.bag.add(new BoxGeometry(cageSize, cageSize, cageSize)))), lineMat(kit, CLAY.ink, 1, 0.3)));
  kit.root.add(lattice);

  // Bit-width dial: a painted arc for the active bits of 32, the remaining storage rim in clay.
  const active = fmt === 'fp32' ? (tf32 ? 19 : 32) : bits;
  const frac = active / 32;
  const arcR = 0.92;
  const arc = clayMesh(kit, kit.bag.add(new TorusGeometry(arcR, 0.05, kit.seg(10, 6), kit.seg(96, 48), frac * Math.PI * 2)), theme.slot.precision, { roughness: 0.65 }, 'bit-dial');
  arc.rotation.x = -Math.PI / 2;
  arc.position.y = BASE + 0.05;
  kit.root.add(arc);
  if (frac < 1) {
    const rest = clayMesh(kit, kit.bag.add(new TorusGeometry(arcR, 0.035, kit.seg(8, 6), kit.seg(96, 48), (1 - frac) * Math.PI * 2)), CLAY_IDLE, { roughness: 0.85 }, 'bit-dial-rest');
    rest.rotation.set(-Math.PI / 2, 0, frac * Math.PI * 2);
    rest.position.y = BASE + 0.035;
    kit.root.add(rest);
  }

  const master = fmt === 'fp32' ? null : masterRing(kit, theme, 1.04, BASE + 0.035);
  let gradRing: Mesh | null = null;
  if (fmt === 'bf16' && bool(params, 'fp32Grads', false)) {
    gradRing = clayMesh(kit, kit.bag.add(new TorusGeometry(0.8, 0.03, kit.seg(10, 6), kit.seg(96, 48))), theme.accent.coral, { roughness: 0.6 }, 'fp32-grad-ring');
    gradRing.rotation.x = Math.PI / 2;
    gradRing.position.y = BASE + 0.03;
    kit.root.add(gradRing);
  }

  const recipe = fmt === 'fp8' ? str(params, 'recipe', 'tensorwise') : fmt === 'nvfp4' ? 'nvfp4' : 'none';
  /** Top of whatever crowns the lattice on its axis (local to the lattice). */
  let crown = e;
  if (fmt === 'fp8') {
    const amber = clayMat(kit, theme.accent.amber, { roughness: 0.6 });
    let marks: InstancedMesh;
    if (recipe === 'blockwise') {
      // DeepSeek-V3 fine-grained scaling: one amax per 1×128 / 128×128 tile → a stud per sub-block.
      marks = instanced(kit, roundedBoxGeo(kit, 0.07, 0.07, 0.07, 0.02), amber, 8, 'scale-markers');
      for (let i = 0; i < 8; i++) setTRS(marks, i, (i & 1 ? 1 : -1) * spacing, (i & 2 ? 1 : -1) * spacing, (i & 4 ? 1 : -1) * spacing);
    } else if (recipe === 'mxfp8') {
      // Blackwell MX: hardware E8M0 micro-scales, clamped along the cage's vertical edges.
      marks = instanced(kit, roundedBoxGeo(kit, 0.09, 0.5, 0.09, 0.03), clayMat(kit, theme.accent.cyan, { roughness: 0.6 }), 4, 'scale-markers');
      for (let i = 0; i < 4; i++) setTRS(marks, i, i % 2 ? e : -e, 0, i < 2 ? e : -e);
    } else {
      // Per-tensor delayed scaling: one amax-history orb crowning the cage.
      marks = instanced(kit, ballGeo(kit, 0.1), amber, 1, 'scale-markers');
      setTRS(marks, 0, 0, e + 0.14, 0);
      crown = e + 0.24;
    }
    commit(marks);
    lattice.add(marks);
    const fp8Act = bool(params, 'fp8Activations', false);
    const wafer = clayMesh(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), fp8Act ? theme.accent.cyan : theme.accent.cobalt, { roughness: 0.7 }, 'act-cache');
    const h = fp8Act ? 0.05 : 0.1;
    wafer.scale.set(0.56, h, 0.32);
    wafer.position.set(0, BASE + h / 2, 0.6);
    kit.root.add(wafer);
  }

  let frame: InstancedMesh | null = null;
  const hadamard = fmt === 'nvfp4' && bool(params, 'hadamard', true);
  const sr = fmt === 'nvfp4' && bool(params, 'stochasticRounding', true);
  if (fmt === 'nvfp4') {
    // Two-level scaling x = s_tensor · s_block · q: E4M3 block scales low, the FP32 tensor scale on top.
    const sc = instanced(kit, ballGeo(kit, 0.08), clayMat(kit, theme.accent.amber, { roughness: 0.6 }), 4, 'block-scales');
    for (let i = 0; i < 4; i++) setTRS(sc, i, i % 2 ? e : -e, -e, i < 2 ? e : -e);
    commit(sc);
    lattice.add(sc);
    const pct = num(params, 'bf16LayerPct', 15, 0, 50);
    let top = e;
    if (pct > 0) {
      const t = 0.04 + 0.12 * (pct / 50);
      const cap = clayMesh(kit, roundedBoxGeo(kit, 1.4, t, 1.4, Math.min(0.02, t * 0.4)), theme.accent.cobalt, { roughness: 0.65 }, 'bf16-cap');
      cap.position.y = e + 0.03 + t / 2;
      lattice.add(cap);
      top = e + 0.03 + t;
    }
    const apex = clayMesh(kit, ballGeo(kit, 0.1), theme.accent.gold, { roughness: 0.55 }, 'tensor-scale');
    apex.position.y = top + 0.14;
    crown = top + 0.24;
    const stem = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.02, 0.02, 0.06, 8)), CLAY.navy, { roughness: 0.7 });
    stem.position.y = top + 0.03;
    lattice.add(apex, stem);
    if (hadamard) {
      // Cross-braced gimbal: an X on each vertical face (the H₁₆ rotation of the Wgrad GEMM).
      const f = e + 0.05;
      frame = instanced(kit, kit.bag.add(new CylinderGeometry(1, 1, 1, kit.seg(8, 6))), clayMat(kit, theme.accent.violet, { roughness: 0.65 }), 8, 'hadamard-frame');
      const len = Math.hypot(2 * f, 2 * f);
      for (let s = 0; s < 4; s++) {
        const ang = (s * Math.PI) / 2;
        const cx = Math.cos(ang) * f, cz = Math.sin(ang) * f;
        const tx = -Math.sin(ang), tz = Math.cos(ang);
        setAlong(frame, s * 2, cx, 0, cz, tx * 2 * f, 2 * f, tz * 2 * f, 0.014, len, 0.014);
        setAlong(frame, s * 2 + 1, cx, 0, cz, -tx * 2 * f, 2 * f, -tz * 2 * f, 0.014, len, 0.014);
      }
      commit(frame);
      twist.add(frame);
    }
    if (sr) {
      const pips = instanced(kit, ballGeo(kit, 0.03), clayMat(kit, CLAY.cream, { roughness: 0.6 }), 12, 'sr-pips');
      for (let i = 0; i < 12; i++) {
        const ang = (i / 12) * Math.PI * 2;
        setTRS(pips, i, Math.cos(ang) * 0.78, BASE + 0.03, Math.sin(ang) * 0.78);
      }
      commit(pips);
      kit.root.add(pips);
    }
  }

  /* Quantiser rail: a ruler on a stem above the lattice showing how values round in this format.
   * - FP32: one continuous comb (every value representable at this scale); the bead never snaps.
   * - BF16: a ULP-scale view. Gold FP32 master bead takes a 0.3-ULP update every step; the BF16
   *   weight cube only ticks when the master crosses half an ULP, while the grey "no master" cube
   *   below the rail rounds every update away and never moves (Micikevicius et al. 2018).
   * - FP8 / NVFP4: ticks at the representable codes (2^m per binade: E4M3 forward, E5M2 backward,
   *   E2M1), the bead snaps to the nearest one (coral bar = rounding error) and the amber stop is the
   *   scaled max. Delayed per-tensor scaling clips a value past the stop until the next step's amax
   *   history rescales; current block / MX / NVFP4 scaling re-fits the grid to each step's amax. */
  const rail = new Group();
  rail.name = 'quant-rail';
  kit.root.add(rail);
  const railTop = RAIL_Y + RAIL_H / 2;
  const W = RAIL_X1 - RAIL_X0;
  const stemBottom = lattice.position.y + crown;
  const stemH = RAIL_Y - RAIL_H / 2 - stemBottom + 0.01;
  const stem = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.018, 0.022, stemH, kit.seg(10, 6))), CLAY.navy, { roughness: 0.7 }, 'rail-stem');
  stem.position.y = stemBottom + stemH / 2;
  rail.add(stem);
  const bar = clayMesh(kit, roundedBoxGeo(kit, 2.0, RAIL_H, 0.1, 0.02), CLAY.boneLight, { roughness: 0.85 }, 'rail-bar');
  bar.position.y = RAIL_Y;
  rail.add(bar);
  const ulpMode = fmt === 'bf16';
  const lowBit = fmt === 'fp8' || fmt === 'nvfp4';
  const fmtFwd = fmt === 'nvfp4' ? E2M1 : E4M3;
  const fmtBwd = fmt === 'nvfp4' ? E2M1 : E5M2;
  const codesOf = (f: RailFormat) => {
    const r = railCodes(f, (TICK_MIN / W) * f.cmax);
    return { codes: Float32Array.from(r.codes), combTo: r.combTo };
  };
  const setFwd = codesOf(fmtFwd);
  const setBwd = fmt === 'fp8' ? codesOf(fmtBwd) : setFwd;
  const tickCount = ulpMode ? ULP_SPAN + 1 : lowBit ? Math.max(setFwd.codes.length, setBwd.codes.length) : 0;
  let ticks: InstancedMesh | null = null;
  if (tickCount) {
    ticks = instanced(kit, roundedBoxGeo(kit, 0.012, 0.07, 0.06, 0.005), clayMat(kit, CLAY.navy, { roughness: 0.7 }), tickCount, 'quant-ticks');
    rail.add(ticks);
  }
  // Comb: where representable values sit too close to draw one by one (the whole rail for FP32).
  const comb = clayMesh(kit, roundedBoxGeo(kit, 1, 0.02, 0.07, 0.008), theme.accent.cyan, { roughness: 0.7 }, 'quant-comb');
  comb.position.y = railTop + 0.01;
  comb.visible = !ulpMode;
  if (fmt === 'fp32') {
    comb.scale.x = W;
    comb.position.x = RAIL_X0 + W / 2;
  }
  rail.add(comb);
  const bead = clayMesh(kit, roundedBoxGeo(kit, 0.075, 0.075, 0.075, 0.02), theme.slot.precision, { roughness: 0.6 }, ulpMode ? 'bf16-weight' : 'quant-bead');
  bead.position.y = railTop + 0.0375;
  rail.add(bead);
  let trueBall: Mesh | null = null, errBar: Mesh | null = null, stop: Mesh | null = null, ghost: Mesh | null = null;
  if (lowBit || ulpMode) {
    trueBall = clayMesh(kit, ballGeo(kit, ulpMode ? 0.045 : 0.034), ulpMode ? theme.accent.gold : CLAY.cream, { roughness: 0.55 }, ulpMode ? 'master-bead' : 'true-value');
    trueBall.position.y = railTop + 0.13;
    rail.add(trueBall);
  }
  if (lowBit) {
    errBar = clayMesh(kit, kit.bag.add(new BoxGeometry(1, 0.018, 0.018)), theme.accent.coral, { roughness: 0.6 }, 'round-error');
    errBar.position.y = railTop + 0.13;
    rail.add(errBar);
    stop = clayMesh(kit, roundedBoxGeo(kit, 0.035, 0.17, 0.11, 0.012), theme.accent.amber, { roughness: 0.6 }, 'scale-stop');
    stop.position.y = railTop + 0.085;
    rail.add(stop);
  }
  if (ulpMode) {
    // The same update applied straight to a BF16 weight (no master): hung under the rail.
    ghost = clayMesh(kit, roundedBoxGeo(kit, 0.065, 0.065, 0.065, 0.018), CLAY_IDLE, { roughness: 0.8 }, 'no-master');
    ghost.position.y = RAIL_Y - RAIL_H / 2 - 0.06;
    rail.add(ghost);
    const hook = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.008, 0.008, 0.03, 6)), CLAY.navy, { roughness: 0.7 });
    hook.position.y = 0.045;
    ghost.add(hook);
    for (let i = 0; i <= ULP_SPAN; i++) setTRS(ticks!, i, RAIL_X0 + (W * i) / ULP_SPAN, railTop + 0.035, 0);
    commit(ticks!);
  }
  const stopMat = stop ? (stop.material as MeshPhysicalMaterial) : null;
  const amberC = new Color(theme.accent.amber), coralC = new Color(theme.accent.coral);
  /** Scaled max (rail fraction) for step k: delayed amax history, E8M0 power of two, or current amax. */
  const stopFor = (k: number): number => {
    if (recipe === 'tensorwise') return Math.max(railAmax(k - 1), railAmax(k - 2), railAmax(k - 3));
    if (recipe === 'mxfp8') return Math.pow(2, Math.ceil(Math.log2(railAmax(k))));
    return railAmax(k);
  };
  let stopDisp = 1;
  let railInit = false;
  let cubeU = 1;
  rail.userData.format = fmt;
  const railX = (frac: number) => RAIL_X0 + W * frac;
  const updateRail = (a: Anim) => {
    const rm = reducedMotion();
    const k = a.stepIndex;
    if (lowBit) {
      const bwdSet = fmt === 'fp8' && e5m2;
      const set = bwdSet ? setBwd : setFwd;
      const f = bwdSet ? fmtBwd : fmtFwd;
      const target = stopFor(k);
      stopDisp = rm || !railInit ? target : stopDisp + (target - stopDisp) * Math.min(1, a.dt * 8);
      railInit = true;
      const nT = set.codes.length;
      for (let i = 0; i < nT; i++) setTRS(ticks!, i, railX((stopDisp * set.codes[i]) / f.cmax), railTop + 0.035, 0);
      ticks!.count = nT;
      commit(ticks!);
      const cw = Math.max(1e-3, (W * stopDisp * set.combTo) / f.cmax);
      comb.visible = set.combTo > 0;
      comb.scale.x = cw;
      comb.position.x = RAIL_X0 + cw / 2;
      const amax = railAmax(k);
      const wob = rm ? 0.6 : 0.55 + 0.45 * Math.sin(a.t * 1.1 + 0.4 * Math.sin(a.t * 2.3));
      const x = amax * wob; // the true value, as a fraction of the rail
      const clipped = recipe === 'tensorwise' && x > target;
      const q = (quantizeCode((Math.min(x, stopDisp) / stopDisp) * f.cmax, f) / f.cmax) * stopDisp;
      bead.position.x = railX(q);
      trueBall!.position.x = railX(x);
      const err = Math.abs(x - q) * W;
      errBar!.visible = err > 0.004;
      errBar!.scale.x = Math.max(1e-3, err);
      errBar!.position.x = railX((x + q) / 2);
      stop!.position.x = railX(stopDisp);
      stopMat!.color.copy(clipped ? coralC : amberC);
      rail.userData.stop = stopDisp;
      rail.userData.clipped = clipped;
      rail.userData.value = x;
      rail.userData.snapped = q;
    } else if (ulpMode) {
      // Updates land in sync; the master accumulates them, the BF16 weight is its rounding.
      const P = rm ? 3.4 : (Math.max(0, k) % 16) + (a.phase === 'sync' ? smoothstep(0.1, 0.8, a.phaseT) : 0);
      const um = 0.6 + ULP_UPDATE * P;
      const target = Math.round(um);
      cubeU = rm || Math.abs(target - cubeU) > 1.5 ? target : cubeU + (target - cubeU) * Math.min(1, a.dt * 10);
      const ghostU = 1 + (!rm && a.phase === 'sync' ? ULP_UPDATE * Math.sin(Math.PI * Math.min(1, Math.max(0, a.phaseT))) : 0);
      trueBall!.position.x = railX(um / ULP_SPAN);
      bead.position.x = railX(cubeU / ULP_SPAN);
      ghost!.position.x = railX(ghostU / ULP_SPAN);
      rail.userData.master = um;
      rail.userData.weight = target;
      rail.userData.noMaster = Math.round(ghostU);
    } else {
      // FP32: 2^23 values per binade, so the value is its own representation.
      bead.position.x = railX(rm ? 0.55 : 0.5 + 0.38 * Math.sin(a.t * 0.7));
    }
  };

  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.precision },
    update(a) {
      lattice.rotation.y = a.t * 0.3;
      if (fmt === 'fp8') {
        // Hybrid FP8: E4M3 activations / weights forward, E5M2 gradients backward.
        const want = a.phase === 'backward' || a.phase === 'sync';
        if (want !== e5m2) {
          e5m2 = want;
          paintCells();
        }
      }
      updateRail(a);
      const tw = hadamard && a.phase === 'backward' ? Math.PI / 4 : 0;
      twist.rotation.y += (tw - twist.rotation.y) * Math.min(1, a.dt * 8);
      const dither = sr && a.phase === 'backward';
      const tick = Math.floor(a.t * 12);
      const w = ((a.t * 0.6 * waveRate) % 1) * 4;
      for (let k = 0; k < n; k++) {
        const c = layout[k];
        const g = gaussBump(c.y + 1.5 - w + 0.5, 3) * (0.3 + 0.7 * a.activity);
        let s = cellSize * (c.truncated ? 0.56 : 1) * (1 + 0.28 * g);
        let jx = 0, jy = 0, jz = 0;
        if (dither) {
          const h = Math.sin((tick + 1) * 12.9898 + k * 78.233) * 43758.5453;
          const r = h - Math.floor(h);
          jx = (r - 0.5) * 0.04;
          jy = (((r * 7.31) % 1) - 0.5) * 0.04;
          jz = (((r * 3.17) % 1) - 0.5) * 0.04;
          s *= 0.94 + 0.12 * r;
        }
        const rot = fmt === 'nvfp4' ? k : 0;
        setTRS(cells, k, c.x * spacing + jx, c.y * spacing + jy, c.z * spacing + jz, rot * 0.4, rot * 0.7, 0, s, s * tall, s);
      }
      commit(cells);
      if (master) master.scale.setScalar(a.phase === 'sync' ? 1 + 0.03 * Math.sin(a.t * 8) : 1);
      if (gradRing) {
        const on = a.phase === 'backward' || a.phase === 'sync' ? 1 : 0;
        const s = 1 + on * (0.06 + 0.05 * Math.sin(a.t * 9)) * a.activity;
        gradRing.scale.set(s, s, 1 + on * 0.8);
        gradRing.position.y = BASE + 0.03 + on * 0.02;
      }
    },
  });
}

/* ───────────────────────────── Optimizer ───────────────────────────── */

/** Studs per moment hoop for 8-bit Adam: finer blocks → more absmax scales (log2(block) 6..13). */
const STUDS_BY_LOG2 = [14, 13, 11, 10, 8, 6, 5, 4];

/** One Newton–Schulz step on a singular value (cubic: σ ← 1.5σ − 0.5σ³, converges to 1). */
const nsStep = (s: number): number => 1.5 * s - 0.5 * s * s * s;
const SKEW: [number, number, number] = [1.28, 0.74, 1.08];

/** AdamW / 8-bit Adam decay rates: β₁ = 0.9 (fast EMA), β₂ = 0.95 (the LLM-pretraining default). */
export const BETA1 = 0.9;
export const BETA2 = 0.95;
/** 8-bit Adam display codes: angle codes per revolution and size levels (int8 has 256; drawn coarser). */
const Q_ANG = 32;
const Q_SIZE = 8;
/** Descent direction −g of step k as an angle on the m hoop (a steady direction plus noise), and |g|. */
export const gradAngle = (k: number): number => 0.6 + 1.7 * (h01(k * 1.37 + 0.2) - 0.5);
export const gradMag = (k: number): number => 0.55 + 0.45 * h01(k * 0.91 + 7.3);

export interface AdamState {
  mx: number;
  my: number;
  v: number;
}
/**
 * Raw Adam moments after step k from zero init (no bias correction): m = Σ (1−β₁)β₁^(k−j) g_j as a
 * 2-vector on the m hoop, v = Σ (1−β₂)β₂^(k−j) |g_j|². Truncated where β^(k−j) < 1e-3.
 */
export function adamMoments(k: number, out: AdamState): AdamState {
  out.mx = 0;
  out.my = 0;
  out.v = 0;
  if (k < 0) return out;
  for (let j = Math.max(0, k - 70); j <= k; j++) {
    const w = (1 - BETA1) * Math.pow(BETA1, k - j) * gradMag(j);
    const th = gradAngle(j);
    out.mx += w * Math.cos(th);
    out.my += w * Math.sin(th);
  }
  for (let j = Math.max(0, k - 140); j <= k; j++) {
    const g = gradMag(j);
    out.v += (1 - BETA2) * Math.pow(BETA2, k - j) * g * g;
  }
  return out;
}

/** Adafactor's decay schedule β̂₂(t) = 1 − t^(−0.8) (Shazeer & Stern 2018, §7), t = step + 1. */
export const adafactorBeta = (t: number): number => (t <= 1 ? 0 : 1 - Math.pow(t, -0.8));

const quantA = (th: number) => Math.round((th * Q_ANG) / (Math.PI * 2)) * ((Math.PI * 2) / Q_ANG);
const quantS = (x: number) => Math.round(x * Q_SIZE) / Q_SIZE;

/**
 * Optimizer: a cobalt parameter ball with clay state around it, choreographed on the step clock.
 * - AdamW: in backward a coral gradient bead (descent direction) lands on the m hoop. In sync the
 *   cyan m moon slides 1−β₁ = 10% of the way toward it and grows with |m| (fast EMA), the magenta v
 *   moon swells with √v at 1−β₂ = 5% per step (slow EMA, from zero init, so it fills more slowly),
 *   the orb steps toward m by m̂/(√v̂+ε), squeezes for decoupled weight decay and re-centres.
 *   BF16 moments: smaller moons; gold master ring when the precision keeps FP32 masters.
 * - 8-bit Adam: the same, but the moon cubes sit on a coarse code grid: in sync they dequantise
 *   (swell), glide to the FP32 result, then snap back onto the grid at requantisation while the
 *   block-absmax studs on the hoops flash (finer blocks → more studs).
 * - Muon: the three gimbal rings are the momentum matrix's columns: unequal and skewed off square in
 *   forward; in sync each Newton–Schulz puck hops and its step rounds them toward three equal,
 *   orthogonal circles (U Vᵀ) while the gimbal precession unwinds. The ellipsoid orb shows the same
 *   singular values.
 * - Adafactor: row (amber) / column (teal) factor bars ease to their new EMA values in sync on the
 *   β̂₂ = 1 − t^−0.8 schedule, and the navy pillars are their outer product R Cᵀ / ΣR (or the full
 *   per-parameter second moment when unfactored). The ball stands on a post.
 */
export function buildOptimizer(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'adamw' | 'adam8bit' | 'muon' | 'adafactor'): VisualHandle {
  const kit = createKit(theme, ctx, `optimizer-${kind}`);
  glyphPlinth(kit, 'optimizer');
  const masterBytes = ctx.sim?.context.numerics?.masterWeightBytes ?? (ctx.config.slots.precision?.moduleId === 'fp32' ? 0 : 4);
  const hasMaster = masterBytes > 0;
  const CY = 0.05; // centre of the orbit system
  const orbY = kind === 'adafactor' ? BASE + 0.95 : CY;
  const orb = coreOrb(kit, theme.accent.cobalt, 0.3, 2);
  orb.shell.name = 'param-orb';
  orb.shell.position.y = orbY;
  kit.root.add(orb.shell);
  // Bone post so the ball stands on the plinth.
  const postH = orbY - 0.3 - BASE + 0.02;
  const post = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.06, 0.075, postH, kit.seg(16, 8))), CLAY.bone, { roughness: 0.85 }, 'orb-post');
  post.position.y = BASE + postH / 2 - 0.01;
  kit.root.add(post);

  interface Moon {
    m: Mesh;
    r: number;
    speed: number;
    tilt: number;
    phase: number;
    cy: number;
  }
  const moons: Moon[] = [];
  const addMoon = (geo: BufferGeometry, color: string, r: number, speed: number, tilt: number, phase: number, name: string, cy = CY, tube = 0.014) => {
    const m = mesh(kit, geo, clayMat(kit, color, { roughness: 0.6 }), name);
    kit.root.add(m);
    orbitRing(kit, r, tilt, tube).position.y = cy;
    const mo = { m, r, speed, tilt, phase, cy };
    moons.push(mo);
    return mo;
  };
  const adam = kind === 'adamw' || kind === 'adam8bit';
  const M_R = 0.62, M_TILT = 0.35;
  let mMoon: Moon | null = null;
  let vMoon: Moon | null = null;
  let gradBead: Mesh | null = null;
  let studs: InstancedMesh | null = null;
  let gimbal: Group | null = null;
  const rings: Mesh[] = [];
  const axes: Mesh[] = [];
  /** Right-singular basis of the Muon momentum (rows), so M = diag(σ)·Bᵀ has columns σ ⊙ b_i. */
  const Bm = new Float32Array(9);
  let pucks: InstancedMesh | null = null;
  let nsSteps = 0;
  let bars: InstancedMesh | null = null;
  let pillars: InstancedMesh | null = null;
  const NF = 6;
  const R0 = new Float32Array(NF), C0 = new Float32Array(NF);
  const grid = (i: number) => -0.6 + (i * 1.2) / (NF - 1);
  let master: Mesh | null = null;
  let factored = true;

  if (adam) {
    if (kind === 'adamw') {
      const bf16 = str(params, 'stateDtype', 'fp32') === 'bf16';
      const r = bf16 ? 0.1 : 0.145;
      const tube = bf16 ? 0.009 : 0.014;
      mMoon = addMoon(ballGeo(kit, r), theme.accent.cyan, M_R, 1.4, M_TILT, 0, 'moment-m', CY, tube);
      vMoon = addMoon(ballGeo(kit, r), theme.accent.magenta, 0.86, 0.9, -0.5, 2, 'moment-v', CY, tube);
    } else {
      const cube = () => roundedBoxGeo(kit, 0.17, 0.17, 0.17, 0.04);
      mMoon = addMoon(cube(), theme.accent.cyan, M_R, 1.4, M_TILT, 0, 'moment-m');
      vMoon = addMoon(cube(), theme.accent.magenta, 0.86, 0.9, -0.5, 2, 'moment-v');
      // Block-wise quantisation acts on m and v, so the absmax studs ride the moment hoops.
      const blockSize = num(params, 'blockSize', 2048, 64, 8192);
      const l2 = Math.round(Math.log2(blockSize));
      const per = STUDS_BY_LOG2[Math.min(STUDS_BY_LOG2.length - 1, Math.max(0, l2 - 6))];
      studs = instanced(kit, roundedBoxGeo(kit, 0.06, 0.1, 0.06, 0.02), clayMat(kit, theme.accent.amber, { roughness: 0.65 }), per * 2, 'quant-blocks');
      let k = 0;
      for (const [r, tilt] of [[M_R, M_TILT], [0.86, -0.5]] as const)
        for (let i = 0; i < per; i++) {
          const ang = ((i + 0.5) / per) * Math.PI * 2;
          const [x, y, z] = onHoop(r, tilt, CY, ang);
          setTRS(studs, k++, x, y, z, tilt, -ang, 0);
        }
      commit(studs);
      studs.userData.studsPerHoop = per;
      kit.root.add(studs);
    }
    gradBead = clayMesh(kit, ballGeo(kit, 0.06), theme.accent.coral, { roughness: 0.6 }, 'grad-bead');
    gradBead.visible = false;
    kit.root.add(gradBead);
    if (hasMaster) master = masterRing(kit, theme, 1.04, CY, kind === 'adam8bit' ? 0.03 : 0.045);
  } else if (kind === 'muon') {
    gimbal = new Group();
    gimbal.name = 'ns-gimbal';
    gimbal.position.y = CY;
    const colors = [theme.accent.cyan, theme.accent.magenta, theme.accent.gold];
    const ringGeo = kit.bag.add(new TorusGeometry(0.7, 0.035, kit.seg(10, 6), kit.seg(96, 48)));
    const axisGeo = kit.bag.add(new CylinderGeometry(0.025, 0.025, 1.5, kit.seg(10, 6)));
    for (let i = 0; i < 3; i++) {
      const ring = clayMesh(kit, ringGeo, colors[i], { roughness: 0.6 }, `ns-ring-${i}`);
      const axis = clayMesh(kit, axisGeo, colors[i], { roughness: 0.7 }, `ns-axis-${i}`);
      gimbal.add(ring, axis);
      rings.push(ring);
      axes.push(axis);
    }
    kit.root.add(gimbal);
    const bm = new Matrix4().makeRotationFromEuler(new Euler(0.62, 0.95, 0.28));
    const el = bm.elements; // column-major
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) Bm[i * 3 + j] = el[j * 4 + i];
    orb.shell.scale.set(SKEW[0], SKEW[1], SKEW[2]);
    // One Newton–Schulz puck per iteration, on an arc at the front of the plinth.
    nsSteps = Math.round(num(params, 'nsSteps', 5, 1, 10));
    pucks = instanced(kit, puckGeo(kit, 0.07, 0.06), instanceClay(kit, { roughness: 0.7 }), nsSteps, 'ns-pucks');
    for (let i = 0; i < nsSteps; i++) setColor(pucks, i, CLAY.navy);
    commit(pucks, true);
    kit.root.add(pucks);
    const f = num(params, 'adamwFraction', 0.03, 0, 0.5);
    // Embeddings / LM head / norms stay on AdamW: a satellite sized by their share of parameters.
    if (f > 0) addMoon(ballGeo(kit, 0.055 + 0.14 * f), theme.accent.amber, 1.0, 0.6, 0, 1, 'adamw-moon', BASE + 0.34, 0.01);
  } else {
    factored = bool(params, 'factored', true);
    const rand = seeded('adafactor');
    for (let i = 0; i < NF; i++) {
      R0[i] = 0.35 + rand() * 0.65;
      C0[i] = 0.35 + rand() * 0.65;
    }
    const pillarGeo = roundedBoxGeo(kit, 1, 1, 1, 0.15);
    pillarGeo.translate(0, 0.5, 0);
    if (factored) {
      // Rank-1 second moment V ≈ R Cᵀ / ΣR: row factors (amber) and column factors (teal) on two edges.
      bars = instanced(kit, pillarGeo, instanceClay(kit, { roughness: 0.7 }), NF * 2, 'factor-bars');
      for (let i = 0; i < NF; i++) {
        setColor(bars, i, theme.accent.amber);
        setColor(bars, NF + i, theme.accent.teal);
      }
      commit(bars, true);
      kit.root.add(bars);
      pillars = instanced(kit, pillarGeo, clayMat(kit, CLAY.navy, { roughness: 0.7 }), NF * NF, 'outer-product');
    } else {
      // Unfactored: the full per-parameter second moment, a dense bed of tall pillars.
      pillars = instanced(kit, pillarGeo, clayMat(kit, theme.accent.violet, { roughness: 0.7 }), NF * NF, 'full-second-moment');
    }
    kit.root.add(pillars);
    if (bool(params, 'momentum', false)) addMoon(ballGeo(kit, 0.09), theme.accent.cyan, 0.55, 1.2, 0.35, 0.5, 'momentum-moon', orbY);
  }

  // Per-step optimizer state (prev = after the last step, next = after this step's update).
  const sPrev: AdamState = { mx: 0, my: 0, v: 0 }, sNext: AdamState = { mx: 0, my: 0, v: 0 };
  /** Adafactor: row / column statistics (or the full grid) before / after this step's update. */
  const Rp = new Float32Array(NF), Rn = new Float32Array(NF), Cp = new Float32Array(NF), Cn = new Float32Array(NF);
  const Vp = new Float32Array(NF * NF), Vn = new Float32Array(NF * NF);
  const foldFactors = (k: number, R: Float32Array, C: Float32Array, V: Float32Array) => {
    R.fill(0);
    C.fill(0);
    V.fill(0);
    for (let j = Math.max(0, k - 60); j <= k; j++) {
      const b = j === Math.max(0, k - 60) && j > 0 ? 0 : adafactorBeta(j + 1);
      for (let i = 0; i < NF; i++) {
        // Per-step row / column means of g² (a persistent profile times step noise).
        const r = R0[i] * (0.65 + 0.7 * h01(j * 3.1 + i * 1.7));
        const c = C0[i] * (0.65 + 0.7 * h01(j * 2.3 + i * 4.1 + 50));
        R[i] = b * R[i] + (1 - b) * r;
        C[i] = b * C[i] + (1 - b) * c;
        if (!factored) for (let q = 0; q < NF; q++) V[i * NF + q] = b * V[i * NF + q] + (1 - b) * r * C0[q] * (0.6 + 0.8 * h01(j * 5.7 + i * 1.3 + q * 7.9));
      }
    }
  };
  let stateStep = Number.NaN;
  const loadStep = (k: number) => {
    if (k === stateStep) return;
    stateStep = k;
    if (adam) {
      adamMoments(k - 1, sPrev);
      adamMoments(k, sNext);
    } else if (kind === 'adafactor') {
      if (k > 0) foldFactors(k - 1, Rp, Cp, Vp);
      else {
        Rp.fill(0);
        Cp.fill(0);
        Vp.fill(0);
      }
      foldFactors(k, Rn, Cn, Vn);
    }
  };

  const clock = phaseClock();
  let psi = 0; // Muon gimbal precession angle (unwinds to 0 as NS orthogonalises)
  let psi0 = 0;
  let wasSync = false;
  const navy = new Color(CLAY.navy), gold = new Color(theme.accent.gold);
  const amberC = new Color(theme.accent.amber), creamC = new Color(CLAY.cream);
  const studMat = studs ? (studs.material as MeshPhysicalMaterial) : null;
  const P = new Vector3(), Q = new Vector3(), D = new Vector3();
  const AX_Y = new Vector3(0, 1, 0), AX_Z = new Vector3(0, 0, 1);
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.optimizer },
    update(a) {
      const rm = reducedMotion();
      // Reduced motion holds step 12 mid-update (sync 0.45): bead absorbed, m moved, orb stepped.
      const phase = rm ? 'sync' : a.phase;
      const pt = rm ? (kind === 'muon' ? 1 : 0.45) : a.phaseT;
      const k = rm ? 12 : Math.max(0, a.stepIndex);
      const sync = phase === 'sync';
      const bwd = phase === 'backward';
      const rate = sync ? 3.5 : bwd ? 1.3 : 1;
      const prev = kit.root.userData.optClock ?? 0;
      const ph = clock(a, rate);
      kit.root.userData.optClock = ph;
      const pulse = sync ? Math.sin(Math.PI * pt) : 0;
      loadStep(k);
      for (let i = 0; i < moons.length; i++) {
        const mo = moons[i];
        if (mo === mMoon) continue;
        hoopInto(P, mo.r, mo.tilt, mo.cy, mo.phase + ph * mo.speed);
        mo.m.position.copy(P);
        mo.m.rotation.y = ph;
      }
      if (master) master.scale.setScalar(1 + 0.025 * pulse);
      orb.shell.rotation.y = rm ? 0 : ph * 0.4;
      if (adam && mMoon && vMoon && gradBead) {
        const q8 = kind === 'adam8bit';
        // m follows the gradient fast (early in sync), v swells over the whole sync (slow).
        const em = sync ? smoothstep(0.05, 0.4, pt) : 0;
        const ev = sync ? smoothstep(0.05, 0.95, pt) : 0;
        const requant = q8 && sync && pt >= 0.85;
        let thP = Math.atan2(sPrev.my, sPrev.mx), thN = Math.atan2(sNext.my, sNext.mx);
        if (thN - thP > Math.PI) thN -= Math.PI * 2;
        else if (thP - thN > Math.PI) thN += Math.PI * 2;
        const magP = Math.hypot(sPrev.mx, sPrev.my), magN = Math.hypot(sNext.mx, sNext.my);
        const vsP = Math.sqrt(sPrev.v), vsN = Math.sqrt(sNext.v);
        let th: number, mag: number, vs: number;
        if (q8) {
          // Stored as 8-bit codes: start on the grid, glide to the FP32 result, snap back on requantise.
          th = requant ? quantA(thN) : lerp(quantA(thP), thN, em);
          mag = requant ? quantS(magN) : lerp(quantS(magP), magN, em);
          vs = requant ? quantS(vsN) : lerp(quantS(vsP), vsN, ev);
        } else {
          th = lerp(thP, thN, em);
          mag = lerp(magP, magN, em);
          vs = lerp(vsP, vsN, ev);
        }
        hoopInto(P, M_R, M_TILT, CY, th);
        mMoon.m.position.copy(P);
        mMoon.m.rotation.y = th;
        const swell = q8 && sync ? 1 + 0.35 * smoothstep(0, 0.7, pt) * (pt < 0.85 ? 1 : 0) : 1;
        mMoon.m.scale.setScalar((0.5 + 0.7 * Math.min(1, mag)) * swell);
        vMoon.m.scale.setScalar((0.5 + 0.7 * Math.min(1, vs)) * swell);
        mMoon.m.userData.ema = mag;
        vMoon.m.userData.ema = vs;
        mMoon.m.userData.angle = th;
        if (studMat) studMat.color.copy(amberC).lerp(creamC, requant ? Math.sin(Math.PI * Math.min(1, (pt - 0.85) / 0.15)) : 0);
        // Gradient bead: falls onto the m hoop in backward, is absorbed into m early in sync.
        const ga = gradAngle(k);
        hoopInto(Q, M_R, M_TILT, CY, ga);
        if (bwd) {
          const e = smoothstep(0, 0.9, pt);
          gradBead.visible = true;
          gradBead.position.set(lerp(Q.x * 0.4, Q.x, e), lerp(1.3, Q.y, e), lerp(Q.z * 0.4, Q.z, e));
          gradBead.scale.setScalar(0.6 + 0.4 * gradMag(k));
        } else if (sync && pt < 0.45) {
          gradBead.visible = true;
          gradBead.position.copy(Q);
          gradBead.scale.setScalar((0.6 + 0.4 * gradMag(k)) * (1 - smoothstep(0.1, 0.45, pt)));
        } else gradBead.visible = false;
        // Orb: steps toward m by m̂ / (√v̂ + ε), squeezes for weight decay, then re-centres.
        const bc1 = 1 - Math.pow(BETA1, k + 1), bc2 = 1 - Math.pow(BETA2, k + 1);
        const u = magN / bc1 / (Math.sqrt(sNext.v / bc2) + 1e-8);
        const out = sync ? smoothstep(0.05, 0.4, pt) * (1 - smoothstep(0.6, 0.95, pt)) : 0;
        hoopInto(D, 1, M_TILT, 0, thN);
        const d = 0.1 * Math.min(1.2, u) * out;
        orb.shell.position.set(D.x * d, CY + D.y * d, D.z * d);
        post.position.x = orb.shell.position.x;
        post.position.z = orb.shell.position.z;
        orb.shell.userData.step = d;
        orb.shell.userData.update = u;
        if (kind === 'adamw') orb.shell.scale.setScalar(1 - 0.12 * pulse); // decoupled weight decay
      }
      if (gimbal && pucks) {
        if (sync && !wasSync) psi0 = psi;
        const idx = Math.min(nsSteps - 1, Math.floor(pt * nsSteps));
        let sx = SKEW[0], sy = SKEW[1], sz = SKEW[2];
        if (sync) {
          const applied = idx + 1;
          for (let s = 0; s < applied; s++) {
            sx = nsStep(sx);
            sy = nsStep(sy);
            sz = nsStep(sz);
          }
          psi = psi0 * (1 - applied / nsSteps);
        } else psi += ph - prev;
        if (rm) psi = 0;
        orb.shell.scale.set(sx, sy, sz);
        gimbal.rotation.set(psi * 0.9, psi * 1.3, psi * 0.4);
        // Rings = columns of M = diag(σ)·Bᵀ: unequal and skewed until σ → 1 makes them orthonormal.
        for (let i = 0; i < 3; i++) {
          D.set(sx * Bm[i * 3], sy * Bm[i * 3 + 1], sz * Bm[i * 3 + 2]);
          const len = D.length();
          D.multiplyScalar(1 / len);
          rings[i].quaternion.setFromUnitVectors(AX_Z, D);
          rings[i].scale.setScalar(len);
          axes[i].quaternion.setFromUnitVectors(AX_Y, D);
          axes[i].scale.set(1, len, 1);
        }
        for (let i = 0; i < nsSteps; i++) {
          const ang = Math.PI / 2 + (i - (nsSteps - 1) / 2) * 0.2;
          let lift: number;
          if (rm) lift = 0;
          else if (sync) lift = i === idx ? 0.14 * Math.sin(Math.PI * (pt * nsSteps - idx)) : 0;
          else lift = 0.05 * Math.max(0, Math.sin(ph * 3 - i * 0.9)) ** 2;
          setTRS(pucks, i, Math.cos(ang) * 0.9, BASE + 0.03 + lift, Math.sin(ang) * 0.9);
          setColor(pucks, i, sync && i <= idx ? gold : navy);
        }
        commit(pucks, true);
      }
      wasSync = sync;
      if (pillars) {
        // The factors ease to this step's EMA during sync, then hold until the next update.
        const e = sync ? smoothstep(0.1, 0.7, pt) : 0;
        let sumR = 0;
        for (let i = 0; i < NF; i++) sumR += lerp(Rp[i], Rn[i], e);
        const meanR = sumR / NF;
        for (let i = 0; i < NF; i++) {
          const r = lerp(Rp[i], Rn[i], e);
          for (let j = 0; j < NF; j++) {
            let h: number;
            if (bars) h = 0.06 + 0.42 * (meanR > 1e-6 ? (r * lerp(Cp[j], Cn[j], e)) / meanR : 0);
            else h = 0.06 + 0.42 * lerp(Vp[i * NF + j], Vn[i * NF + j], e);
            const wd = bars ? 0.07 : 0.13;
            setTRS(pillars, i * NF + j, grid(j), BASE, grid(i), 0, 0, 0, wd, Math.min(0.6, h), wd); // stays under the orb
          }
        }
        commit(pillars);
        if (bars) {
          for (let i = 0; i < NF; i++) {
            setTRS(bars, i, -0.84, BASE, grid(i), 0, 0, 0, 0.12, Math.max(0.01, lerp(Rp[i], Rn[i], e) * 0.55), 0.15);
            setTRS(bars, NF + i, grid(i), BASE, -0.84, 0, 0, 0, 0.15, Math.max(0.01, lerp(Cp[i], Cn[i], e) * 0.55), 0.12);
          }
          commit(bars);
        }
      }
    },
  });
}

/* ───────────────────────────── Recompute ───────────────────────────── */

/** Activation slabs in the recompute glyph; slabs 1 and 4 are the attention core. */
const RC_N = 6;
const rcCore = (i: number) => i === 1 || i === 4;
/** Slabs full recompute drops for a checkpointedPct (slab 0, the stored input, is always kept). */
const rcDropCount = (mode: 'none' | 'selective' | 'full', pct: number) => (mode === 'full' ? Math.round((pct / 100) * (RC_N - 1)) : 0);
const rcWafer = (i: number, mode: 'none' | 'selective' | 'full', fused: boolean) => mode === 'selective' && fused && rcCore(i);
const rcDropped = (i: number, mode: 'none' | 'selective' | 'full', fused: boolean, nDropped: number) =>
  mode === 'selective' ? !fused && rcCore(i) : mode === 'full' ? i > 0 && (i * nDropped) % (RC_N - 1) < nDropped : false;

/**
 * Activation bytes per slab as a share of no recompute, and the peak held at once (all kept slabs
 * plus the one dropped segment being (re)computed). Per layer the saved activations are
 * sbh·(34 + 5as/h) (Korthikanti et al. 2022): the attention core (scores, softmax, dropout mask)
 * is the 5as/h term, the other 34 spread over the remaining slabs. FlashAttention never stores the
 * core (only O(s) softmax statistics), so its slabs weigh almost nothing.
 */
export function activationWeights(mode: 'none' | 'selective' | 'full', checkpointedPct: number, fused: boolean, nHeads: number, seqLen: number, dModel: number, out = new Float32Array(RC_N)): number {
  const nDropped = rcDropCount(mode, checkpointedPct);
  const coreW = fused ? 0.5 : Math.min(2000, (5 * Math.max(1, nHeads) * Math.max(1, seqLen)) / Math.max(1, dModel));
  let fullW = 0, keptW = 0, maxDropW = 0;
  for (let i = 0; i < RC_N; i++) {
    out[i] = rcCore(i) ? coreW : 17;
    fullW += out[i];
    if (rcWafer(i, mode, fused)) continue;
    if (rcDropped(i, mode, fused, nDropped)) maxDropW = Math.max(maxDropW, out[i]);
    else keptW += out[i];
  }
  for (let i = 0; i < RC_N; i++) out[i] /= fullW;
  return (keptW + maxDropW) / fullW;
}

/**
 * Activation checkpointing: a stack of six clay activation slabs (kept = painted with a flag,
 * dropped = flattened unpainted clay) beside a frosted hourglass.
 * - Forward: the slabs swell as the pass reaches them; dropped ones flash then flatten (freed).
 * - Backward: dropped slabs re-inflate just ahead of the gradient front (recomputed), and the
 *   hourglass turns over while its sand runs, always falling (the sand stays in the upright frame).
 * - Selective drops the attention core (slabs 1, 4); with FlashAttention that core is never
 *   materialised, so they are thin SRAM wafers and nothing is recomputed. Full drops a share of
 *   layers set by checkpointedPct.
 * - Memory gauge (glass tube, left): activation bytes held now as a share of no-recompute, per
 *   Korthikanti et al. 2022 (sbh·(34 + 5as/h) per layer, the 5as/h attention core weighted from
 *   the model's heads, seqLen and dModel, ~0 under FlashAttention). It fills as forward stores
 *   kept slabs, peaks at the loss, drains in backward as gradients free them (with a bump for each
 *   recomputed segment) and is empty in sync. The navy ring marks the peak.
 */
export function buildRecompute(params: Params, theme: Theme, ctx: VisualBuildContext, mode: 'none' | 'selective' | 'full'): VisualHandle {
  const kit = createKit(theme, ctx, `recompute-${mode}`);
  glyphPlinth(kit, 'recompute');
  const N = RC_N;
  const fused = ctx.sim?.context.kernel?.fusedAttention ?? ctx.config.slots.kernel?.moduleId !== 'eager-attention';
  const pct = mode === 'full' ? num(params, 'checkpointedPct', 100, 0, 100) : 0;
  const nDropped = rcDropCount(mode, pct);
  const wafer = (i: number) => rcWafer(i, mode, fused);
  const dropped = (i: number) => rcDropped(i, mode, fused, nDropped);
  const load = mode === 'selective' ? (fused ? 0 : 0.45) : mode === 'full' ? nDropped / (N - 1) : 0;

  const slabs = instanced(kit, roundedBoxGeo(kit, 0.8, 0.12, 0.8, 0.04), instanceClay(kit, { roughness: 0.72 }), N, 'activations');
  const poleGeo = kit.bag.add(new CylinderGeometry(0.014, 0.014, 0.3, 6));
  const flagPole = instanced(kit, poleGeo, clayMat(kit, CLAY.navy, { roughness: 0.7 }), N, 'flag-poles');
  // Pennant: a small triangular clay wedge.
  const tri = new Shape();
  tri.moveTo(0, 0);
  tri.lineTo(0, -0.13);
  tri.lineTo(0.2, -0.065);
  tri.lineTo(0, 0);
  const flags = instanced(kit, slabFromShape(kit, tri, 0.025, 0.006), clayMat(kit, theme.slot.recompute, { roughness: 0.6, side: DoubleSide }), N, 'checkpoint-flags');
  const step = 0.3;
  const y0 = BASE + 0.06;
  let nf = 0;
  for (let i = 0; i < N; i++) {
    if (dropped(i) || wafer(i)) continue;
    const y = y0 + i * step;
    setTRS(flagPole, nf, 0.04, y + 0.15, 0.32);
    setTRS(flags, nf, 0.05, y + 0.29, 0.32);
    nf++;
  }
  flagPole.count = nf;
  flags.count = nf;
  commit(flagPole);
  commit(flags);
  kit.root.add(slabs, flagPole, flags);
  // Spacer posts between the slabs so the stack stands rather than floats.
  const posts = instanced(kit, kit.bag.add(new CylinderGeometry(0.05, 0.05, step - 0.12, 8)), clayMat(kit, CLAY.bone, { roughness: 0.85 }), N - 1, 'slab-posts');
  for (let i = 0; i < N - 1; i++) setTRS(posts, i, -0.38, y0 + i * step + step / 2, 0);
  commit(posts);
  kit.root.add(posts);

  // Hourglass: the bulbs + caps + sand piles turn over in `bulbs`; the falling sand stays upright.
  const HG = 0.8;
  const hourglass = new Group();
  hourglass.name = 'hourglass';
  hourglass.position.set(0.62, BASE + 0.08 + HG, 0);
  const bulbs = new Group();
  bulbs.name = 'hourglass-bulbs';
  hourglass.add(bulbs);
  const pts: Vector2[] = [];
  for (let i = 0; i <= 20; i++) {
    const y = -HG + (2 * HG * i) / 20;
    pts.push(new Vector2(0.06 + 0.3 * Math.pow(Math.abs(y) / HG, 1.4), y));
  }
  const glass = mesh(kit, new LatheGeometry(pts, kit.seg(32, 16)), glassMat(kit, '#ffffff', { opacity: 0.22 }));
  glass.userData.noShadow = true;
  bulbs.add(glass);
  const cap = puckGeo(kit, 0.42, 0.08);
  const capMat = clayMat(kit, CLAY.navy, { roughness: 0.7 });
  for (const s of [-1, 1]) {
    const c = mesh(kit, cap, capMat);
    c.position.y = s * (HG + 0.04);
    bulbs.add(c);
  }
  const sandMat = clayMat(kit, theme.accent.amber, { roughness: 0.8 });
  const topSand = mesh(kit, new ConeGeometry(0.2, 0.3, kit.seg(24, 12)), sandMat, 'top-sand');
  topSand.rotation.x = Math.PI;
  topSand.position.y = 0.47;
  const bottomSand = mesh(kit, new ConeGeometry(0.24, 0.22, kit.seg(24, 12)), sandMat, 'bottom-sand');
  bottomSand.position.y = -HG + 0.11;
  bulbs.add(topSand, bottomSand);
  kit.root.add(hourglass);
  let sand: ReturnType<typeof particleStream> | null = null;
  if (load > 0) {
    sand = particleStream(kit, { count: Math.max(8, Math.round(90 * load)), radiusMin: 0, radiusMax: 0.24, bottom: -HG + 0.02, height: 2 * HG - 0.04, size: 0.035, swirl: 0.2, pinch: 0.2, speed: 0.5 + 0.8 * load, color: theme.accent.amber, phaseMix: 0.3, seed: 'sand' });
    sand.name = 'sand';
    sand.visible = false;
    hourglass.add(sand);
  }
  slabs.userData.recomputeLoad = load;

  // Memory gauge: activation bytes held right now, as a share of what no-recompute would hold.
  const slabW = new Float32Array(N);
  const peak = activationWeights(mode, pct, fused, ctx.config.model.nHeads, ctx.config.training.seqLen, ctx.config.model.dModel, slabW);
  const GH = 1.4, GX = -0.97, GZ = -0.2, G0 = BASE + 0.02;
  const gauge = new Group();
  gauge.name = 'memory-gauge';
  gauge.position.set(GX, 0, GZ);
  kit.root.add(gauge);
  const tube = mesh(kit, new CylinderGeometry(0.085, 0.085, GH, kit.seg(24, 12), 1, true), glassMat(kit, '#ffffff', { opacity: 0.2 }), 'memory-tube');
  tube.userData.noShadow = true;
  tube.position.y = G0 + GH / 2 - 0.01;
  const fillGeo = kit.bag.add(new CylinderGeometry(0.062, 0.062, 1, kit.seg(20, 10)));
  fillGeo.translate(0, 0.5, 0);
  const fill = mesh(kit, fillGeo, clayMat(kit, theme.slot.recompute, { roughness: 0.65 }), 'memory-fill');
  fill.position.y = G0;
  const peakRing = clayMesh(kit, kit.bag.add(new TorusGeometry(0.1, 0.014, kit.seg(8, 6), kit.seg(24, 12))), CLAY.navy, { roughness: 0.7 }, 'memory-peak');
  peakRing.rotation.x = Math.PI / 2;
  peakRing.position.y = G0 + peak * (GH - 0.04);
  const foot = clayMesh(kit, puckGeo(kit, 0.12, 0.05), CLAY.navy, { roughness: 0.7 });
  foot.position.y = BASE + 0.0;
  gauge.add(tube, fill, peakRing, foot);
  gauge.userData.peak = peak;
  gauge.userData.level = 0;

  const paint = new Color(theme.slot.recompute), idle = new Color(CLAY_IDLE), cyan = new Color(theme.accent.cyan), tmp = new Color();
  const layoutSlabs = (phase: TrainingPhase, phaseT: number) => {
    const fwd = phase === 'forward';
    const bwd = phase === 'backward';
    let mem = 0;
    for (let i = 0; i < N; i++) {
      const y = y0 + i * step;
      const at = (i + 0.5) / N;
      if (wafer(i)) {
        setTRS(slabs, i, -0.38, y, 0, 0, 0, 0, 1, 0.55, 1);
        setColor(slabs, i, cyan);
        continue;
      }
      let sy = 1, k = 1;
      if (dropped(i)) {
        // Forward computes it (flash) then frees it; backward recomputes it just ahead of the gradient.
        const g = fwd ? gaussBump(phaseT - at, 90) : bwd ? gaussBump(1 - phaseT - at - 0.07, 90) : 0;
        sy = lerp(0.45, bwd ? 1.15 : 1.05, g);
        k = g;
        mem += slabW[i] * g;
      } else {
        if (fwd) sy = 1 + 0.25 * gaussBump(phaseT - at, 90);
        // Stored once the forward pass reaches it; freed once its gradient has been computed.
        const held = fwd ? smoothstep(at - 0.06, at, phaseT) : phase === 'loss' ? 1 : bwd ? smoothstep(at - 0.06, at, 1 - phaseT) : 0;
        mem += slabW[i] * held;
      }
      setTRS(slabs, i, -0.38, y, 0, 0, 0, 0, 1, sy, 1);
      setColor(slabs, i, tmp.copy(idle).lerp(paint, k));
    }
    commit(slabs, true);
    fill.scale.y = Math.max(1e-3, Math.min(1, mem) * (GH - 0.04));
    gauge.userData.level = mem;
  };
  layoutSlabs('loss', 0);
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.recompute },
    update(a) {
      // Reduced motion holds the loss-time pose: every kept activation stored, the hourglass upright.
      const rm = reducedMotion();
      layoutSlabs(rm ? 'loss' : a.phase, rm ? 0 : a.phaseT);
      const bwd = !rm && a.phase === 'backward';
      const turning = bwd && load > 0;
      bulbs.rotation.x = turning ? Math.PI * Math.min(1, a.phaseT * 5) : 0;
      if (sand) sand.visible = turning;
    },
  });
}

/* ───────────────────────────── Parallelism ───────────────────────────── */

/** Hairline box edges (12 segments) of size cx × cy × cz at each centre. */
function boxEdges(centres: [number, number, number][], cx: number, cy: number, cz: number): BufferGeometry {
  const hs = [cx / 2, cy / 2, cz / 2];
  const out: number[] = [];
  for (const [x, y, z] of centres)
    for (let ax = 0; ax < 3; ax++)
      for (const s1 of [-1, 1])
        for (const s2 of [-1, 1]) {
          const p = [0, 0, 0], q = [0, 0, 0];
          const b = (ax + 1) % 3, d = (ax + 2) % 3;
          p[ax] = -hs[ax];
          q[ax] = hs[ax];
          p[b] = q[b] = s1 * hs[b];
          p[d] = q[d] = s2 * hs[d];
          out.push(x + p[0], y + p[1], z + p[2], x + q[0], y + q[1], z + q[2]);
        }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(out, 3));
  return g;
}

/** Work slots per stage per pass: m micro-batches, or v·m shorter chunk slots when interleaved. */
export function pipeWork(m: number, sched: string, v: number): number {
  return sched === 'interleaved' ? m * Math.max(1, v) : m;
}
/** Total slots in one pass: the work plus the fill / drain (p − 1, or ⌊(p − 1)/2⌋ for DualPipe). */
export function pipeSlots(p: number, m: number, sched: string, v: number): number {
  return pipeWork(m, sched, v) + (sched === 'dualpipe' ? Math.floor((p - 1) / 2) : p - 1);
}
/** First slot stage s works in: forward fills bottom-up, backward top-down, DualPipe from both ends. */
export function stageStart(s: number, p: number, sched: string, backward: boolean): number {
  if (sched === 'dualpipe') return Math.min(s, p - 1 - s);
  return backward ? p - 1 - s : s;
}
/** Idle share of a pass, (slots − work) / slots: (p − 1)/(m + p − 1) for 1F1B (Narayanan et al. 2021). */
export function pipeBubble(p: number, m: number, sched: string, v: number): number {
  if (p <= 1) return 0;
  const s = pipeSlots(p, m, sched, v);
  return (s - pipeWork(m, sched, v)) / s;
}
/** Soft 0/1 occupancy of a stage at slot time τ, busy over [start, start + work). */
export function stageBusy(tau: number, start: number, work: number): number {
  const e = 0.2;
  return smoothstep(start - e, start + e, tau) * (1 - smoothstep(start + work - e, start + work + e, tau));
}

/**
 * Rank lattice sizing. Each axis fills the same span whatever its rank count (a 4-rank axis keeps
 * the dense look; fewer ranks grow into it), so the lattice always covers the plate. Bricks are
 * capped in size and in aspect so a lone rank stays a brick rather than a wafer.
 */
const LATTICE_SPAN = 1.5;
/** Gap between neighbouring rank bricks, as a fraction of the brick. */
const LATTICE_GAP = 0.6;
const BRICK_MAX = 1.0;
const BRICK_ASPECT = 3.2;
/** Largest base plate side that stays on the round plinth (r 1.12) at any rotation. */
const FOOT_MAX = 1.58;

/** Rank brick size along x (TP), y (PP) and z (DP) for an nx × ny × nz lattice. */
export function rankBrickSize(nx: number, ny: number, nz: number): { cx: number; cy: number; cz: number } {
  const fit = (n: number) => Math.min(BRICK_MAX, LATTICE_SPAN / (n + (n - 1) * LATTICE_GAP));
  const fx = fit(nx), fy = fit(ny), fz = fit(nz);
  const lim = BRICK_ASPECT * Math.min(fx, fy, fz);
  return { cx: Math.min(fx, lim), cy: Math.min(fy, lim), cz: Math.min(fz, lim) };
}

/**
 * Parallelism: a lattice of clay rank blocks joined by rods — x = TP (cyan), y = PP (magenta),
 * z = DP (gold). Each block stacks weight / grad / optimizer slabs inside a hairline full-model
 * frame; ZeRO stages shard those slabs across DP (a rank keeps a 1/dp slice, notched by brackets so
 * the stages differ even at dp = 1). The bricks grow to fill the plate when there are few ranks
 * (`rankBrickSize`), and the plate under the lattice turns with it.
 * - ZeRO-3 weight shards inflate to the full layer as the stage wave passes (per-layer all-gather);
 *   ZeRO-2+ gradient shards inflate in backward then collapse (reduce-scatter); optimizer shards
 *   pulse in sync.
 * - CP adds a teal ring-attention collar with sequence beads; EP (MoE only) magenta all-to-all X
 *   rods between DP ranks; interleaved PP chunk ticks and several crests; DualPipe two opposing
 *   waves with dual collars on the PP rods.
 * - Gradient tiers start unequal across DP ranks (each rank's own data shard) and equalise when
 *   reduced: all-reduce in sync for DDP / ZeRO-1, reduce-scatter in backward for ZeRO-2/3. Sync
 *   lights grads first (DDP / ZeRO-1), then the optimizer step, then the weight all-gather
 *   (ZeRO-1/2); the DP rods pulse with that traffic.
 * - PP > 1: stages wait in the pipeline bubble (dimmed) per the schedule's fill / drain from the
 *   real stage and micro-batch counts, a micro-batch bead rides each busy stage, and the PP rods
 *   pulse at hand-offs; TP rods pulse with the per-sub-block all-reduces.
 */
export function buildParallelism(params: Params, theme: Theme, ctx: VisualBuildContext, zero: 0 | 1 | 2 | 3): VisualHandle {
  const kit = createKit(theme, ctx, `parallel-zero${zero}`);
  glyphPlinth(kit, 'parallel');
  const tp = num(params, 'tp', 1, 1, 1024);
  const pp = num(params, 'pp', 1, 1, 1024);
  const cp = num(params, 'cp', 1, 1, 1024);
  const ep = num(params, 'ep', 1, 1, 1024);
  const gpus = ctx.sim?.context.cluster.gpuCount ?? num(ctx.config.slots.hardware?.params, 'gpuCount', 64, 1, 1e7);
  const dp = ctx.sim?.context.parallel.dp ?? Math.max(1, Math.floor(gpus / (tp * pp * cp)));
  const virtualStages = num(params, 'virtualStages', 1, 1, 16);
  const rawSched = str(params, 'schedule', '1f1b');
  const sched = pp <= 1 ? '1f1b' : rawSched === 'dualpipe' ? 'dualpipe' : virtualStages > 1 ? 'interleaved' : '1f1b';
  const vStages = Math.min(4, Math.round(virtualStages));
  const hasEp = ep > 1 && (ctx.sim ? (ctx.sim.comm?.ep?.bytesPerStep ?? 0) > 0 : ctx.config.slots.ffn?.moduleId === 'moe');
  const nx = Math.min(4, Math.max(1, Math.round(tp)));
  const ny = Math.min(4, Math.max(1, Math.round(pp)));
  const nz = Math.min(4, Math.max(1, Math.round(dp)));
  const { cx, cy, cz } = rankBrickSize(nx, ny, nz);
  const cMin = Math.min(cx, cy, cz);
  // Centre-to-centre pitch per axis and the lattice's outer extent.
  const sx = cx * (1 + LATTICE_GAP), sy = cy * (1 + LATTICE_GAP), sz = cz * (1 + LATTICE_GAP);
  const lx = (nx - 1) * sx + cx, ly = (ny - 1) * sy + cy, lz = (nz - 1) * sz + cz;
  const at = (i: number, n: number, s: number) => (i - (n - 1) / 2) * s;
  const total = nx * ny * nz;
  const slabs = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), instanceClay(kit, { roughness: 0.72 }), total * 3, 'zero-slabs');
  const sharded = [zero >= 3, zero >= 2, zero >= 1]; // weights, grads, optimizer
  const kinds = [new Color(theme.accent.ice), new Color(theme.accent.coral), new Color(theme.accent.amber)];
  interface Slab {
    x: number;
    y: number;
    z: number;
    w: number;
    ox: number;
    row: number;
    k: number;
  }
  const rest: Slab[] = [];
  const centres: [number, number, number][] = [];
  const h = cy / 3;
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++) {
        const X = at(x, nx, sx), Y = at(y, ny, sy), Z = at(z, nz, sz);
        centres.push([X, Y, Z]);
        for (let k = 0; k < 3; k++) {
          // A sharded tier keeps a 1/dp slice of the brick's width (x), offset by its DP rank.
          const w = sharded[k] ? cx / nz : cx;
          rest.push({ x: X, y: Y - cy / 2 + h * (k + 0.5), z: Z, w, ox: sharded[k] ? -cx / 2 + w * (z + 0.5) : 0, row: y, k });
        }
      }
  rest.forEach((s, i) => {
    setTRS(slabs, i, s.x + s.ox, s.y, s.z, 0, 0, 0, s.w * 0.92, h * 0.84, cz);
    setColor(slabs, i, kinds[s.k]);
  });
  commit(slabs, true);
  slabs.userData.shardWidth = cx / nz;
  slabs.userData.fullWidth = cx;
  slabs.userData.brick = { cx, cy, cz };
  const spin = new Group();
  spin.name = 'rank-lattice';
  spin.position.y = BASE + 0.12 + ly / 2;
  kit.root.add(spin);
  spin.add(slabs);
  // Full-model ghost frame around each rank: a shard sits inside the outline of what it doesn't own.
  const frames = new LineSegments(kit.bag.add(boxEdges(centres, cx, cy, cz)), lineMat(kit, CLAY.ink, 1, 0.22));
  frames.name = 'rank-frames';
  spin.add(frames);
  if (zero > 0) {
    // Partition brackets on every sharded tier: 0 on DDP, then 1 / 2 / 3 tiers for ZeRO-1 / 2 / 3.
    const bt = Math.min(1.6, Math.max(1, cMin / 0.26));
    const br = instanced(kit, roundedBoxGeo(kit, 0.03, 1, 1, 0.01), clayMat(kit, CLAY.navy, { roughness: 0.7 }), total * zero, 'zero-brackets');
    let b = 0;
    for (const [x, y, z] of centres)
      for (let k = 0; k < 3; k++) {
        if (!sharded[k]) continue;
        setTRS(br, b++, x + cx / 2 + 0.02 * bt, y - cy / 2 + h * (k + 0.5), z, 0, 0, 0, bt, h * 0.7, cz * 0.5);
      }
    commit(br);
    spin.add(br);
  }

  // Axis links as thin clay rods, coloured per axis (a little thicker on big bricks).
  const rodR = Math.min(0.032, Math.max(0.018, cMin * 0.07));
  const links: { p: number[]; d: number[]; col: string }[] = [];
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++) {
        const p = [at(x, nx, sx), at(y, ny, sy), at(z, nz, sz)];
        if (x + 1 < nx) links.push({ p, d: [sx, 0, 0], col: theme.accent.cyan });
        if (y + 1 < ny) links.push({ p, d: [0, sy, 0], col: theme.accent.magenta });
        if (z + 1 < nz) links.push({ p, d: [0, 0, sz], col: theme.accent.gold });
      }
  const rodGeo = kit.bag.add(new CylinderGeometry(1, 1, 1, kit.seg(8, 6)));
  // Per rod: its axis (0 TP, 1 PP, 2 DP) and the PP row of its lower end, for the comm pulses.
  const rodAxis = new Int8Array(links.length), rodRow = new Int8Array(links.length);
  let rods: InstancedMesh | null = null;
  if (links.length) {
    rods = instanced(kit, rodGeo, instanceClay(kit, { roughness: 0.7 }), links.length, 'axis-links');
    const pitchY = sy;
    links.forEach((l, k) => {
      setAlong(rods!, k, l.p[0] + l.d[0] / 2, l.p[1] + l.d[1] / 2, l.p[2] + l.d[2] / 2, l.d[0], l.d[1], l.d[2], rodR, Math.hypot(l.d[0], l.d[1], l.d[2]), rodR);
      setColor(rods!, k, l.col);
      rodAxis[k] = l.d[0] !== 0 ? 0 : l.d[1] !== 0 ? 1 : 2;
      rodRow[k] = Math.round(l.p[1] / pitchY + (ny - 1) / 2);
    });
    commit(rods, true);
    spin.add(rods);
  }
  const ppLinks = links.filter((l) => l.d[1] !== 0);
  const collarGeo = kit.bag.add(new TorusGeometry(0.04, 0.012, 6, kit.seg(16, 8)));
  const collarS = rodR / 0.018;
  // PP rod markers sit in the visible gap between two stacked bricks.
  const gapY = sy - cy;
  if (sched === 'interleaved' && ppLinks.length) {
    // Model chunks per PP rank: divider ticks along each PP rod.
    const ticks = instanced(kit, collarGeo, clayMat(kit, theme.accent.gold, { roughness: 0.6 }), ppLinks.length * vStages, 'vstage-ticks');
    let t = 0;
    for (const l of ppLinks) for (let j = 0; j < vStages; j++) setTRS(ticks, t++, l.p[0], l.p[1] + cy / 2 + (gapY * (j + 1)) / (vStages + 1), l.p[2], Math.PI / 2, 0, 0, collarS);
    commit(ticks);
    spin.add(ticks);
  }
  if (sched === 'dualpipe' && ppLinks.length) {
    const marks = instanced(kit, collarGeo, instanceClay(kit, { roughness: 0.6 }), ppLinks.length * 2, 'dualpipe-markers');
    ppLinks.forEach((l, j) => {
      setTRS(marks, j * 2, l.p[0], l.p[1] + cy / 2 + gapY * 0.33, l.p[2], Math.PI / 2, 0, 0, collarS);
      setTRS(marks, j * 2 + 1, l.p[0], l.p[1] + cy / 2 + gapY * 0.67, l.p[2], Math.PI / 2, 0, 0, collarS);
      setColor(marks, j * 2, CLAY.cream);
      setColor(marks, j * 2 + 1, theme.accent.coral);
    });
    commit(marks, true);
    spin.add(marks);
  }
  if (hasEp && nz > 1) {
    // MoE all-to-all between the DP ranks of each stage: an X of rods over each neighbouring pair.
    const n = nx * ny * (nz - 1) * 2;
    const epRods = instanced(kit, rodGeo, clayMat(kit, theme.accent.magenta, { roughness: 0.65 }), n, 'ep-links');
    let k = 0;
    for (let x = 0; x < nx; x++)
      for (let y = 0; y < ny; y++)
        for (let z = 0; z + 1 < nz; z++) {
          const px = at(x, nx, sx), py = at(y, ny, sy) + cy / 2 + 0.025, pz = at(z, nz, sz) + sz / 2;
          for (const s of [-1, 1]) {
            const dx = s * cx * 0.7;
            setAlong(epRods, k++, px, py, pz, dx, 0, sz, 0.012, Math.hypot(dx, sz), 0.012);
          }
        }
    commit(epRods);
    spin.add(epRods);
  }
  let cpBeads: InstancedMesh | null = null;
  const CP_R = 1.2;
  if (cp > 1) {
    const ring = clayMesh(kit, kit.bag.add(new TorusGeometry(CP_R, 0.022, kit.seg(8, 6), kit.seg(96, 48))), theme.accent.teal, { roughness: 0.65 }, 'cp-ring');
    ring.rotation.x = Math.PI / 2;
    ring.position.y = spin.position.y;
    kit.root.add(ring);
    cpBeads = instanced(kit, ballGeo(kit, 0.05), clayMat(kit, theme.accent.teal, { roughness: 0.6 }), Math.min(8, Math.round(cp)), 'cp-beads');
    kit.root.add(cpBeads);
  }
  // Base plate under the lattice, sized to its footprint; it turns with the lattice (a turntable),
  // and FOOT_MAX keeps every corner on the round plinth at any angle.
  const footW = Math.min(FOOT_MAX, lx + 0.16), footD = Math.min(FOOT_MAX, lz + 0.16);
  const foot = clayMesh(kit, roundedBoxGeo(kit, footW, 0.06, footD, 0.03), CLAY.boneLight, { roughness: 0.85 }, 'lattice-foot');
  foot.position.y = BASE + 0.03 - spin.position.y;
  spin.add(foot);

  // Pipeline schedule (Narayanan et al. 2021): with p stages and m micro-batches per step, stage s
  // works for m slots out of S = m + p − 1 and idles for the rest (the bubble); interleaving with v
  // chunks gives each stage v·m shorter slots in the same span, DualPipe feeds micro-batches from
  // both ends so no stage waits more than ⌊(p−1)/2⌋ slots. Rows sample the real stages.
  const pReal = Math.max(1, Math.round(pp));
  const dpReal = Math.max(1, dp);
  const mReal = Math.max(1, Math.round(ctx.sim?.context.derived?.microBatchesPerStep ?? ctx.config.training.globalBatchSeqs / (dpReal * Math.max(1, ctx.config.training.microBatchSeqs))));
  const vReal = Math.max(1, Math.round(virtualStages));
  const slotsS = pipeSlots(pReal, mReal, sched, vReal);
  const workW = pipeWork(mReal, sched, vReal);
  const rowStage = new Int16Array(ny);
  for (let r = 0; r < ny; r++) rowStage[r] = ny > 1 ? Math.round((r * (pReal - 1)) / (ny - 1)) : 0;
  const busy = new Float32Array(ny);
  const mbIndex = new Int32Array(ny);
  spin.userData.pipe = { p: pReal, m: mReal, slots: slotsS, bubble: pipeBubble(pReal, mReal, sched, vReal) };
  // One micro-batch bead per stage row, left of the lattice: it sits on the stage while it works
  // and is handed to the next stage (forward up, backward down).
  let beads: InstancedMesh | null = null;
  const beadX = -lx / 2 - 0.09;
  if (ny > 1) {
    beads = instanced(kit, ballGeo(kit, Math.min(0.06, cy * 0.3)), instanceClay(kit, { roughness: 0.6 }), ny, 'microbatch-beads');
    spin.add(beads);
  }
  // Per-DP-rank local gradient size: different data shards → different gradients until reduced.
  const LOCAL_GRAD = [1.15, 0.8, 1.1, 0.7];

  const cream = new Color(CLAY.cream), coral = new Color(theme.accent.coral), idleC = new Color(CLAY_IDLE), gold = new Color(theme.accent.gold), tmp = new Color();
  const rodCols = [new Color(theme.accent.cyan), new Color(theme.accent.magenta), new Color(theme.accent.gold)];
  const clock = phaseClock();
  const bump = (row: number, w: number) => (w < 0 ? 0 : Math.exp(-(((row + 0.5) / ny - w) ** 2) * 20));
  /** Smooth 0 → 1 → 0 window over [a, b] of the phase. */
  const win = (x: number, a: number, b: number) => (x <= a || x >= b ? 0 : Math.sin((Math.PI * (x - a)) / (b - a)));
  // Wave crests per frame, preallocated (interleaved runs up to 4 forward crests).
  const fwdWaves = new Float32Array(4);
  const backWaves = new Float32Array(1);
  // Reduced-motion still: the moment each stage is most characteristic.
  const RM_PHASE: TrainingPhase = zero === 3 ? 'forward' : zero === 2 ? 'backward' : 'sync';
  const RM_T = zero >= 2 ? 0.5 : 0.25;
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.parallelism },
    update(a) {
      const rm = reducedMotion();
      const phase = rm ? RM_PHASE : a.phase;
      const pt = rm ? RM_T : a.phaseT;
      const act = rm ? 1 : a.activity;
      spin.rotation.y = rm ? 0.35 : Math.sin(a.t * 0.3) * 0.5;
      const sync = phase === 'sync';
      const fb = phase === 'forward' || phase === 'backward';
      const bwd = phase === 'backward';
      // Wave crests: forward rises through the stages, backward falls; interleaved runs several
      // chunk crests, DualPipe one each way at once.
      const main = phase === 'forward' ? pt : bwd ? 1 - pt : -1;
      let nF = 0, nB = 0;
      if (fb) {
        if (sched === 'dualpipe') {
          fwdWaves[nF++] = pt;
          backWaves[nB++] = 1 - pt;
        } else if (sched === 'interleaved') {
          for (let k = 0; k < vStages; k++) fwdWaves[nF++] = (main + k) / vStages;
        } else fwdWaves[nF++] = main;
      }
      kit.root.userData.waveCount = nF + nB;
      // Pipeline occupancy per row (1 busy, 0 in the bubble).
      const tau = pt * slotsS;
      let busySum = 0;
      for (let r = 0; r < ny; r++) {
        if (!fb || ny <= 1) {
          busy[r] = 1;
          mbIndex[r] = 0;
        } else {
          const st = stageStart(rowStage[r], pReal, sched, bwd);
          busy[r] = stageBusy(tau, st, workW);
          mbIndex[r] = Math.max(0, Math.floor(tau - st));
        }
        busySum += busy[r];
      }
      spin.userData.busy = busySum / ny;
      const optWin = sync ? win(pt, 0.35, 0.75) : 0;
      for (let j = 0; j < rest.length; j++) {
        const s = rest[j];
        let gF = 0, gB = 0;
        for (let k = 0; k < nF; k++) gF = Math.max(gF, bump(s.row, fwdWaves[k]));
        for (let k = 0; k < nB; k++) gB = Math.max(gB, bump(s.row, backWaves[k]));
        gF *= act;
        gB *= act;
        const g = Math.max(gF, gB);
        let w = s.w, ox = s.ox, sh = 1, glow = gF;
        // ZeRO-3: per-layer weight all-gather as the stage computes (forward and backward).
        if (s.k === 0 && zero === 3 && fb) {
          w = lerp(s.w, cx, g);
          ox = lerp(s.ox, 0, g);
        }
        if (s.k === 1) {
          // Each DP rank's local gradient differs (its own data shard) until it is reduced: DDP /
          // ZeRO-1 all-reduce it in sync, ZeRO-2+ reduce-scatter it as soon as the layer is done.
          const zIdx = Math.round(s.z / sz + (nz - 1) / 2);
          const lf = nz > 1 ? LOCAL_GRAD[zIdx & 3] : 1;
          const rowc = (s.row + 0.5) / ny;
          if (zero >= 2) {
            if (bwd) {
              w = lerp(s.w, cx, g);
              ox = lerp(s.ox, 0, g);
              sh = lerp(1, lf, g);
            }
          } else if (bwd) sh = lerp(1, lf, smoothstep(rowc + 0.12, rowc - 0.12, 1 - pt));
          else if (sync) {
            sh = lerp(lf, 1, smoothstep(0.05, 0.5, pt));
            glow = win(pt, 0, 0.55) * act;
          }
        }
        if (s.k === 2 && sync) {
          sh = 1 + 0.3 * optWin * act;
          glow = optWin * act;
        }
        if (s.k === 0 && sync) glow = (zero === 1 || zero === 2 ? win(pt, 0.65, 1) : 0.6 * optWin) * act;
        setTRS(slabs, j, s.x + ox, s.y, s.z, 0, 0, 0, w * 0.92, h * 0.84 * sh, cz);
        tmp.copy(kinds[s.k]).lerp(cream, 0.55 * glow).lerp(coral, 0.5 * gB);
        // Stages waiting in the pipeline bubble sit dim.
        if (fb && ny > 1) tmp.lerp(idleC, 0.65 * (1 - busy[s.row]));
        setColor(slabs, j, tmp);
      }
      commit(slabs, true);
      if (rods) {
        // Comm pulses: TP all-reduces twice per sub-block pass (Megatron f / g), PP hands
        // activations up (forward) or gradients down (backward) between stages, DP reduces
        // gradients in sync (DDP / ZeRO-1), all-gathers updated shards (ZeRO-1/2) or all-gathers
        // and reduce-scatters layer by layer in the passes (ZeRO-3 / ZeRO-2).
        const strobe = slotsS <= 12;
        const frac = tau - Math.floor(tau);
        const tpBeat = strobe ? Math.pow(0.5 + 0.5 * Math.cos(Math.PI * 4 * frac), 6) : 0.5;
        const ppBeat = strobe ? Math.pow(0.5 + 0.5 * Math.cos(Math.PI * 2 * frac), 8) : 0.6;
        for (let k = 0; k < rodAxis.length; k++) {
          const ax = rodAxis[k], r = rodRow[k];
          let q = 0;
          if (ax === 0) q = fb ? busy[r] * tpBeat : 0;
          else if (ax === 1) q = fb ? Math.min(busy[r], busy[Math.min(ny - 1, r + 1)]) * ppBeat : 0;
          else if (sync) q = (zero <= 1 ? win(pt, 0, 0.55) : 0) + (zero === 1 || zero === 2 ? win(pt, 0.65, 1) : 0);
          else if (fb) q = zero === 3 || (zero === 2 && bwd) ? bump(r, main) : 0;
          tmp.copy(rodCols[ax]).lerp(bwd && ax === 1 ? coral : cream, 0.7 * q * act);
          setColor(rods, k, tmp);
        }
        commit(rods, true);
      }
      if (beads) {
        const many = slotsS > 16;
        for (let r = 0; r < ny; r++) {
          const b = busy[r];
          const y = at(r, ny, sy);
          setTRS(beads, r, beadX, y, 0, 0, 0, 0, Math.max(1e-3, fb ? b : 0));
          setColor(beads, r, many || (mbIndex[r] & 1) === 0 ? cream : gold);
        }
        commit(beads, true);
      }
      if (cpBeads) {
        // Ring attention: KV blocks circulate one way in forward, back the other way in backward.
        const ph = rm ? 0 : clock(a, phase === 'forward' ? 1 : bwd ? -1 : 0.2);
        const n = cpBeads.count;
        for (let i = 0; i < n; i++) {
          const ang = (i / n) * Math.PI * 2 + ph * 1.5;
          setTRS(cpBeads, i, Math.cos(ang) * CP_R, spin.position.y, Math.sin(ang) * CP_R);
        }
        commit(cpBeads);
      }
    },
  });
}
