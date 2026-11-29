import {
  BoxGeometry,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  Euler,
  Float32BufferAttribute,
  Group,
  LatheGeometry,
  Matrix4,
  Mesh,
  type MeshPhysicalMaterial,
  Quaternion,
  Shape,
  TorusGeometry,
  Vector2,
  Vector3,
  type InstancedMesh,
} from 'three';
import { reducedMotion } from '@/ui/motion';
import type { Params, Theme, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Anim, type Kit } from '../lib/kit';
import { clayMat, glassMat } from '../lib/materials';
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
export interface WordTile {
  /** Column (0..7, left to right) and row (0 = top) on the word wall. */
  col: number;
  row: number;
  field: Field;
  /** Mantissa bits TF32 tensor cores drop (FP32 storage, 10-bit mantissa compute). */
  truncated: boolean;
  /** Bit index in reading order (0 = sign; FP8's E4M3 ↔ E5M2 boundary is bit 5). */
  bit: number;
}

/** Field of bit `b` (0 = sign) for an `e`-bit exponent. */
const fieldOf = (b: number, e: number): Field => (b === 0 ? 0 : b <= e ? 1 : 2);
type PrecisionFmt = 'fp32' | 'bf16' | 'fp8' | 'nvfp4';
/** Bits per word and exponent bits per format (FP8 drawn as E4M3, NVFP4 as E2M1). */
const WORD_BITS: Record<PrecisionFmt, number> = { fp32: 32, bf16: 16, fp8: 8, nvfp4: 4 };
const WORD_EXP: Record<PrecisionFmt, number> = { fp32: 8, bf16: 8, fp8: 4, nvfp4: 2 };
/** Tiles per row of the word wall (one byte). */
export const WALL_COLS = 8;

/**
 * One word as an IEEE-style bit diagram: tiles in reading order sign → exponent → mantissa, eight to
 * a row, top row first. FP32 = 4 rows, BF16 = 2, FP8 = 1, NVFP4 = half a row. BF16 keeps FP32's 8
 * exponent tiles and cuts the mantissa; with TF32 the 13 trailing FP32 mantissa bits are truncated.
 */
export function wordTiles(fmt: PrecisionFmt, tf32: boolean): WordTile[] {
  const tiles: WordTile[] = [];
  for (let b = 0; b < WORD_BITS[fmt]; b++) tiles.push({ col: b % WALL_COLS, row: Math.floor(b / WALL_COLS), field: fieldOf(b, WORD_EXP[fmt]), truncated: fmt === 'fp32' && tf32 && b >= 19, bit: b });
  return tiles;
}

/** Word-wall geometry: tile pitch, tile face, tile thickness and the stand under the wall. */
const TILE_P = 0.22;
const TILE_S = 0.19;
const TILE_D = 0.15;
const STAND_H = 0.12;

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

/** Rail geometry (glyph-local): the quantiser stands on a stem above the word wall (FP32's crown is at y ≈ 0.04). */
const RAIL_Y = 0.95;
const RAIL_X0 = -0.9;
const RAIL_X1 = 0.9;
const RAIL_H = 0.045;
/** Ticks closer than this (world units, at full scale) merge into the comb; ticks are 0.03 wide so they stay apart. */
const TICK_MIN = 0.05;
/** BF16 rail: one tick per BF16 ULP around the weight, this many ULPs across. */
const ULP_SPAN = 6;
/** BF16 rail: an optimizer update of this many ULPs per step (below half an ULP → lost in BF16). */
const ULP_UPDATE = 0.3;
/** Per-step block amax (rail fraction, 0.3..0.92) of the tensor the quantiser bead belongs to. */
export const railAmax = (k: number): number => 0.3 + 0.62 * h01(k * 0.731 + 5.1);

/**
 * Precision: a word wall on a stand facing the viewer, one thick clay tile per bit in reading order
 * (sign magenta → exponent gold → mantissa cyan, eight to a row, like an IEEE bit diagram), so the
 * wall's size is the bit count: FP32 4 rows, BF16 2, FP8 1, NVFP4 half a row. BF16 has FP32's eight
 * gold tiles and far fewer cyan ones. A pulse runs along the word in reading order in forward and
 * back in backward. Mixed-precision formats add the gold FP32 master-weight ring.
 * - FP32: with TF32 the 13 trailing mantissa tiles recess into unpainted clay (19/32 active in
 *   matmuls) and the pulse runs clearly faster (TF32 tensor cores, ~8× FP32 FMA peak on A100).
 * - BF16: FP32 gradient accumulation adds a coral ring that swells in backward / sync.
 * - FP8: the hybrid recipe (per-tensor delayed scaling) flips E4M3 in forward to E5M2 in backward
 *   (one mantissa tile turns exponent); blockwise (DeepSeek-V3) and MXFP8 stay E4M3 throughout. The
 *   recipe shows as one tensor orb, eight block studs or four MX brackets; the activation cache
 *   wafer is thin FP8 or a thicker BF16 slab.
 * - NVFP4: a 4-tile E2M1 word, an amber E4M3 block-scale tile beside it, the gold FP32 tensor-scale
 *   apex on top and an optional violet Hadamard frame that twists 45° in backward; stochastic
 *   rounding dithers the tiles in backward.
 * - Quantiser rail (above the wall): FP8 / NVFP4 draw the format's representable codes (finer
 *   E4M3 in forward, coarser E5M2 in a hybrid backward, eight E2M1 codes); a cream true value snaps to the
 *   nearest code (coral rounding error) against an amber scale stop at the tensor / block amax.
 *   Tensorwise delayed scaling sets the stop from the amax history, so a new spike clips at it
 *   until the next step rescales; MXFP8 rounds the stop up to a power of two. BF16 instead shows
 *   the master-weight story: one tick per BF16 ULP, a gold FP32 master accumulating 0.3-ULP
 *   updates and a BF16 bead that only moves when the master crosses half an ULP, while a grey
 *   "no master" cube keeps rounding each update away. FP32 shows a continuous comb.
 */
export function buildPrecision(params: Params, theme: Theme, ctx: VisualBuildContext, fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4'): VisualHandle {
  const kit = createKit(theme, ctx, `precision-${fmt}`);
  const tf32Param = bool(params, 'tf32', true);
  const tf32 = fmt === 'fp32' && (ctx.sim ? ctx.sim.context.numerics?.computeDtype === 'tf32' : tf32Param);
  const layout = wordTiles(fmt, tf32);
  const n = layout.length;
  const cols = Math.min(WALL_COLS, n);
  const rows = Math.ceil(n / WALL_COLS);
  // TF32 tensor cores run ~8× FP32 FMA peak (A100: 156 vs 19.5 TFLOPS); the pulse is just clearly faster.
  const waveRate = tf32 ? 3 : 1;
  const recipe = fmt === 'fp8' ? str(params, 'recipe', 'tensorwise') : fmt === 'nvfp4' ? 'nvfp4' : 'none';
  // Only the hybrid recipe (per-tensor delayed scaling) keeps gradients in E5M2; blockwise and MXFP8 use E4M3 throughout.
  const hybrid = fmt === 'fp8' && recipe === 'tensorwise';
  glyphPlinth(kit, 'precision');

  // Stand: a navy pedestal on the plinth with a slate backing board the tiles sit against.
  const wallW = cols * TILE_P;
  const wallH = rows * TILE_P;
  const halfW = wallW / 2;
  const halfH = wallH / 2;
  const pedestal = clayMesh(kit, roundedBoxGeo(kit, Math.min(0.9, wallW), STAND_H, 0.3, 0.03), CLAY.navy, { roughness: 0.75 }, 'word-stand');
  pedestal.position.set(0, BASE + STAND_H / 2, -0.02);
  kit.root.add(pedestal);
  const wall = new Group();
  wall.name = 'word-wall';
  wall.position.y = BASE + STAND_H + halfH;
  wall.userData.waveRate = waveRate;
  wall.userData.rows = rows;
  wall.userData.cols = cols;
  kit.root.add(wall);
  // The Hadamard twist turns the data (tiles, backer, frame), not the scales.
  const twist = new Group();
  twist.name = 'hadamard-twist';
  wall.add(twist);
  const backer = clayMesh(kit, roundedBoxGeo(kit, wallW + 0.06, wallH + 0.06, 0.05, 0.02), CLAY.slate, { roughness: 0.85 }, 'word-backer');
  backer.position.z = -TILE_D / 2 - 0.02;
  twist.add(backer);
  /** Top of the wall (backer rim) in wall-local y; scales and the rail stem build up from here. */
  const wallTop = halfH + 0.03;

  const cells = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.18), instanceClay(kit, { roughness: 0.7 }), n, 'bit-cells');
  twist.add(cells);
  const tileX = new Float32Array(n), tileY = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    tileX[k] = (layout[k].col - (cols - 1) / 2) * TILE_P;
    tileY[k] = halfH - (layout[k].row + 0.5) * TILE_P;
  }
  const paint = [new Color(theme.accent.magenta), new Color(theme.accent.gold), new Color(theme.accent.cyan)];
  const idle = new Color(CLAY_IDLE);
  let e5m2 = false;
  const paintCells = () => {
    for (let k = 0; k < n; k++) {
      const c = layout[k];
      const f = e5m2 && c.bit === 5 ? 1 : c.field;
      setColor(cells, k, c.truncated ? idle : paint[f]);
    }
    commit(cells, true);
  };
  paintCells();
  cells.userData.truncated = layout.filter((c) => c.truncated).length;
  cells.userData.fields = [0, 1, 2].map((f) => layout.filter((c) => c.field === f).length);

  const master = fmt === 'fp32' ? null : masterRing(kit, theme, 1.04, BASE + 0.035);
  let gradRing: Mesh | null = null;
  if (fmt === 'bf16' && bool(params, 'fp32Grads', false)) {
    gradRing = clayMesh(kit, kit.bag.add(new TorusGeometry(0.8, 0.03, kit.seg(10, 6), kit.seg(96, 48))), theme.accent.coral, { roughness: 0.6 }, 'fp32-grad-ring');
    gradRing.rotation.x = Math.PI / 2;
    gradRing.position.y = BASE + 0.03;
    kit.root.add(gradRing);
  }

  /** Top of whatever crowns the wall on its axis (wall-local y). */
  let crown = wallTop;
  if (fmt === 'fp8') {
    const amber = clayMat(kit, theme.accent.amber, { roughness: 0.6 });
    let marks: InstancedMesh;
    if (recipe === 'blockwise') {
      // DeepSeek-V3 fine-grained scaling: one amax per 1×128 / 128×128 tile → a row of studs on the plinth.
      marks = instanced(kit, roundedBoxGeo(kit, 0.07, 0.07, 0.07, 0.02), amber, 8, 'scale-markers');
      for (let i = 0; i < 8; i++) setTRS(marks, i, (i - 3.5) * 0.12, BASE + 0.035 - wall.position.y, 0.26);
    } else if (recipe === 'mxfp8') {
      // Blackwell MX: hardware E8M0 micro-scales, clamped on both ends of the word, front and back.
      marks = instanced(kit, roundedBoxGeo(kit, 0.06, wallH + 0.1, 0.06, 0.02), clayMat(kit, theme.accent.cyan, { roughness: 0.6 }), 4, 'scale-markers');
      for (let i = 0; i < 4; i++) setTRS(marks, i, (i % 2 ? 1 : -1) * (halfW + 0.06), 0, (i < 2 ? 1 : -1) * 0.06);
    } else {
      // Per-tensor delayed scaling: one amax-history orb crowning the wall.
      marks = instanced(kit, ballGeo(kit, 0.1), amber, 1, 'scale-markers');
      setTRS(marks, 0, 0, wallTop + 0.1, 0);
      crown = wallTop + 0.2;
    }
    commit(marks);
    wall.add(marks);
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
    // Two-level scaling x = s_tensor · s_block · q: an E4M3 scale tile per 16-element block beside
    // the word, the FP32 tensor scale on top.
    const block = clayMesh(kit, roundedBoxGeo(kit, 0.2, 0.2, TILE_D, 0.04), theme.accent.amber, { roughness: 0.6 }, 'block-scale');
    block.position.x = halfW + 0.2;
    wall.add(block);
    const stem = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.02, 0.02, 0.08, 8)), CLAY.navy, { roughness: 0.7 });
    stem.position.y = wallTop + 0.04;
    const apex = clayMesh(kit, ballGeo(kit, 0.09), theme.accent.gold, { roughness: 0.55 }, 'tensor-scale');
    apex.position.y = wallTop + 0.17;
    crown = wallTop + 0.26;
    wall.add(stem, apex);
    if (hadamard) {
      // Violet frame braced with an X across the word's face (the H₁₆ rotation of the Wgrad GEMM).
      const zf = TILE_D / 2 + 0.015;
      const fx = halfW + 0.015, fy = halfH + 0.015;
      frame = instanced(kit, kit.bag.add(new CylinderGeometry(1, 1, 1, kit.seg(8, 6))), clayMat(kit, theme.accent.violet, { roughness: 0.65 }), 6, 'hadamard-frame');
      const r = 0.016;
      setAlong(frame, 0, 0, fy, zf, 1, 0, 0, r, 2 * fx + r, r);
      setAlong(frame, 1, 0, -fy, zf, 1, 0, 0, r, 2 * fx + r, r);
      setAlong(frame, 2, fx, 0, zf, 0, 1, 0, r, 2 * fy + r, r);
      setAlong(frame, 3, -fx, 0, zf, 0, 1, 0, r, 2 * fy + r, r);
      setAlong(frame, 4, 0, 0, zf, fx, fy, 0, r * 0.8, 2 * Math.hypot(fx, fy), r * 0.8);
      setAlong(frame, 5, 0, 0, zf, fx, -fy, 0, r * 0.8, 2 * Math.hypot(fx, fy), r * 0.8);
      commit(frame);
      twist.add(frame);
    }
  }
  /** Crown of the wall in glyph space: the rail stem stands on it. */
  const crownY = wall.position.y + crown;

  /* Quantiser rail: a ruler on a stem above the word wall showing how values round in this format.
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
  const stemBottom = crownY;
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
  const setBwd = hybrid ? codesOf(fmtBwd) : setFwd;
  const tickCount = ulpMode ? ULP_SPAN + 1 : lowBit ? Math.max(setFwd.codes.length, setBwd.codes.length) : 0;
  let ticks: InstancedMesh | null = null;
  if (tickCount) {
    // Fat ticks (0.03 wide, ≥ TICK_MIN apart) so the code density still reads at ~60 px.
    ticks = instanced(kit, roundedBoxGeo(kit, 0.03, 0.09, 0.07, 0.008), clayMat(kit, CLAY.navy, { roughness: 0.7 }), tickCount, 'quant-ticks');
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
    for (let i = 0; i <= ULP_SPAN; i++) setTRS(ticks!, i, RAIL_X0 + (W * i) / ULP_SPAN, railTop + 0.045, 0);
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
      const bwdSet = e5m2;
      const set = bwdSet ? setBwd : setFwd;
      const f = bwdSet ? fmtBwd : fmtFwd;
      const target = stopFor(k);
      stopDisp = rm || !railInit ? target : stopDisp + (target - stopDisp) * Math.min(1, a.dt * 8);
      railInit = true;
      const nT = set.codes.length;
      for (let i = 0; i < nT; i++) setTRS(ticks!, i, railX((stopDisp * set.codes[i]) / f.cmax), railTop + 0.045, 0);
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
      if (hybrid) {
        // Hybrid FP8 (tensorwise): E4M3 activations / weights forward, E5M2 gradients backward.
        const want = a.phase === 'backward' || a.phase === 'sync';
        if (want !== e5m2) {
          e5m2 = want;
          paintCells();
        }
      }
      updateRail(a);
      const tw = hadamard && a.phase === 'backward' ? Math.PI / 4 : 0;
      twist.rotation.y += (tw - twist.rotation.y) * Math.min(1, a.dt * 8);
      const rm = reducedMotion();
      const dither = sr && a.phase === 'backward';
      const tick = Math.floor(a.t * 12);
      // Pulse front along the word in reading order (reversed in backward); off under reduced motion.
      const w = rm ? -9 : ((a.t * 0.6 * waveRate) % 1) * 1.6 - 0.3;
      const back = a.phase === 'backward';
      const gain = 0.3 + 0.7 * a.activity;
      for (let k = 0; k < n; k++) {
        const c = layout[k];
        const pos = (c.bit + 0.5) / n;
        const g = gaussBump((back ? 1 - pos : pos) - w, 60) * gain;
        let s = TILE_S * (c.truncated ? 0.56 : 1) * (1 + 0.14 * g);
        const d = TILE_D * (c.truncated ? 0.5 : 1);
        let jx = 0, jy = 0, jz = c.truncated ? -TILE_D * 0.25 : 0.05 * g;
        if (dither) {
          const h = Math.sin((tick + 1) * 12.9898 + k * 78.233) * 43758.5453;
          const r = h - Math.floor(h);
          jx = (r - 0.5) * 0.04;
          jy = (((r * 7.31) % 1) - 0.5) * 0.04;
          jz += (((r * 3.17) % 1) - 0.5) * 0.04;
          s *= 0.94 + 0.12 * r;
        }
        setTRS(cells, k, tileX[k] + jx, tileY[k] + jy, jz, 0, 0, 0, s, s, d);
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

/** Absmax studs per moment for 8-bit Adam: finer blocks → more scales (log2(block) 6..13). */
const STUDS_BY_LOG2 = [14, 13, 11, 10, 8, 6, 5, 4];

/** One Newton–Schulz step on a singular value (cubic: σ ← 1.5σ − 0.5σ³, converges to 1). */
const nsStep = (s: number): number => 1.5 * s - 0.5 * s * s * s;
/** Muon momentum's singular values before orthogonalisation: far enough off 1 to read at ~60 px. */
const SKEW: [number, number, number] = [1.5, 0.45, 1.0];

/** AdamW / 8-bit Adam decay rates: β₁ = 0.9 (fast EMA), β₂ = 0.95 (the LLM-pretraining default). */
export const BETA1 = 0.9;
export const BETA2 = 0.95;
/** 8-bit Adam display codes: m-pointer notches per turn and halo levels per unit √v̂ (int8 has 256; drawn coarser). */
export const Q_ANG = 16;
export const Q_SIZE = 6;
/** Descent direction −g of step k relative to the bowl's downhill direction (a steady offset plus noise), and |g|. */
export const gradAngle = (k: number): number => 0.6 + 1.7 * (h01(k * 1.37 + 0.2) - 0.5);
export const gradMag = (k: number): number => 0.55 + 0.45 * h01(k * 0.91 + 7.3);
/** Mean of `gradAngle`: the noise sits around it, so `angle − GRAD_MEAN` is the deviation from downhill. */
const GRAD_MEAN = 0.6;

export interface AdamState {
  mx: number;
  my: number;
  v: number;
}
/**
 * Raw Adam moments after step k from zero init (no bias correction): m = Σ (1−β₁)β₁^(k−j) g_j as a
 * 2-vector (angles from `gradAngle`), v = Σ (1−β₂)β₂^(k−j) |g_j|². Truncated where β^(k−j) < 1e-3.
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

/* Loss bowl shared by the four optimizer glyphs: a paraboloid bowl the parameter ball rolls down. */
/** Bowl radius (inner surface out to the rim) and depth: depth / radius = 0.4, clearly concave. */
const DISH_R = 0.9;
const DISH_D = 0.36;
/** Thin wall and the rounded rim bead (radius) that runs round the lip. */
const DISH_WALL = 0.035;
/** Short foot ring the bowl stands on. */
const DISH_FOOT = 0.03;
/** Parameter ball: the bowl is 4.5 ball radii across, so ball, halo and pointer are the hero. */
const BALL_R = 0.2;
/** Steps per descent: the ball starts PATH_R0 out, walks in, then re-seeds near the rim at a new angle. */
export const DESCENT_STEPS = 4;
const PATH_R0 = 0.78;
/** Learning rate in path units: a full step (m̂/√v̂ = 1) moves the ball 0.24 · path scale (≈ 0.21 on the plinth bowl). */
const LR = 0.24;
/** The bowl is slightly skewed, so downhill points 0.4 rad off the centre and the walk spirals in. */
const SWIRL = 0.4;
/** Muon's orthogonalised update has a fixed scale (unit singular values): every step is this × LR. */
const MUON_STEP = 0.9;
/** Bowl surface centre (its minimum) for a bowl standing on the plinth. */
const DISH_Y0 = BASE + DISH_FOOT + DISH_WALL;
/** Raised bowl for Adafactor (its factor field fills the plinth below); same 0.4 depth ratio. */
const ADA_DISH = { R: 0.55, D: 0.22, y0: BASE + 0.66, ball: 0.12 };
/** Muon's gimbal rings ring the ball (radius at unit singular values), centred just above it. */
const GIMBAL_R = 0.32;
const GIMBAL_LIFT = 0.1;
/** Muon's ball is a little smaller so the rings (radius 0.32) clear it even while it is skewed. */
const MUON_BALL_R = 0.18;

/** Halo radius for an RMS second moment √v̂, round a ball of radius r. */
const haloFromRms = (s: number, r = BALL_R): number => r * (1.25 + 1.1 * Math.min(1.1, Math.max(0, s)));
/** Radius of the v halo round the ball for a second moment v̂: grows with √v̂. */
export function haloRadius(vHat: number): number {
  return haloFromRms(Math.sqrt(Math.max(0, vHat)));
}
/** Adam step length in path units, lr·|m̂| / (√v̂ + ε), capped at lr: a bigger v̂ (halo) shortens it. */
export function adamStepLen(mHat: number, vHat: number): number {
  return LR * Math.min(1, Math.abs(mHat) / (Math.sqrt(Math.max(0, vHat)) + 1e-8));
}

/** Height of a bowl's inner surface at radius r (paraboloid: the loss rises with distance from the minimum). */
const dishY = (r: number, R: number, D: number, y0: number): number => y0 + D * Math.min(1, (r / R) * (r / R));
/** Surface slope dy/dr of the bowl at radius r. */
const dishSlope = (r: number, R: number, D: number): number => (r >= R ? 0 : (2 * D * r) / (R * R));
/** Inner surface height of the plinth bowl at radius r (exported for the tests). */
export const bowlSurfaceY = (r: number): number => dishY(r, DISH_R, DISH_D, DISH_Y0);
/** Ball-centre height for a ball of radius b resting on a bowl at radius r: tangent to the slope. */
const restY = (r: number, b: number, R: number, D: number, y0: number): number => {
  const s = dishSlope(r, R, D);
  return dishY(r, R, D, y0) + b * Math.sqrt(1 + s * s);
};
/** Ball-centre height on the plinth bowl at radius r (exported for the tests). */
export const ballRestY = (r: number, b = BALL_R): number => restY(r, b, DISH_R, DISH_D, DISH_Y0);

/**
 * Thin-walled clay loss bowl (inner surface minimum at `y0`) on a short foot, with a rounded rim
 * bead, an inner surface shaded from pale at the rim to a deeper tone at the minimum (so the
 * concavity reads on every stage tone), and three slate contour rings on the inner slope.
 */
function lossDish(kit: Kit, R: number, D: number, y0: number, name: string, tint: string): Group {
  const g = new Group();
  g.name = name;
  const w = DISH_WALL * (0.6 + 0.4 * (R / DISH_R));
  const n = kit.seg(24, 12);
  const footR = 0.32 * R;
  const footY = y0 - w - DISH_FOOT;
  // Outer shell: foot, outer wall (the inner paraboloid pushed down and out by the wall) and the rim bead.
  const outer: Vector2[] = [new Vector2(0, footY), new Vector2(footR, footY), new Vector2(footR, y0 - w)];
  const Ro = R + w;
  for (let i = 1; i <= n; i++) {
    const r = footR + ((Ro - footR) * i) / n;
    outer.push(new Vector2(r, dishY((r * R) / Ro, R, D, y0) - w));
  }
  const rimC = new Vector2(R + w / 2, y0 + D);
  for (let i = 0; i <= 8; i++) {
    const th = -Math.PI / 2 + (i / 8) * (Math.PI * 1.5);
    outer.push(new Vector2(rimC.x + (w / 2 + 0.006) * Math.cos(th), rimC.y + (w / 2 + 0.006) * Math.sin(th)));
  }
  g.add(clayMesh(kit, kit.bag.add(new LatheGeometry(outer, kit.seg(64, 32))), CLAY.boneLight, { roughness: 0.85, side: DoubleSide }, `${name}-shell`));
  // Inner surface, rim → minimum, vertex-shaded toward `tint` near the bottom.
  const inner: Vector2[] = [];
  for (let i = n; i >= 0; i--) {
    const r = (R * i) / n;
    inner.push(new Vector2(r, dishY(r, R, D, y0)));
  }
  const innerGeo = kit.bag.add(new LatheGeometry(inner, kit.seg(64, 32)));
  const pos = innerGeo.getAttribute('position');
  const cols = new Float32Array(pos.count * 3);
  const rimCol = new Color(CLAY.boneLight), deep = new Color(CLAY.boneLight).lerp(new Color(tint), 0.42), c = new Color();
  for (let i = 0; i < pos.count; i++) {
    const t = 1 - Math.min(1, Math.hypot(pos.getX(i), pos.getZ(i)) / R);
    c.copy(rimCol).lerp(deep, Math.pow(t, 1.4));
    cols[i * 3] = c.r;
    cols[i * 3 + 1] = c.g;
    cols[i * 3 + 2] = c.b;
  }
  innerGeo.setAttribute('color', new Float32BufferAttribute(cols, 3));
  const innerMat = instanceClay(kit, { roughness: 0.8, side: DoubleSide });
  innerMat.vertexColors = true;
  g.add(mesh(kit, innerGeo, innerMat, `${name}-bowl`));
  // Contour rings on the inner slope: level sets of the loss at three heights (ellipses in view).
  const tube = 0.008 * (0.6 + 0.4 * (R / DISH_R));
  [0.38, 0.64, 0.86].forEach((f, i) => {
    const r = f * R;
    const ring = clayMesh(kit, kit.bag.add(new TorusGeometry(r, tube, 6, kit.seg(64, 32))), CLAY.slate, { roughness: 0.8 }, `${name}-contour-${i}`);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = dishY(r, R, D, y0) + tube * 0.8;
    g.add(ring);
  });
  const dot = clayMesh(kit, puckGeo(kit, 0.05 * (R / DISH_R), 0.012), CLAY.navy, { roughness: 0.7 }, `${name}-minimum`);
  dot.position.y = y0 + 0.004;
  g.add(dot);
  g.userData = { R, D, y0, rimR: rimC.x, rimTop: rimC.y + w / 2 + 0.006, bottom: footY };
  kit.root.add(g);
  return g;
}

/** Arrow lying along local +X from the ball surface: a unit shaft (scale.x = length) and a cone head. */
function stateArrow(kit: Kit, color: string, shaftR: number, headR: number, headH: number, name: string): { group: Group; shaft: Mesh; head: Mesh } {
  const shaftGeo = kit.bag.add(new CylinderGeometry(shaftR, shaftR, 1, kit.seg(10, 6)));
  shaftGeo.rotateZ(-Math.PI / 2);
  shaftGeo.translate(0.5, 0, 0);
  const headGeo = kit.bag.add(new ConeGeometry(headR, headH, kit.seg(14, 8)));
  headGeo.rotateZ(-Math.PI / 2);
  headGeo.translate(headH / 2, 0, 0);
  const mat = clayMat(kit, color, { roughness: 0.6 });
  const group = new Group();
  group.name = name;
  const shaft = mesh(kit, shaftGeo, mat, `${name}-shaft`);
  const head = mesh(kit, headGeo, mat, `${name}-head`);
  group.add(shaft, head);
  kit.root.add(group);
  return { group, shaft, head };
}

/** Shortest-way angle interpolation. */
const lerpAngle = (a: number, b: number, t: number): number => {
  let d = b - a;
  d -= Math.PI * 2 * Math.round(d / (Math.PI * 2));
  return a + d * t;
};

/**
 * Optimizer: a cobalt parameter ball rolling down a thin-walled clay loss bowl (paraboloid, depth 0.4
 * of its radius, rounded rim, inner surface deepening toward the navy minimum, slate contour rings on
 * the slope). The ball rests on the slope (its height follows the profile), so every sync is one
 * visible roll downhill; fading cobalt discs on the slope keep the last few positions. The ball starts on the rim, spirals in over `DESCENT_STEPS` steps (the
 * bowl is slightly skewed, so downhill is 0.4 rad off the centre) and then re-seeds outward at a new
 * angle, so there is always a step to see.
 * - AdamW: m is a cyan pointer from the ball along the slope (its smoothed direction, length ∝ |m̂|). In backward a
 *   coral −gradient arrow grows from the ball; early in sync m swings 1−β₁ = 10% of the way toward it
 *   (the EMA) while v, a magenta halo round the ball with radius ∝ √v̂, eases to its new size; then
 *   the ball steps along m by lr·m̂/(√v̂+ε): a bigger halo, a shorter step. Decoupled weight decay
 *   squeezes the ball, separate from the step. BF16 state: thinner pointer and halo.
 * - 8-bit Adam: the same update, but the state is drawn at a quarter of AdamW's volume (half-thickness
 *   pointer and halo), on a code grid: the pointer sits on one of 16 notches round the ball and the
 *   halo on one of a few radii; in sync they glide to the FP32 result, then snap back to the grid at
 *   requantisation while the larger block-absmax studs on the rim flash (finer blocks → more studs).
 * - Muon: the three gimbal rings round the ball (travelling with it) are the momentum matrix's columns: unequal and skewed
 *   off square in forward; in sync each Newton–Schulz puck on the rim hops and its step rounds them
 *   toward three equal, orthogonal circles (U Vᵀ) while the precession unwinds; then the ball takes a
 *   fixed-length step (the orthogonalised update has unit singular values). The ellipsoid ball shows
 *   the same singular values.
 * - Adafactor: solid row (amber) / column (teal) factor bars, the only second-moment state stored, ease
 *   to their new EMA in sync on the β̂₂ = 1 − t^−0.8 schedule; the glass pillars are their outer
 *   product R Cᵀ / ΣR, reconstructed on the fly, not stored (unfactored: solid violet pillars, one
 *   stored value per parameter). The dish sits on a post over the field; the ball steps by
 *   g/√v̂ with update clipping (no momentum, so it zig-zags), or along a cyan m pointer with β₁ > 0.
 */
export function buildOptimizer(params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'adamw' | 'adam8bit' | 'muon' | 'adafactor'): VisualHandle {
  const kit = createKit(theme, ctx, `optimizer-${kind}`);
  glyphPlinth(kit, 'optimizer');
  const masterBytes = ctx.sim?.context.numerics?.masterWeightBytes ?? (ctx.config.slots.precision?.moduleId === 'fp32' ? 0 : 4);
  const hasMaster = masterBytes > 0;
  const adam = kind === 'adamw' || kind === 'adam8bit';
  const q8 = kind === 'adam8bit';
  const ada = kind === 'adafactor';
  const adaMomentum = ada && bool(params, 'momentum', false);
  // Dish geometry: full size on the plinth, or the small raised dish over Adafactor's factor field.
  const dR = ada ? ADA_DISH.R : DISH_R;
  const dD = ada ? ADA_DISH.D : DISH_D;
  const dY0 = ada ? ADA_DISH.y0 : DISH_Y0;
  const ballR = ada ? ADA_DISH.ball : kind === 'muon' ? MUON_BALL_R : BALL_R;
  /** Path scale: path units → this bowl (the seed sits 1.1 ball radii inside the rim). */
  const ps = (dR - ballR * 1.1) / PATH_R0;
  const dish = lossDish(kit, dR, dD, dY0, 'loss-dish', theme.accent.cobalt);
  const rimR = dish.userData.rimR as number, rimTop = dish.userData.rimTop as number;
  const orb = coreOrb(kit, theme.accent.cobalt, ballR, 2);
  orb.shell.name = 'param-orb';
  kit.root.add(orb.shell);
  let post: Mesh | null = null;
  if (ada) {
    // Slim bone post through the gap at the field's centre up to the raised dish.
    const postH = (dish.userData.bottom as number) - BASE + 0.02;
    post = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.045, 0.06, postH, kit.seg(16, 8))), CLAY.bone, { roughness: 0.85 }, 'dish-post');
    post.position.y = BASE + postH / 2 - 0.01;
    kit.root.add(post);
  }
  // Step trail: flattened discs lying on the slope where the ball stood earlier in this descent,
  // older = smaller and paler.
  const TRAIL_R = Math.max(0.08, ballR * 0.48);
  const trail = instanced(kit, puckGeo(kit, TRAIL_R, 0.02), instanceClay(kit, { roughness: 0.65 }), DESCENT_STEPS, 'step-trail');
  trail.userData.discRadius = TRAIL_R;
  kit.root.add(trail);

  interface Moon {
    m: Mesh;
    r: number;
    speed: number;
    tilt: number;
    phase: number;
    cy: number;
  }
  const moons: Moon[] = [];
  const addMoon = (geo: BufferGeometry, color: string, r: number, speed: number, tilt: number, phase: number, name: string, cy: number, tube = 0.014) => {
    const m = mesh(kit, geo, clayMat(kit, color, { roughness: 0.6 }), name);
    kit.root.add(m);
    orbitRing(kit, r, tilt, tube).position.y = cy;
    moons.push({ m, r, speed, tilt, phase, cy });
  };
  // m pointer (Adam variants, Adafactor with momentum), −g arrow and v halo (Adam variants).
  const bf16 = kind === 'adamw' && str(params, 'stateDtype', 'fp32') === 'bf16';
  /** State thickness: 8-bit codes at half AdamW's (a quarter of the volume), BF16 at 1/√2 (half). */
  const thick = q8 ? 0.5 : bf16 ? Math.SQRT1_2 : 1;
  const SHAFT_R = 0.036 * thick, HEAD_R = 0.078 * thick, HEAD_H = 0.13, HALO_TUBE = 0.028 * thick, HALO_GEO_R = 0.4;
  let mArrow: ReturnType<typeof stateArrow> | null = null;
  let gArrow: ReturnType<typeof stateArrow> | null = null;
  let halo: Mesh | null = null;
  let notches: InstancedMesh | null = null;
  let studs: InstancedMesh | null = null;
  if (adam || adaMomentum) {
    mArrow = stateArrow(kit, theme.accent.cyan, ada ? 0.022 : SHAFT_R, ada ? 0.05 : HEAD_R, ada ? 0.085 : HEAD_H, adam ? 'moment-m' : 'momentum-arrow');
  }
  if (adam) {
    gArrow = stateArrow(kit, theme.accent.coral, 0.022, 0.055, 0.1, 'grad-bead');
    gArrow.group.visible = false;
    // Torus laid flat in its geometry, so the mesh can be tilted to the bowl's surface normal.
    const haloGeo = kit.bag.add(new TorusGeometry(HALO_GEO_R, HALO_TUBE, kit.seg(8, 6), kit.seg(64, 32)));
    haloGeo.rotateX(Math.PI / 2);
    halo = clayMesh(kit, haloGeo, theme.accent.magenta, { roughness: 0.6 }, 'moment-v');
    kit.root.add(halo);
    // Reference state volume (pointer at unit length + halo at the reference radius), for the 25% check.
    kit.root.userData.stateVolume = Math.PI * SHAFT_R * SHAFT_R * 1 + (Math.PI * HEAD_R * HEAD_R * HEAD_H) / 3 + 2 * Math.PI * Math.PI * HALO_GEO_R * HALO_TUBE * HALO_TUBE;
    if (q8) {
      // The m code grid: 16 notches round the ball (they ride with it, fixed in direction).
      notches = instanced(kit, roundedBoxGeo(kit, 0.06, 0.035, 0.02, 0.007), clayMat(kit, CLAY.navy, { roughness: 0.7 }), Q_ANG, 'code-notches');
      for (let i = 0; i < Q_ANG; i++) {
        const a = (i / Q_ANG) * Math.PI * 2;
        setTRS(notches, i, Math.cos(a) * (BALL_R + 0.04), 0, Math.sin(a) * (BALL_R + 0.04), 0, -a, 0);
      }
      commit(notches);
      kit.root.add(notches);
      // Block-wise quantisation scales: one absmax stud per block of m and of v, round the dish rim.
      const blockSize = num(params, 'blockSize', 2048, 64, 8192);
      const l2 = Math.round(Math.log2(blockSize));
      const per = STUDS_BY_LOG2[Math.min(STUDS_BY_LOG2.length - 1, Math.max(0, l2 - 6))];
      studs = instanced(kit, roundedBoxGeo(kit, 0.085, 0.13, 0.085, 0.025), clayMat(kit, theme.accent.amber, { roughness: 0.65 }), per * 2, 'quant-blocks');
      for (let i = 0; i < per * 2; i++) {
        const ang = ((i + 0.5) / (per * 2)) * Math.PI * 2;
        const [x, y, z] = onHoop(rimR, 0, rimTop + 0.05, ang);
        setTRS(studs, i, x, y, z, 0, -ang, 0);
      }
      commit(studs);
      studs.userData.studsPerHoop = per;
      kit.root.add(studs);
    }
  }
  let master: Mesh | null = null;
  if (adam && hasMaster) master = masterRing(kit, theme, 1.06, BASE + 0.03, q8 ? 0.022 : 0.03);

  let gimbal: Group | null = null;
  const rings: Mesh[] = [];
  const axes: Mesh[] = [];
  /** Right-singular basis of the Muon momentum (rows), so M = diag(σ)·Bᵀ has columns σ ⊙ b_i. */
  const Bm = new Float32Array(9);
  let pucks: InstancedMesh | null = null;
  let nsSteps = 0;
  if (kind === 'muon') {
    gimbal = new Group();
    gimbal.name = 'ns-gimbal';
    const colors = [theme.accent.cyan, theme.accent.magenta, theme.accent.gold];
    const ringGeo = kit.bag.add(new TorusGeometry(GIMBAL_R, 0.03, kit.seg(10, 6), kit.seg(96, 48)));
    const axisGeo = kit.bag.add(new CylinderGeometry(0.022, 0.022, GIMBAL_R * 2.1, kit.seg(10, 6)));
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
    // One Newton–Schulz puck per iteration, on an arc along the front of the bowl rim.
    nsSteps = Math.round(num(params, 'nsSteps', 5, 1, 10));
    pucks = instanced(kit, puckGeo(kit, 0.06, 0.05), instanceClay(kit, { roughness: 0.7 }), nsSteps, 'ns-pucks');
    for (let i = 0; i < nsSteps; i++) setColor(pucks, i, CLAY.navy);
    commit(pucks, true);
    kit.root.add(pucks);
    const f = num(params, 'adamwFraction', 0.03, 0, 0.5);
    // Embeddings / LM head / norms stay on AdamW: a satellite sized by their share of parameters.
    if (f > 0) addMoon(ballGeo(kit, 0.055 + 0.14 * f), theme.accent.amber, 1.02, 0.6, 0, 1, 'adamw-moon', rimTop + 0.12, 0.01);
  }

  let bars: InstancedMesh | null = null;
  let pillars: InstancedMesh | null = null;
  const NF = 6;
  const R0 = new Float32Array(NF), C0 = new Float32Array(NF);
  const grid = (i: number) => -0.6 + (i * 1.2) / (NF - 1);
  let factored = true;
  if (ada) {
    factored = bool(params, 'factored', true);
    const rand = seeded('adafactor');
    for (let i = 0; i < NF; i++) {
      R0[i] = 0.35 + rand() * 0.65;
      C0[i] = 0.35 + rand() * 0.65;
    }
    const pillarGeo = roundedBoxGeo(kit, 1, 1, 1, 0.15);
    pillarGeo.translate(0, 0.5, 0);
    if (factored) {
      // Rank-1 second moment V ≈ R Cᵀ / ΣR: solid row factors (amber) and column factors (teal) are
      // all that is stored; the glass pillars are reconstructed from them.
      bars = instanced(kit, pillarGeo, instanceClay(kit, { roughness: 0.7 }), NF * 2, 'factor-bars');
      for (let i = 0; i < NF; i++) {
        setColor(bars, i, theme.accent.amber);
        setColor(bars, NF + i, theme.accent.teal);
      }
      commit(bars, true);
      kit.root.add(bars);
      pillars = instanced(kit, pillarGeo, glassMat(kit, CLAY.navy, { opacity: 0.22, roughness: 0.4 }), NF * NF, 'outer-product');
    } else {
      // Unfactored: the full per-parameter second moment, a dense bed of solid (stored) pillars.
      pillars = instanced(kit, pillarGeo, clayMat(kit, theme.accent.violet, { roughness: 0.7 }), NF * NF, 'full-second-moment');
    }
    kit.root.add(pillars);
  }

  // Per-step optimizer state (prev = after the last step, next = after this step's update).
  const sPrev: AdamState = { mx: 0, my: 0, v: 0 }, sNext: AdamState = { mx: 0, my: 0, v: 0 }, sTmp: AdamState = { mx: 0, my: 0, v: 0 };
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
  /** Adafactor's scalar √v̂ for the ball's step (β̂₂ schedule over g²). */
  const adaRms = (k: number): number => {
    let v = 0;
    for (let j = Math.max(0, k - 60); j <= k; j++) {
      const b = j === Math.max(0, k - 60) && j > 0 ? 0 : adafactorBeta(j + 1);
      const g = gradMag(j);
      v = b * v + (1 - b) * g * g;
    }
    return Math.sqrt(v);
  };
  /** m̂ direction (relative to downhill) and |m̂| after step j, bias-corrected. */
  let mRel = 0, mHat = 0, vHat = 0;
  const momentsAt = (j: number) => {
    adamMoments(j, sTmp);
    const bc1 = 1 - Math.pow(BETA1, j + 1), bc2 = 1 - Math.pow(BETA2, j + 1);
    mRel = Math.atan2(sTmp.my, sTmp.mx) - GRAD_MEAN;
    mHat = Math.hypot(sTmp.mx, sTmp.my) / bc1;
    vHat = sTmp.v / bc2;
  };

  // The descent walk of the current episode: positions p_e0 … p_(k+1) in dish units (× ps on screen).
  const PX = new Float32Array(DESCENT_STEPS + 1), PZ = new Float32Array(DESCENT_STEPS + 1);
  /** Step k: trail index j (0 = the seed), world angles of m before / after, of −g, the step length, |m̂|, √v̂. */
  const st = { j: 0, angMp: 0, angMn: 0, angG: 0, len: 0, u: 0, mP: 0, mN: 0, vsP: 0, vsN: 0, hopX: 0, hopZ: 0, hop: false };
  /** Walks steps e0 … upto of the episode containing them (fills PX / PZ); returns the last step's angle bookkeeping. */
  const walk = (upto: number) => {
    const e0 = upto - (upto % DESCENT_STEPS);
    const e = e0 / DESCENT_STEPS;
    const seedA = 0.7 + 2.39996 * e; // golden-angle re-seeds round the rim
    PX[0] = PATH_R0 * Math.cos(seedA);
    PZ[0] = PATH_R0 * Math.sin(seedA);
    let angPrevStep = Number.NaN;
    for (let j = e0; j <= upto; j++) {
      const i = j - e0;
      const x = PX[i], z = PZ[i];
      const r = Math.hypot(x, z);
      const down = Math.atan2(-z, -x) + SWIRL;
      let rel: number, len: number;
      if (adam || kind === 'muon' || adaMomentum) {
        momentsAt(j);
        rel = mRel;
        len = kind === 'muon' ? LR * MUON_STEP : adam ? adamStepLen(mHat, vHat) : LR * Math.min(1, mHat / (adaRms(j) + 1e-8));
      } else {
        rel = gradAngle(j) - GRAD_MEAN;
        len = LR * Math.min(1, gradMag(j) / (adaRms(j) + 1e-8)); // update clipping at RMS 1
      }
      const a = down + rel;
      // Never overshoot the minimum in the drawing: the ball always ends closer than it started.
      const radial = Math.cos(a - (down - SWIRL));
      len = Math.max(0, Math.min(len, 1.5 * r * Math.max(0, radial)));
      PX[i + 1] = x + Math.cos(a) * len;
      PZ[i + 1] = z + Math.sin(a) * len;
      if (j === upto) {
        st.j = i;
        st.len = len;
        st.angMn = a;
        st.angG = down + gradAngle(j) - GRAD_MEAN;
        // m before this update, in the previous step's frame (so the pointer doesn't jump at the boundary).
        st.angMp = Number.isNaN(angPrevStep) ? down + (adam || adaMomentum ? prevRel(j) : rel) : angPrevStep;
      }
      angPrevStep = a;
    }
  };
  const prevRel = (j: number) => {
    if (j <= 0) return 0;
    adamMoments(j - 1, sTmp);
    return Math.atan2(sTmp.my, sTmp.mx) - GRAD_MEAN;
  };

  let stateStep = Number.NaN;
  const loadStep = (k: number) => {
    if (k === stateStep) return;
    stateStep = k;
    st.hop = false;
    if (k > 0 && k % DESCENT_STEPS === 0) {
      // Re-seed: remember where the last descent ended so the ball can hop back out to the rim.
      walk(k - 1);
      st.hop = true;
      st.hopX = PX[DESCENT_STEPS];
      st.hopZ = PZ[DESCENT_STEPS];
    }
    walk(k);
    if (adam) {
      adamMoments(k - 1, sPrev);
      adamMoments(k, sNext);
      const bp1 = 1 - Math.pow(BETA1, Math.max(1, k)), bp2 = 1 - Math.pow(BETA2, Math.max(1, k));
      const bn1 = 1 - Math.pow(BETA1, k + 1), bn2 = 1 - Math.pow(BETA2, k + 1);
      st.mP = Math.hypot(sPrev.mx, sPrev.my) / bp1;
      st.mN = Math.hypot(sNext.mx, sNext.my) / bn1;
      st.vsP = Math.sqrt(sPrev.v / bp2);
      st.vsN = Math.sqrt(sNext.v / bn2);
      st.u = st.len / LR;
    } else if (adaMomentum) {
      momentsAt(Math.max(0, k - 1));
      st.mP = k > 0 ? mHat : 0;
      momentsAt(k);
      st.mN = mHat;
    }
    if (ada) {
      if (k > 0) foldFactors(k - 1, Rp, Cp, Vp);
      else {
        Rp.fill(0);
        Cp.fill(0);
        Vp.fill(0);
      }
      foldFactors(k, Rn, Cn, Vn);
    }
  };
  /** Surface normal of the bowl at world (x, z), into `out`. */
  const normalAt = (x: number, z: number, out: Vector3) => {
    const k2 = dishSlope(1, dR, dD); // slope per unit radius: dy/dr = k2·r
    const r = Math.hypot(x, z);
    return r >= dR ? out.set(0, 1, 0) : out.set(-k2 * x, 1, -k2 * z).normalize();
  };

  const clock = phaseClock();
  let psi = 0; // Muon gimbal precession angle (unwinds to 0 as NS orthogonalises)
  let psi0 = 0;
  let wasSync = false;
  const navy = new Color(CLAY.navy), gold = new Color(theme.accent.gold);
  const amberC = new Color(theme.accent.amber), creamC = new Color(CLAY.cream);
  const cobaltC = new Color(theme.accent.cobalt), paleC = new Color(CLAY.boneLight), tmpC = new Color();
  const studMat = studs ? (studs.material as MeshPhysicalMaterial) : null;
  const P = new Vector3(), D = new Vector3(), N = new Vector3(), S3 = new Vector3();
  const Qn = new Quaternion(), M4 = new Matrix4();
  const AX_Y = new Vector3(0, 1, 0), AX_Z = new Vector3(0, 0, 1);
  /** Lays an arrow at the ball, pointing at world angle `ang` with total length `len` (≥ head). */
  const placeArrow = (ar: { group: Group; shaft: Mesh; head: Mesh }, x: number, y: number, z: number, ang: number, len: number, headH: number) => {
    ar.group.position.set(x, y, z);
    // Lies along the slope: pitched by the bowl's gradient in the pointing direction.
    const r = Math.hypot(x, z);
    const g = r >= dR ? 0 : dishSlope(1, dR, dD) * (x * Math.cos(ang) + z * Math.sin(ang));
    ar.group.rotation.set(0, -ang, Math.atan(g));
    const shaft = Math.max(0.01, len - headH);
    ar.shaft.position.x = ballR * 0.9;
    ar.shaft.scale.x = shaft;
    ar.head.position.x = ballR * 0.9 + shaft;
  };
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.optimizer },
    update(a) {
      const rm = reducedMotion();
      // Reduced motion holds step 14 just after its update: m and v moved, ball stepped, trail behind it.
      const phase = rm ? 'sync' : a.phase;
      const pt = rm ? 1 : a.phaseT;
      const k = rm ? 14 : Math.max(0, a.stepIndex);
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
        hoopInto(P, mo.r, mo.tilt, mo.cy, mo.phase + ph * mo.speed);
        mo.m.position.copy(P);
        mo.m.rotation.y = ph;
      }
      if (master) master.scale.setScalar(1 + 0.025 * pulse);
      // Ball position: hop out to the new seed early in a re-seeded step's forward, step along the update in sync.
      const stepAt = kind === 'muon' ? [0.7, 0.95] : ada ? [0.55, 0.9] : [0.5, 0.86];
      const es = sync ? smoothstep(stepAt[0], stepAt[1], pt) : 0;
      const j = st.j;
      let bx = lerp(PX[j], PX[j + 1], es), bz = lerp(PZ[j], PZ[j + 1], es), lift = 0;
      if (st.hop && phase === 'forward' && !rm) {
        const e = smoothstep(0, 0.5, pt);
        bx = lerp(st.hopX, PX[0], e);
        bz = lerp(st.hopZ, PZ[0], e);
        lift = 0.3 * ps * Math.sin(Math.PI * e);
      }
      const sy = orb.shell.scale.y;
      const wx = bx * ps, wz = bz * ps;
      const wy = restY(Math.hypot(wx, wz), ballR * (kind === 'muon' ? sy : 1), dR, dD, dY0) + lift;
      orb.shell.position.set(wx, wy, wz);
      orb.shell.rotation.y = rm ? 0 : ph * 0.4;
      orb.shell.userData.step = st.len * es * ps;
      orb.shell.userData.stepLen = st.len * ps;
      orb.shell.userData.dist = Math.hypot(wx, wz);
      if (post) {
        post.position.x = 0;
        post.position.z = 0;
      }
      // Trail: this descent's earlier positions (the one just left appears once the ball has moved off it).
      const shown = j + (es > 0.3 ? 1 : 0);
      for (let i = 0; i < DESCENT_STEPS; i++) {
        if (i < shown && !(st.hop && phase === 'forward')) {
          const age = (shown - i) / DESCENT_STEPS; // 1/E … 1
          const x = PX[i] * ps, z = PZ[i] * ps;
          // A flattened disc lying on the slope (tilted to the surface normal).
          const sc = 1 - 0.35 * age;
          normalAt(x, z, N);
          Qn.setFromUnitVectors(AX_Y, N);
          P.set(x, dishY(Math.hypot(x, z), dR, dD, dY0) + 0.012, z);
          trail.setMatrixAt(i, M4.compose(P, Qn, S3.set(sc, 1, sc)));
          setColor(trail, i, tmpC.copy(cobaltC).lerp(paleC, 0.15 + 0.6 * age));
        } else setTRS(trail, i, 0, dY0, 0, 0, 0, 0, 1e-4);
      }
      commit(trail, true);
      trail.userData.shown = st.hop && phase === 'forward' ? 0 : shown;
      if (adam && mArrow && gArrow && halo) {
        // m swings toward the gradient and v eases to its new size early in sync, before the ball steps.
        const em = sync ? smoothstep(0.05, 0.35, pt) : 0;
        const ev = sync ? smoothstep(0.3, 0.55, pt) : 0;
        const requant = q8 && sync && pt >= 0.88;
        let th: number, mag: number, vs: number;
        if (q8) {
          // Stored as 8-bit codes: start on the grid, glide to the FP32 result, snap back on requantise.
          th = requant ? quantA(st.angMn) : lerpAngle(quantA(st.angMp), st.angMn, em);
          mag = requant ? quantS(st.mN) : lerp(quantS(st.mP), st.mN, em);
          vs = requant ? quantS(st.vsN) : lerp(quantS(st.vsP), st.vsN, ev);
        } else {
          th = lerpAngle(st.angMp, st.angMn, em);
          mag = lerp(st.mP, st.mN, em);
          vs = lerp(st.vsP, st.vsN, ev);
        }
        placeArrow(mArrow, wx, wy, wz, th, 0.14 + 0.3 * Math.min(1.2, mag), HEAD_H);
        mArrow.group.userData.ema = mag;
        mArrow.group.userData.angle = th;
        const hr = haloFromRms(vs);
        // The halo rings the ball's equator, parallel to the slope under it.
        halo.position.set(wx, wy, wz);
        halo.quaternion.setFromUnitVectors(AX_Y, normalAt(wx, wz, N));
        halo.scale.set(hr / HALO_GEO_R, 1, hr / HALO_GEO_R);
        halo.userData.ema = vs;
        halo.userData.radius = hr;
        orb.shell.userData.update = st.u;
        if (notches) {
          notches.position.set(wx, wy, wz);
          notches.quaternion.copy(halo.quaternion);
        }
        if (studMat) studMat.color.copy(amberC).lerp(creamC, requant ? Math.sin(Math.PI * Math.min(1, (pt - 0.88) / 0.12)) : 0);
        // −g arrow: grows from the ball in backward, is absorbed into m early in sync.
        const gl = 0.12 + 0.3 * gradMag(k);
        let gs = 0;
        if (bwd) gs = smoothstep(0, 0.9, pt);
        else if (sync && pt < 0.45) gs = 1 - smoothstep(0.1, 0.45, pt);
        gArrow.group.visible = gs > 0.001;
        placeArrow(gArrow, wx, wy, wz, st.angG, gl * Math.max(0.05, gs), 0.1);
        gArrow.group.scale.setScalar(Math.max(0.05, gs));
        if (kind === 'adamw') orb.shell.scale.setScalar(1 - 0.12 * pulse); // decoupled weight decay
      }
      if (adaMomentum && mArrow) {
        const em = sync ? smoothstep(0.05, 0.4, pt) : 0;
        const mag = lerp(st.mP, st.mN, em);
        placeArrow(mArrow, wx, wy, wz, lerpAngle(st.angMp, st.angMn, em), 0.1 + 0.18 * Math.min(1.2, mag), 0.085);
      }
      if (gimbal && pucks) {
        if (sync && !wasSync) psi0 = psi;
        const idx = Math.min(nsSteps - 1, Math.floor(pt * nsSteps));
        let sx = SKEW[0], sy2 = SKEW[1], sz = SKEW[2];
        if (sync) {
          const applied = idx + 1;
          for (let s = 0; s < applied; s++) {
            sx = nsStep(sx);
            sy2 = nsStep(sy2);
            sz = nsStep(sz);
          }
          psi = psi0 * (1 - applied / nsSteps);
        } else psi += ph - prev;
        if (rm) psi = 0;
        orb.shell.scale.set(sx, sy2, sz);
        gimbal.rotation.set(psi * 0.9, psi * 1.3, psi * 0.4);
        // The rings travel with the ball, centred just above it.
        // (Height from the unsquashed ball, so a squashed ellipsoid never drags the rings into the plinth.)
        gimbal.position.set(wx, restY(Math.hypot(wx, wz), ballR, dR, dD, dY0) + GIMBAL_LIFT + lift, wz);
        // Rings = columns of M = diag(σ)·Bᵀ: unequal and skewed until σ → 1 makes them orthonormal.
        for (let i = 0; i < 3; i++) {
          D.set(sx * Bm[i * 3], sy2 * Bm[i * 3 + 1], sz * Bm[i * 3 + 2]);
          const len = D.length();
          D.multiplyScalar(1 / len);
          rings[i].quaternion.setFromUnitVectors(AX_Z, D);
          rings[i].scale.setScalar(len);
          axes[i].quaternion.setFromUnitVectors(AX_Y, D);
          axes[i].scale.set(1, len, 1);
        }
        const rimY = rimTop + 0.025;
        for (let i = 0; i < nsSteps; i++) {
          const ang = Math.PI / 2 + (i - (nsSteps - 1) / 2) * 0.2;
          let lift2: number;
          if (rm) lift2 = 0;
          else if (sync) lift2 = i === idx ? 0.14 * Math.sin(Math.PI * (pt * nsSteps - idx)) : 0;
          else lift2 = 0.05 * Math.max(0, Math.sin(ph * 3 - i * 0.9)) ** 2;
          setTRS(pucks, i, Math.cos(ang) * rimR, rimY + lift2, Math.sin(ang) * rimR);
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
          for (let q = 0; q < NF; q++) {
            let h: number;
            if (bars) h = 0.06 + 0.38 * (meanR > 1e-6 ? (r * lerp(Cp[q], Cn[q], e)) / meanR : 0);
            else h = 0.06 + 0.38 * lerp(Vp[i * NF + q], Vn[i * NF + q], e);
            const wd = bars ? 0.08 : 0.13;
            setTRS(pillars, i * NF + q, grid(q), BASE, grid(i), 0, 0, 0, wd, Math.min(0.5, h), wd); // stays under the raised dish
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

type RcMode = 'none' | 'selective' | 'full';
/** Layer slabs in the recompute glyph (each slab is a transformer layer, in every mode). */
const RC_N = 6;
/**
 * Per-layer saved activations in sbh units (Korthikanti et al. 2022): 34 for the linear / norm /
 * MLP tensors plus 5as/h for the eager attention core (scores, softmax, dropout mask); 0 under
 * FlashAttention, which keeps only O(s) softmax statistics. The layer input alone is 2.
 */
const RC_BODY = 34;
const RC_INPUT = 2;
/** Body share modern selective recompute also drops: both norm outputs (4) and the MLP activation (8). */
const RC_SEL_BODY = 12;
/** Height share of a fully checkpointed layer's slab: only its input is kept (drawn thicker than 2/34 so it reads). */
const RC_SLIVER = 0.25;
const rcCoreUnits = (fused: boolean, nHeads: number, seqLen: number, dModel: number) =>
  fused ? 0 : Math.min(2000, (5 * Math.max(1, nHeads) * Math.max(1, seqLen)) / Math.max(1, dModel));
/** Glyph layers full checkpointing flattens for a checkpointedPct, spread evenly up the stack. */
const rcFlatCount = (mode: RcMode, pct: number) => (mode === 'full' ? Math.round((Math.min(100, Math.max(0, pct)) / 100) * RC_N) : 0);
const rcFlat = (i: number, nFlat: number) => (i * nFlat) % RC_N < nFlat;

/**
 * Activation memory per glyph layer (`out[i]`, kept share of one un-checkpointed layer) and the
 * peak held at once as a share of no recompute: every layer's kept activations plus the working
 * buffer of the one real layer being recomputed (a whole layer for full; the attention core and
 * selective ops for selective), over `nLayers` real layers.
 * - none: 34 + 5as/h per layer, nothing recomputed;
 * - selective: drops the attention core and the norm / MLP-activation outputs (34 − 12 kept);
 * - full: a checkpointed layer keeps only its input (2), the rest keep everything.
 */
export function activationWeights(mode: RcMode, checkpointedPct: number, fused: boolean, nHeads: number, seqLen: number, dModel: number, nLayers = RC_N, out = new Float32Array(RC_N)): number {
  const full = RC_BODY + rcCoreUnits(fused, nHeads, seqLen, dModel);
  const nFlat = rcFlatCount(mode, checkpointedPct);
  let sum = 0;
  for (let i = 0; i < RC_N; i++) {
    out[i] = mode === 'selective' ? (RC_BODY - RC_SEL_BODY) / full : mode === 'full' && rcFlat(i, nFlat) ? RC_INPUT / full : 1;
    sum += out[i];
  }
  return sum / RC_N + rcWorkShare(mode, nFlat, full, nLayers);
}
/** Working buffer of the one layer being recomputed, as a share of the whole stack's no-recompute activations. */
function rcWorkShare(mode: RcMode, nFlat: number, full: number, nLayers: number): number {
  const work = mode === 'selective' ? full - (RC_BODY - RC_SEL_BODY) : mode === 'full' && nFlat > 0 ? full : 0;
  return work / (Math.max(1, nLayers) * full);
}

/**
 * Activation checkpointing: six layer slabs on a spindle beside a fat memory gauge and a frosted
 * hourglass. A slab is always one transformer layer:
 * - none: every layer keeps its full slab (with a flag: stored whole), nothing is recomputed;
 * - selective: every layer keeps its body with a notch carved out of the front, the attention core
 *   plus norm / MLP-activation outputs it drops. An amber plug fills the notch as the forward
 *   computes it (then frees it) and again just ahead of the backward gradient (recomputed). With
 *   FlashAttention the core is never stored in any mode and its backward recomputes S on-chip, so
 *   the notch is the cheap norm / activation outputs and the sand is a trickle;
 * - full: each checkpointed layer (checkpointedPct) flattens to a thin input sliver and re-inflates
 *   amber just ahead of the backward gradient as its forward is re-run.
 * - Memory gauge (glass column the height of the stack, left): activation bytes held now as a share
 *   of no recompute (`activationWeights`). It fills as forward stores, peaks at the loss, drains in
 *   backward as gradients free them (plus the recomputed layer's working buffer) and is empty in
 *   sync. The navy ring marks the peak: none 100% > selective > full.
 * - Hourglass: the time cost. It turns over and runs in backward; full at 100% is about one extra
 *   forward pass, selective a trickle.
 */
export function buildRecompute(params: Params, theme: Theme, ctx: VisualBuildContext, mode: RcMode): VisualHandle {
  const kit = createKit(theme, ctx, `recompute-${mode}`);
  glyphPlinth(kit, 'recompute');
  const N = RC_N;
  const fused = ctx.sim?.context.kernel?.fusedAttention ?? ctx.config.slots.kernel?.moduleId !== 'eager-attention';
  const pct = mode === 'full' ? num(params, 'checkpointedPct', 100, 0, 100) : 0;
  const nFlat = rcFlatCount(mode, pct);
  const flat = (i: number) => mode === 'full' && rcFlat(i, nFlat);
  const whole = (i: number) => mode === 'none' || (mode === 'full' && !flat(i));
  // Time cost: full ≈ one extra forward pass at 100%; selective re-runs the core (eager) or only cheap elementwise ops.
  const load = mode === 'selective' ? (fused ? 0.08 : 0.18) : mode === 'full' ? pct / 100 : 0;
  const { nHeads, dModel, nLayers } = ctx.config.model;
  const keptW = new Float32Array(N);
  const peak = activationWeights(mode, pct, fused, nHeads, ctx.config.training.seqLen, dModel, nLayers, keptW);
  const workShare = rcWorkShare(mode, nFlat, RC_BODY + rcCoreUnits(fused, nHeads, ctx.config.training.seqLen, dModel), nLayers);

  // Layer slabs: centred on SX, stacked on a spindle at the back so the notch stays clear.
  const SX = -0.2, SW = 0.66, SH = 0.13, SD = 0.6, STEP = 0.27;
  const y0 = BASE + 0.1;
  const coreShare = 1 - keptW[0];
  const nw = SW * lerp(0.3, 0.5, coreShare), nd = SD * 0.55;
  let slabGeo: BufferGeometry;
  if (mode === 'selective') {
    // Top-view outline with a notch bitten out of the front edge, extruded to the slab height.
    const b = 0.025;
    const hw = SW / 2 - b, hd = SD / 2 - b, hn = nw / 2 + b;
    const s = new Shape();
    s.moveTo(-hw, -hd);
    s.lineTo(-hn, -hd);
    s.lineTo(-hn, -hd + nd);
    s.lineTo(hn, -hd + nd);
    s.lineTo(hn, -hd);
    s.lineTo(hw, -hd);
    s.lineTo(hw, hd);
    s.lineTo(-hw, hd);
    s.lineTo(-hw, -hd);
    slabGeo = slabFromShape(kit, s, SH, b);
    slabGeo.rotateX(-Math.PI / 2); // shape y → −z: the notch faces the viewer, extrusion → height
  } else slabGeo = roundedBoxGeo(kit, SW, SH, SD, 0.04);
  const slabs = instanced(kit, slabGeo, instanceClay(kit, { roughness: 0.72 }), N, 'activations');
  kit.root.add(slabs);
  let plugs: InstancedMesh | null = null;
  if (mode === 'selective') {
    plugs = instanced(kit, roundedBoxGeo(kit, nw - 0.03, SH * 0.9, nd - 0.02, 0.03), clayMat(kit, theme.accent.amber, { roughness: 0.65 }), N, 'recompute-plugs');
    kit.root.add(plugs);
  }
  slabs.userData.notch = mode === 'selective' ? { width: nw, depth: nd, share: coreShare } : null;
  slabs.userData.flat = Array.from({ length: N }, (_, i) => flat(i));

  // Flags on the layers stored whole.
  const poleGeo = kit.bag.add(new CylinderGeometry(0.014, 0.014, 0.26, 6));
  const flagPole = instanced(kit, poleGeo, clayMat(kit, CLAY.navy, { roughness: 0.7 }), N, 'flag-poles');
  const tri = new Shape();
  tri.moveTo(0, 0);
  tri.lineTo(0, -0.11);
  tri.lineTo(0.16, -0.055);
  tri.lineTo(0, 0);
  const flags = instanced(kit, slabFromShape(kit, tri, 0.025, 0.006), clayMat(kit, theme.slot.recompute, { roughness: 0.6, side: DoubleSide }), N, 'checkpoint-flags');
  let nf = 0;
  for (let i = 0; i < N; i++) {
    if (!whole(i)) continue;
    const y = y0 + i * STEP;
    setTRS(flagPole, nf, SX + SW / 2 - 0.03, y + 0.13, SD / 2 - 0.05);
    setTRS(flags, nf, SX + SW / 2 - 0.02, y + 0.25, SD / 2 - 0.05);
    nf++;
  }
  flagPole.count = nf;
  flags.count = nf;
  commit(flagPole);
  commit(flags);
  kit.root.add(flagPole, flags);
  // Spindle posts between the slabs (at the back), so the stack and the slivers stand rather than float.
  const posts = instanced(kit, kit.bag.add(new CylinderGeometry(0.05, 0.05, STEP, 8)), clayMat(kit, CLAY.bone, { roughness: 0.85 }), N, 'slab-posts');
  for (let i = 0; i < N; i++) setTRS(posts, i, SX, y0 + (i - 0.5) * STEP, -SD / 2 + 0.1);
  commit(posts);
  kit.root.add(posts);

  // Hourglass: the bulbs + caps + sand piles turn over in `bulbs`; the falling sand stays upright.
  const HG = 0.78;
  const hourglass = new Group();
  hourglass.name = 'hourglass';
  hourglass.position.set(0.72, BASE + 0.08 + HG, 0);
  const bulbs = new Group();
  bulbs.name = 'hourglass-bulbs';
  hourglass.add(bulbs);
  const pts: Vector2[] = [];
  for (let i = 0; i <= 20; i++) {
    const y = -HG + (2 * HG * i) / 20;
    pts.push(new Vector2(0.06 + 0.28 * Math.pow(Math.abs(y) / HG, 1.4), y));
  }
  const glass = mesh(kit, new LatheGeometry(pts, kit.seg(32, 16)), glassMat(kit, '#ffffff', { opacity: 0.22 }));
  glass.userData.noShadow = true;
  bulbs.add(glass);
  const cap = puckGeo(kit, 0.38, 0.08);
  const capMat = clayMat(kit, CLAY.navy, { roughness: 0.7 });
  for (const s of [-1, 1]) {
    const c = mesh(kit, cap, capMat);
    c.position.y = s * (HG + 0.04);
    bulbs.add(c);
  }
  const sandMat = clayMat(kit, theme.accent.amber, { roughness: 0.8 });
  const topSand = mesh(kit, new ConeGeometry(0.19, 0.3, kit.seg(24, 12)), sandMat, 'top-sand');
  topSand.rotation.x = Math.PI;
  topSand.position.y = 0.46;
  const bottomSand = mesh(kit, new ConeGeometry(0.22, 0.22, kit.seg(24, 12)), sandMat, 'bottom-sand');
  bottomSand.position.y = -HG + 0.11;
  bulbs.add(topSand, bottomSand);
  kit.root.add(hourglass);
  let sand: ReturnType<typeof particleStream> | null = null;
  if (load > 0) {
    sand = particleStream(kit, { count: Math.max(8, Math.round(90 * load)), radiusMin: 0, radiusMax: 0.22, bottom: -HG + 0.02, height: 2 * HG - 0.04, size: 0.035, swirl: 0.2, pinch: 0.2, speed: 0.5 + 0.8 * load, color: theme.accent.amber, phaseMix: 0.3, seed: 'sand' });
    sand.name = 'sand';
    sand.visible = false;
    hourglass.add(sand);
  }
  slabs.userData.recomputeLoad = load;

  // Memory gauge: a fat glass column as tall as the stack; the fill is activation memory held now.
  const G0 = BASE + 0.02;
  const GH = y0 + (N - 1) * STEP + SH / 2 - G0;
  const GX = -0.9, GR = 0.17;
  const gauge = new Group();
  gauge.name = 'memory-gauge';
  gauge.position.set(GX, 0, 0);
  kit.root.add(gauge);
  const tube = mesh(kit, new CylinderGeometry(GR, GR, GH, kit.seg(28, 14), 1, true), glassMat(kit, '#ffffff', { opacity: 0.2 }), 'memory-tube');
  tube.userData.noShadow = true;
  tube.position.y = G0 + GH / 2;
  const fillGeo = kit.bag.add(new CylinderGeometry(GR - 0.03, GR - 0.03, 1, kit.seg(24, 12)));
  fillGeo.translate(0, 0.5, 0);
  const fill = mesh(kit, fillGeo, clayMat(kit, theme.slot.recompute, { roughness: 0.65 }), 'memory-fill');
  fill.position.y = G0;
  const ringGeo = kit.bag.add(new TorusGeometry(GR + 0.01, 0.018, kit.seg(8, 6), kit.seg(28, 14)));
  const peakRing = clayMesh(kit, ringGeo, CLAY.navy, { roughness: 0.7 }, 'memory-peak');
  peakRing.rotation.x = Math.PI / 2;
  peakRing.position.y = G0 + Math.min(1, peak) * GH;
  const rim = clayMesh(kit, ringGeo, CLAY.navy, { roughness: 0.7 }, 'memory-rim');
  rim.rotation.x = Math.PI / 2;
  rim.position.y = G0 + GH;
  const foot = clayMesh(kit, puckGeo(kit, GR + 0.03, 0.05), CLAY.navy, { roughness: 0.7 });
  foot.position.y = BASE;
  gauge.add(tube, fill, peakRing, rim, foot);
  gauge.userData.peak = peak;
  gauge.userData.level = 0;
  gauge.userData.recompute = 0;
  gauge.userData.height = GH;

  const paint = new Color(theme.slot.recompute), amber = new Color(theme.accent.amber), tmp = new Color();
  const layoutSlabs = (phase: TrainingPhase, phaseT: number) => {
    const fwd = phase === 'forward';
    const bwd = phase === 'backward';
    const front = bwd ? 1 - phaseT : phaseT;
    let mem = 0, bump = 0;
    for (let i = 0; i < N; i++) {
      const y = y0 + i * STEP;
      const at = (i + 0.5) / N;
      // Computed as the forward reaches it; recomputed just before the descending gradient arrives.
      const hit = fwd ? gaussBump(phaseT - at, 90) : 0;
      const rec = bwd ? smoothstep(at + 0.16, at + 0.08, front) * smoothstep(at - 0.02, at + 0.02, front) : 0;
      // Stored once the forward pass reaches it; freed once its gradient has been computed.
      const held = fwd ? smoothstep(at - 0.06, at, phaseT) : phase === 'loss' ? 1 : bwd ? smoothstep(at - 0.06, at, front) : 0;
      mem += keptW[i] * held;
      let sy = 1 + 0.2 * hit;
      let k = 0;
      if (flat(i)) {
        k = Math.max(hit, rec);
        sy = lerp(RC_SLIVER, 1, k);
        bump = Math.max(bump, k);
      } else if (plugs) {
        const r = Math.max(hit, rec);
        const s = r > 1e-3 ? r : 1e-3;
        setTRS(plugs, i, SX, y, SD / 2 - nd / 2 - 0.005, 0, 0, 0, s, s, s);
        bump = Math.max(bump, r);
      }
      setTRS(slabs, i, SX, y, 0, 0, 0, 0, 1, sy, 1);
      setColor(slabs, i, tmp.copy(paint).lerp(amber, k));
    }
    commit(slabs, true);
    if (plugs) commit(plugs);
    const level = mem / N + bump * workShare;
    fill.scale.y = Math.max(1e-3, Math.min(1, level) * GH);
    gauge.userData.level = level;
    gauge.userData.recompute = bump * workShare;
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

/** Rank brick size along x (TP), y (PP) and z (DP) for an nx × ny × nz lattice (standalone view). */
export function rankBrickSize(nx: number, ny: number, nz: number): { cx: number; cy: number; cz: number } {
  const fit = (n: number) => Math.min(BRICK_MAX, LATTICE_SPAN / (n + (n - 1) * LATTICE_GAP));
  const fx = fit(nx), fy = fit(ny), fz = fit(nz);
  const lim = BRICK_ASPECT * Math.min(fx, fy, fz);
  return { cx: Math.min(fx, lim), cy: Math.min(fy, lim), cz: Math.min(fz, lim) };
}

/** Layer view: one row of up to four DP rank bricks along x (TP / PP shown as count pips). */
const ROW_SPAN = 1.6;
const ROW_GAP = 0.3;
export function dpRowBrickSize(n: number): { cx: number; cy: number; cz: number } {
  return { cx: Math.min(0.5, ROW_SPAN / (n + (n - 1) * ROW_GAP)), cy: 1.25, cz: 0.5 };
}

/**
 * Per-rank bytes per parameter for mixed-precision Adam: 2 (BF16 weights) : 2 (BF16 grads) : 12 (FP32
 * master + m + v). Tier heights follow those bytes, each at least `MIN_TIER` tall so it reads.
 */
export const TIER_BYTES = [2, 2, 12] as const;
const MIN_TIER = 0.05;
export function tierHeights(cy: number): [number, number, number] {
  const u = cy / 16;
  const hw = Math.max(MIN_TIER, TIER_BYTES[0] * u), hg = Math.max(MIN_TIER, TIER_BYTES[1] * u);
  return [hw, hg, Math.max(MIN_TIER, cy - hw - hg)];
}
/** A sharded tier keeps 1/dp of the brick width, never thinner than `SLICE_MIN` (so it still reads at large dp). */
export const SLICE_MIN = 0.035;
export function sliceWidth(cx: number, dp: number): number {
  return Math.min(cx, Math.max(SLICE_MIN, cx / Math.max(1, dp)));
}
/** Vertical gap between tiers in a brick. */
const TIER_GAP = 0.03;

/**
 * Parallelism: clay rank bricks joined by rods. Each brick stacks weight (ice) / grad (coral) /
 * optimizer (amber) tiers in byte proportion 2 : 2 : 12 (BF16 weights and grads, FP32 master + m + v);
 * ZeRO stages shard tiers across DP: a sharded tier keeps only its 1/dp slice (`sliceWidth`, offset by
 * the rank), the rest is simply gone, so ZeRO-1 drops most of the stack (the optimizer is 75% of it),
 * ZeRO-2 more and ZeRO-3 nearly all. Navy brackets mark each sharded tier's slice edge.
 * - Layer view (on the training-runtime plinth): a row of up to four DP ranks along x is the main read
 *   (gold DP rods between them); TP is a row of cyan pips along the plate's front (one per TP rank, up
 *   to four, pulsing with the per-sub-block all-reduces) and PP a column of magenta pips on the left
 *   (one per stage, dimmed in the pipeline bubble, a micro-batch bead riding each busy stage).
 * - Standalone: the full lattice, x = TP (cyan rods), y = PP (magenta), z = DP (gold), stages in the
 *   bubble dimmed row by row.
 * - ZeRO-3 weight slices inflate to the full layer as the stage wave passes (per-layer all-gather);
 *   ZeRO-2+ gradient slices inflate in backward then collapse (reduce-scatter); optimizer tiers pulse
 *   in sync.
 * - CP adds a teal ring-attention collar with sequence beads; EP (MoE only) magenta all-to-all X
 *   rods between DP ranks; interleaved PP chunk ticks and several crests; DualPipe two opposing
 *   waves with dual collars on the PP links.
 * - Gradient tiers start unequal across DP ranks (each rank's own data shard) and equalise when
 *   reduced: all-reduce in sync for DDP / ZeRO-1, reduce-scatter in backward for ZeRO-2/3. Sync
 *   lights grads first (DDP / ZeRO-1), then the optimizer step, then the weight all-gather
 *   (ZeRO-1/2); the DP rods pulse with that traffic.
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
  const lv = !ctx.standalone; // layer view: a DP row, TP / PP as pips
  const nT = Math.min(4, Math.max(1, Math.round(tp)));
  const ny = Math.min(4, Math.max(1, Math.round(pp))); // pipeline rows sampled (lattice rows or PP pips)
  const nD = Math.min(4, Math.max(1, Math.round(dp)));
  // Drawn lattice counts per axis: [TP, PP, DP].
  const nx = lv ? 1 : nT, nyL = lv ? 1 : ny;
  const { cx, cy, cz } = lv ? dpRowBrickSize(nD) : rankBrickSize(nx, nyL, nD);
  const cMin = Math.min(cx, cy, cz);
  const gap = lv ? ROW_GAP : LATTICE_GAP;
  // Centre-to-centre pitch per axis. Layer view: DP along x; standalone: TP x, PP y, DP z.
  const sx = cx * (1 + gap), sy = cy * (1 + gap), sz = cz * (1 + gap);
  const at = (i: number, n: number, s: number) => (i - (n - 1) / 2) * s;
  const pos = (t: number, p: number, d: number, out: number[]) => {
    if (lv) {
      out[0] = at(d, nD, sx);
      out[1] = 0;
      out[2] = 0;
    } else {
      out[0] = at(t, nx, sx);
      out[1] = at(p, nyL, sy);
      out[2] = at(d, nD, sz);
    }
    return out;
  };
  const lx = lv ? (nD - 1) * sx + cx : (nx - 1) * sx + cx;
  const ly = lv ? cy : (nyL - 1) * sy + cy;
  const lz = lv ? cz : (nD - 1) * sz + cz;
  const total = nx * nyL * nD;
  const slabs = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), instanceClay(kit, { roughness: 0.72 }), total * 3, 'zero-slabs');
  const sharded = [zero >= 3, zero >= 2, zero >= 1]; // weights, grads, optimizer
  const kinds = [new Color(theme.accent.ice), new Color(theme.accent.coral), new Color(theme.accent.amber)];
  const tierH = tierHeights(cy);
  const sw = sliceWidth(cx, dp);
  interface Slab {
    x: number;
    y: number;
    z: number;
    w: number;
    ox: number;
    row: number;
    d: number;
    k: number;
  }
  const rest: Slab[] = [];
  const P3 = [0, 0, 0];
  let stackVol = 0;
  // Slab order: ((t·nyL + p)·nD + d)·3 + k (layer view: d·3 + k).
  for (let t = 0; t < nx; t++)
    for (let p = 0; p < nyL; p++)
      for (let d = 0; d < nD; d++) {
        const [X, Y, Z] = pos(t, p, d, P3);
        // The drawn DP ranks sample the real ones (first, …, last); each keeps its own slice.
        const rank = nD > 1 ? Math.round((d * (dp - 1)) / (nD - 1)) : 0;
        let yb = Y - cy / 2;
        for (let k = 0; k < 3; k++) {
          const w = sharded[k] ? sw : cx;
          const ox = sharded[k] ? -cx / 2 + w / 2 + (dp > 1 ? (rank * (cx - w)) / (dp - 1) : 0) : 0;
          rest.push({ x: X, y: yb + tierH[k] / 2, z: Z, w, ox, row: p, d, k });
          if (t === 0 && p === 0 && d === 0) stackVol += w * (tierH[k] - TIER_GAP);
          yb += tierH[k];
        }
      }
  const slabH = (k: number) => Math.max(0.01, tierH[k] - TIER_GAP);
  rest.forEach((s, i) => {
    setTRS(slabs, i, s.x + s.ox, s.y, s.z, 0, 0, 0, s.w * 0.92, slabH(s.k), cz);
    setColor(slabs, i, kinds[s.k]);
  });
  commit(slabs, true);
  slabs.userData.shardWidth = sw;
  slabs.userData.fullWidth = cx;
  slabs.userData.brick = { cx, cy, cz };
  slabs.userData.tiers = tierH;
  /** Resting volume of one rank's stack (Σ tier height × width × depth): DDP > ZeRO-1 > ZeRO-2 > ZeRO-3. */
  slabs.userData.rankStackVolume = stackVol * cz;
  const spin = new Group();
  spin.name = 'rank-lattice';
  spin.position.y = BASE + 0.12 + ly / 2;
  kit.root.add(spin);
  spin.add(slabs);
  if (zero > 0) {
    // Partition brackets at each sharded tier's slice edge: 0 on DDP, then 1 / 2 / 3 tiers for ZeRO-1 / 2 / 3.
    const bt = Math.min(1.6, Math.max(1, cMin / 0.26));
    const br = instanced(kit, roundedBoxGeo(kit, 0.03, 1, 1, 0.01), clayMat(kit, CLAY.navy, { roughness: 0.7 }), total * zero, 'zero-brackets');
    let b = 0;
    for (const s of rest) {
      if (!sharded[s.k]) continue;
      setTRS(br, b++, s.x + s.ox + (s.w * 0.92) / 2 + 0.018 * bt, s.y, s.z, 0, 0, 0, bt, slabH(s.k) * 0.8, cz * 0.5);
    }
    commit(br);
    spin.add(br);
  }

  // Axis links as thin clay rods, coloured per axis (a little thicker on big bricks).
  const rodR = Math.min(0.032, Math.max(0.018, cMin * 0.07));
  const links: { p: number[]; d: number[]; ax: number; row: number }[] = [];
  const Q3 = [0, 0, 0];
  for (let t = 0; t < nx; t++)
    for (let p = 0; p < nyL; p++)
      for (let d = 0; d < nD; d++) {
        const a0 = pos(t, p, d, [0, 0, 0]);
        const push = (ax: number, t2: number, p2: number, d2: number) => {
          pos(t2, p2, d2, Q3);
          links.push({ p: a0, d: [Q3[0] - a0[0], Q3[1] - a0[1], Q3[2] - a0[2]], ax, row: p });
        };
        if (t + 1 < nx) push(0, t + 1, p, d);
        if (p + 1 < nyL) push(1, t, p + 1, d);
        if (d + 1 < nD) push(2, t, p, d + 1);
      }
  const axisCol = [theme.accent.cyan, theme.accent.magenta, theme.accent.gold];
  const rodGeo = kit.bag.add(new CylinderGeometry(1, 1, 1, kit.seg(8, 6)));
  // Per rod: its axis (0 TP, 1 PP, 2 DP) and the PP row of its lower end, for the comm pulses.
  const rodAxis = new Int8Array(links.length), rodRow = new Int8Array(links.length);
  let rods: InstancedMesh | null = null;
  if (links.length) {
    rods = instanced(kit, rodGeo, instanceClay(kit, { roughness: 0.7 }), links.length, 'axis-links');
    links.forEach((l, k) => {
      // Layer view: DP rods run between the bricks at mid-height of the optimizer tier.
      const yOff = lv ? cy * 0.1 : 0;
      setAlong(rods!, k, l.p[0] + l.d[0] / 2, l.p[1] + l.d[1] / 2 + yOff, l.p[2] + l.d[2] / 2, l.d[0], l.d[1], l.d[2], rodR, Math.hypot(l.d[0], l.d[1], l.d[2]), rodR);
      setColor(rods!, k, axisCol[l.ax]);
      rodAxis[k] = l.ax;
      rodRow[k] = l.row;
    });
    commit(rods, true);
    spin.add(rods);
  }
  // PP links: lattice PP rods (standalone) or the segments of the PP pip column (layer view).
  // Each is [x, yLow, z, length] of the gap between two stages, for the chunk ticks / DualPipe collars.
  const ppGaps: number[][] = [];
  const pipX = -lx / 2 - 0.13;
  const pipPitch = Math.min(0.26, (cy - 0.1) / Math.max(1, ny - 1));
  const pipY = (r: number) => at(r, ny, pipPitch);
  if (lv && ny > 1) {
    const stem = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.014, 0.014, (ny - 1) * pipPitch, kit.seg(8, 6))), theme.accent.magenta, { roughness: 0.7 }, 'pp-stem');
    stem.position.set(pipX, 0, 0);
    spin.add(stem);
    for (let r = 0; r + 1 < ny; r++) ppGaps.push([pipX, pipY(r) + 0.04, 0, pipPitch - 0.08]);
  } else for (const l of links) if (l.ax === 1) ppGaps.push([l.p[0], l.p[1] + cy / 2, l.p[2], sy - cy]);
  const collarGeo = kit.bag.add(new TorusGeometry(0.04, 0.012, 6, kit.seg(16, 8)));
  const collarS = lv ? 0.75 : rodR / 0.018;
  if (sched === 'interleaved' && ppGaps.length) {
    // Model chunks per PP rank: divider ticks along each PP link.
    const ticks = instanced(kit, collarGeo, clayMat(kit, theme.accent.gold, { roughness: 0.6 }), ppGaps.length * vStages, 'vstage-ticks');
    let t = 0;
    for (const [x, y, z, len] of ppGaps) for (let j = 0; j < vStages; j++) setTRS(ticks, t++, x, y + (len * (j + 1)) / (vStages + 1), z, Math.PI / 2, 0, 0, collarS);
    commit(ticks);
    spin.add(ticks);
  }
  if (sched === 'dualpipe' && ppGaps.length) {
    const marks = instanced(kit, collarGeo, instanceClay(kit, { roughness: 0.6 }), ppGaps.length * 2, 'dualpipe-markers');
    ppGaps.forEach(([x, y, z, len], j) => {
      setTRS(marks, j * 2, x, y + len * 0.33, z, Math.PI / 2, 0, 0, collarS);
      setTRS(marks, j * 2 + 1, x, y + len * 0.67, z, Math.PI / 2, 0, 0, collarS);
      setColor(marks, j * 2, CLAY.cream);
      setColor(marks, j * 2 + 1, theme.accent.coral);
    });
    commit(marks, true);
    spin.add(marks);
  }
  let ppPips: InstancedMesh | null = null;
  if (lv && ny > 1) {
    ppPips = instanced(kit, roundedBoxGeo(kit, 0.1, 0.07, 0.1, 0.02), instanceClay(kit, { roughness: 0.65 }), ny, 'pp-pips');
    for (let r = 0; r < ny; r++) {
      setTRS(ppPips, r, pipX, pipY(r), 0);
      setColor(ppPips, r, theme.accent.magenta);
    }
    commit(ppPips, true);
    spin.add(ppPips);
  }
  let tpPips: InstancedMesh | null = null;
  if (lv && nT > 1) {
    // One cyan pip per TP rank (up to four) along the plate's front edge.
    tpPips = instanced(kit, ballGeo(kit, 0.045), instanceClay(kit, { roughness: 0.6 }), nT, 'tp-pips');
    for (let i = 0; i < nT; i++) {
      setTRS(tpPips, i, at(i, nT, 0.13), BASE + 0.09 - spin.position.y, cz / 2 + 0.09);
      setColor(tpPips, i, theme.accent.cyan);
    }
    commit(tpPips, true);
    spin.add(tpPips);
  }
  if (hasEp && nD > 1) {
    // MoE all-to-all between neighbouring DP ranks: an X of rods over each pair.
    const pairs = links.filter((l) => l.ax === 2);
    const epRods = instanced(kit, rodGeo, clayMat(kit, theme.accent.magenta, { roughness: 0.65 }), pairs.length * 2, 'ep-links');
    let k = 0;
    for (const l of pairs) {
      const px = l.p[0] + l.d[0] / 2, py = l.p[1] + cy / 2 + 0.025, pz = l.p[2] + l.d[2] / 2;
      const dl = Math.hypot(l.d[0], l.d[2]);
      for (const s of [-1, 1]) {
        // Cross the link direction within the brick's top face.
        const w = (lv ? cz : cx) * 0.7 * s;
        const dx = l.d[0] + (l.d[2] / dl) * w, dz = l.d[2] - (l.d[0] / dl) * w;
        setAlong(epRods, k++, px, py, pz, dx, 0, dz, 0.012, Math.hypot(dx, dz), 0.012);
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
    ring.position.y = lv ? BASE + 0.12 + cy * 0.6 : spin.position.y;
    kit.root.add(ring);
    cpBeads = instanced(kit, ballGeo(kit, 0.05), clayMat(kit, theme.accent.teal, { roughness: 0.6 }), Math.min(8, Math.round(cp)), 'cp-beads');
    kit.root.add(cpBeads);
  }
  // Base plate under the bricks (and pips), sized to the footprint; it turns with the lattice
  // (a turntable). FOOT_MAX keeps every corner on the round plinth at any angle; the layer-view
  // plate is long and shallow, so its corner radius is checked instead.
  const padL = lv && ny > 1 ? 0.26 : 0.16;
  let footW = Math.min(FOOT_MAX, lx + padL), footD = Math.min(FOOT_MAX, lz + (lv && nT > 1 ? 0.3 : 0.16));
  if (lv) {
    const corner = Math.hypot(footW / 2 + (padL - 0.16) / 2, footD / 2);
    if (corner > 1.1) footW *= 1.1 / corner;
  }
  const foot = clayMesh(kit, roundedBoxGeo(kit, footW, 0.06, footD, 0.03), CLAY.boneLight, { roughness: 0.85 }, 'lattice-foot');
  foot.position.set(lv ? -(padL - 0.16) / 2 : 0, BASE + 0.03 - spin.position.y, lv && nT > 1 ? 0.07 : 0);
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
  // One micro-batch bead per stage, left of the lattice rows (or beside the PP pips): it sits on the
  // stage while it works and is handed to the next stage (forward up, backward down).
  let beads: InstancedMesh | null = null;
  const beadX = lv ? pipX - 0.1 : -lx / 2 - 0.09;
  const beadY = (r: number) => (lv ? pipY(r) : at(r, ny, sy));
  if (ny > 1) {
    beads = instanced(kit, ballGeo(kit, lv ? 0.045 : Math.min(0.06, cy * 0.3)), instanceClay(kit, { roughness: 0.6 }), ny, 'microbatch-beads');
    spin.add(beads);
  }
  // Per-DP-rank local gradient size: different data shards → different gradients until reduced.
  const LOCAL_GRAD = [1.15, 0.8, 1.1, 0.7];

  const cream = new Color(CLAY.cream), coral = new Color(theme.accent.coral), idleC = new Color(CLAY_IDLE), gold = new Color(theme.accent.gold), tmp = new Color();
  const rodCols = [new Color(theme.accent.cyan), new Color(theme.accent.magenta), new Color(theme.accent.gold)];
  const magentaC = new Color(theme.accent.magenta), cyanC = new Color(theme.accent.cyan);
  const clock = phaseClock();
  const bump = (row: number, n: number, w: number) => (w < 0 ? 0 : Math.exp(-(((row + 0.5) / n - w) ** 2) * 20));
  /** Smooth 0 → 1 → 0 window over [a, b] of the phase. */
  const win = (x: number, a: number, b: number) => (x <= a || x >= b ? 0 : Math.sin((Math.PI * (x - a)) / (b - a)));
  // Wave crests per frame, preallocated (interleaved runs up to 4 forward crests).
  const fwdWaves = new Float32Array(4);
  const backWaves = new Float32Array(1);
  // Reduced-motion still: the moment each stage is most characteristic.
  const RM_PHASE: TrainingPhase = zero === 3 ? 'forward' : zero === 2 ? 'backward' : 'sync';
  const RM_T = zero >= 2 ? 0.5 : 0.25;
  const wobble = lv ? 0.3 : 0.5;
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.parallelism },
    update(a) {
      const rm = reducedMotion();
      const phase = rm ? RM_PHASE : a.phase;
      const pt = rm ? RM_T : a.phaseT;
      const act = rm ? 1 : a.activity;
      spin.rotation.y = rm ? (lv ? 0.2 : 0.35) : Math.sin(a.t * 0.3) * wobble;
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
      // Pipeline occupancy per stage row (1 busy, 0 in the bubble).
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
      const busyAvg = busySum / ny;
      spin.userData.busy = busyAvg;
      const optWin = sync ? win(pt, 0.35, 0.75) : 0;
      for (let j = 0; j < rest.length; j++) {
        const s = rest[j];
        let gF = 0, gB = 0;
        for (let k = 0; k < nF; k++) gF = Math.max(gF, bump(s.row, nyL, fwdWaves[k]));
        for (let k = 0; k < nB; k++) gB = Math.max(gB, bump(s.row, nyL, backWaves[k]));
        gF *= act;
        gB *= act;
        const g = Math.max(gF, gB);
        let w = s.w, ox = s.ox, sh = 1, dy = 0, glow = gF;
        // ZeRO-3: per-layer weight all-gather as the stage computes (forward and backward).
        if (s.k === 0 && zero === 3 && fb) {
          w = lerp(s.w, cx, g);
          ox = lerp(s.ox, 0, g);
        }
        if (s.k === 1) {
          // Each DP rank's local gradient differs (its own data shard) until it is reduced: DDP /
          // ZeRO-1 all-reduce it in sync, ZeRO-2+ reduce-scatter it as soon as the layer is done.
          const lf = nD > 1 ? LOCAL_GRAD[s.d & 3] : 1;
          const rowc = (s.row + 0.5) / nyL;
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
          // The optimizer step: the (tall) tier swells upward from its base.
          sh = 1 + 0.08 * optWin * act;
          dy = ((sh - 1) * slabH(2)) / 2;
          glow = optWin * act;
        }
        if (s.k === 0 && sync) glow = (zero === 1 || zero === 2 ? win(pt, 0.65, 1) : 0.6 * optWin) * act;
        setTRS(slabs, j, s.x + ox, s.y + dy, s.z, 0, 0, 0, w * 0.92, slabH(s.k) * sh, cz);
        tmp.copy(kinds[s.k]).lerp(cream, 0.55 * glow).lerp(coral, 0.5 * gB);
        // Stages waiting in the pipeline bubble sit dim (standalone lattice rows).
        if (fb && nyL > 1) tmp.lerp(idleC, 0.65 * (1 - busy[s.row]));
        setColor(slabs, j, tmp);
      }
      commit(slabs, true);
      // Comm pulses: TP all-reduces twice per sub-block pass (Megatron f / g), PP hands
      // activations up (forward) or gradients down (backward) between stages, DP reduces
      // gradients in sync (DDP / ZeRO-1), all-gathers updated shards (ZeRO-1/2) or all-gathers
      // and reduce-scatters layer by layer in the passes (ZeRO-3 / ZeRO-2).
      const strobe = slotsS <= 12;
      const frac = tau - Math.floor(tau);
      const tpBeat = strobe ? Math.pow(0.5 + 0.5 * Math.cos(Math.PI * 4 * frac), 6) : 0.5;
      const ppBeat = strobe ? Math.pow(0.5 + 0.5 * Math.cos(Math.PI * 2 * frac), 8) : 0.6;
      if (rods) {
        for (let k = 0; k < rodAxis.length; k++) {
          const ax = rodAxis[k], r = rodRow[k];
          let q = 0;
          if (ax === 0) q = fb ? busy[r] * tpBeat : 0;
          else if (ax === 1) q = fb ? Math.min(busy[r], busy[Math.min(ny - 1, r + 1)]) * ppBeat : 0;
          else if (sync) q = (zero <= 1 ? win(pt, 0, 0.55) : 0) + (zero === 1 || zero === 2 ? win(pt, 0.65, 1) : 0);
          else if (fb) q = zero === 3 || (zero === 2 && bwd) ? bump(r, nyL, main) : 0;
          tmp.copy(rodCols[ax]).lerp(bwd && ax === 1 ? coral : cream, 0.7 * q * act);
          setColor(rods, k, tmp);
        }
        commit(rods, true);
      }
      if (tpPips) {
        const q = fb ? busyAvg * tpBeat : 0;
        for (let i = 0; i < tpPips.count; i++) setColor(tpPips, i, tmp.copy(cyanC).lerp(cream, 0.7 * q * act));
        commit(tpPips, true);
      }
      if (ppPips) {
        for (let r = 0; r < ny; r++) {
          tmp.copy(magentaC);
          if (fb) tmp.lerp(idleC, 0.65 * (1 - busy[r]));
          setColor(ppPips, r, tmp);
        }
        commit(ppPips, true);
      }
      if (beads) {
        const many = slotsS > 16;
        for (let r = 0; r < ny; r++) {
          const b = busy[r];
          setTRS(beads, r, beadX, beadY(r), 0, 0, 0, 0, Math.max(1e-3, fb ? b : 0));
          setColor(beads, r, many || (mbIndex[r] & 1) === 0 ? cream : gold);
        }
        commit(beads, true);
      }
      if (cpBeads) {
        // Ring attention: KV blocks circulate one way in forward, back the other way in backward.
        const ph = rm ? 0 : clock(a, phase === 'forward' ? 1 : bwd ? -1 : 0.2);
        const n = cpBeads.count;
        const cy0 = lv ? BASE + 0.12 + cy * 0.6 : spin.position.y;
        for (let i = 0; i < n; i++) {
          const ang = (i / n) * Math.PI * 2 + ph * 1.5;
          setTRS(cpBeads, i, Math.cos(ang) * CP_R, cy0, Math.sin(ang) * CP_R);
        }
        commit(cpBeads);
      }
    },
  });
}
