import {
  BoxGeometry,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  EdgesGeometry,
  Float32BufferAttribute,
  Group,
  LatheGeometry,
  LineSegments,
  Mesh,
  Shape,
  TorusGeometry,
  Vector2,
  type InstancedMesh,
} from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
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
    layout.forEach((c, k) => {
      const f = fmt === 'fp8' && e5m2 && c.bit === 5 ? 1 : c.field;
      setColor(cells, k, c.truncated ? idle : paint[f]);
    });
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

  if (fmt === 'fp8') {
    const recipe = str(params, 'recipe', 'tensorwise');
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

/**
 * Optimizer: a cobalt parameter ball with clay moons riding hoops for its state. Every optimizer
 * drifts in forward / loss, warms in backward and erupts into a 3.5× update in sync.
 * - AdamW: m / v moons (FP32 plump, BF16 compact), gold master ring, decoupled weight-decay squeeze.
 * - 8-bit Adam: cube moons with block-quantisation studs on the moment hoops (finer blocks → more).
 * - Muon: a skewed momentum ellipsoid in a precessing gimbal; in sync the NS pucks hop one by one
 *   and each step snaps the ellipsoid toward the orthogonal unit sphere and locks the gimbal square.
 * - Adafactor: row / column factor bars and their rank-1 outer product (or the full second moment
 *   when unfactored), plus an optional momentum moon. The ball stands on a post.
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
    moons.push({ m, r, speed, tilt, phase, cy });
    return m;
  };
  let gimbal: Group | null = null;
  let pucks: InstancedMesh | null = null;
  let nsSteps = 0;
  let bars: InstancedMesh | null = null;
  let pillars: InstancedMesh | null = null;
  const R: number[] = [], C: number[] = [];
  const NF = 6;
  const grid = (i: number) => -0.6 + (i * 1.2) / (NF - 1);
  let master: Mesh | null = null;

  if (kind === 'adamw' || kind === 'adam8bit') {
    if (kind === 'adamw') {
      const bf16 = str(params, 'stateDtype', 'fp32') === 'bf16';
      const r = bf16 ? 0.1 : 0.145;
      const tube = bf16 ? 0.009 : 0.014;
      addMoon(ballGeo(kit, r), theme.accent.cyan, 0.62, 1.4, 0.35, 0, 'moment-m', CY, tube);
      addMoon(ballGeo(kit, r), theme.accent.magenta, 0.86, 0.9, -0.5, 2, 'moment-v', CY, tube);
    } else {
      const cube = () => roundedBoxGeo(kit, 0.17, 0.17, 0.17, 0.04);
      addMoon(cube(), theme.accent.cyan, 0.62, 1.4, 0.35, 0, 'moment-m');
      addMoon(cube(), theme.accent.magenta, 0.86, 0.9, -0.5, 2, 'moment-v');
      // Block-wise quantisation acts on m and v, so the absmax studs ride the moment hoops.
      const blockSize = num(params, 'blockSize', 2048, 64, 8192);
      const l2 = Math.round(Math.log2(blockSize));
      const per = STUDS_BY_LOG2[Math.min(STUDS_BY_LOG2.length - 1, Math.max(0, l2 - 6))];
      const q = instanced(kit, roundedBoxGeo(kit, 0.06, 0.1, 0.06, 0.02), clayMat(kit, theme.accent.amber, { roughness: 0.65 }), per * 2, 'quant-blocks');
      let k = 0;
      for (const [r, tilt] of [[0.62, 0.35], [0.86, -0.5]] as const)
        for (let i = 0; i < per; i++) {
          const ang = ((i + 0.5) / per) * Math.PI * 2;
          const [x, y, z] = onHoop(r, tilt, CY, ang);
          setTRS(q, k++, x, y, z, tilt, -ang, 0);
        }
      commit(q);
      q.userData.studsPerHoop = per;
      kit.root.add(q);
    }
    if (hasMaster) master = masterRing(kit, theme, 1.04, CY, kind === 'adam8bit' ? 0.03 : 0.045);
  } else if (kind === 'muon') {
    gimbal = new Group();
    gimbal.name = 'ns-gimbal';
    gimbal.position.y = CY;
    const colors = [theme.accent.cyan, theme.accent.magenta, theme.accent.gold];
    for (let i = 0; i < 3; i++) {
      const ring = clayMesh(kit, kit.bag.add(new TorusGeometry(0.82, 0.035, kit.seg(10, 6), kit.seg(96, 48))), colors[i], { roughness: 0.6 });
      if (i === 0) ring.rotation.x = Math.PI / 2;
      if (i === 1) ring.rotation.y = Math.PI / 2;
      gimbal.add(ring);
      const axis = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.025, 0.025, 1.9, kit.seg(10, 6))), colors[i], { roughness: 0.7 });
      if (i === 0) axis.rotation.z = Math.PI / 2;
      if (i === 2) axis.rotation.x = Math.PI / 2;
      gimbal.add(axis);
    }
    kit.root.add(gimbal);
    orb.shell.scale.set(...SKEW);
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
    const factored = bool(params, 'factored', true);
    const rand = seeded('adafactor');
    for (let i = 0; i < NF; i++) {
      R.push(0.35 + rand() * 0.65);
      C.push(0.35 + rand() * 0.65);
    }
    const pillarGeo = roundedBoxGeo(kit, 1, 1, 1, 0.15);
    pillarGeo.translate(0, 0.5, 0);
    if (factored) {
      // Rank-1 second moment V ≈ R Cᵀ: row factors (amber) and column factors (teal) on two edges.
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

  const clock = phaseClock();
  let psi = 0; // Muon gimbal precession angle (unwinds to 0 as NS orthogonalises)
  let psi0 = 0;
  let wasSync = false;
  const navy = new Color(CLAY.navy), gold = new Color(theme.accent.gold);
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.optimizer },
    update(a) {
      const sync = a.phase === 'sync';
      const rate = sync ? 3.5 : a.phase === 'backward' ? 1.3 : 1;
      const prev = kit.root.userData.optClock ?? 0;
      const ph = clock(a, rate);
      kit.root.userData.optClock = ph;
      const pulse = sync ? Math.sin(Math.PI * a.phaseT) : 0;
      for (const mo of moons) {
        const [x, y, z] = onHoop(mo.r, mo.tilt, mo.cy, mo.phase + ph * mo.speed);
        mo.m.position.set(x, y, z);
        mo.m.rotation.y = ph;
        // 8-bit Adam: dequantise (swell) → FP32 update → requantise (snap back).
        if (kind === 'adam8bit') mo.m.scale.setScalar(sync ? 1 + 0.35 * smoothstep(0, 0.7, a.phaseT) * (a.phaseT < 0.85 ? 1 : 0) : 1);
      }
      if (master) master.scale.setScalar(1 + 0.025 * pulse);
      orb.shell.rotation.y = ph * 0.4;
      if (kind === 'adamw') orb.shell.scale.setScalar(1 - 0.12 * pulse); // decoupled weight decay
      if (gimbal && pucks) {
        if (sync && !wasSync) psi0 = psi;
        const idx = Math.min(nsSteps - 1, Math.floor(a.phaseT * nsSteps));
        if (sync) {
          const applied = idx + 1;
          let sx = SKEW[0], sy = SKEW[1], sz = SKEW[2];
          for (let k = 0; k < applied; k++) {
            sx = nsStep(sx);
            sy = nsStep(sy);
            sz = nsStep(sz);
          }
          orb.shell.scale.set(sx, sy, sz);
          psi = psi0 * (1 - applied / nsSteps);
        } else {
          orb.shell.scale.set(...SKEW);
          psi += ph - prev;
        }
        gimbal.rotation.set(psi * 0.9, psi * 1.3, psi * 0.4);
        for (let i = 0; i < nsSteps; i++) {
          const ang = Math.PI / 2 + (i - (nsSteps - 1) / 2) * 0.2;
          let lift: number;
          if (sync) lift = i === idx ? 0.14 * Math.sin(Math.PI * (a.phaseT * nsSteps - idx)) : 0;
          else lift = 0.05 * Math.max(0, Math.sin(ph * 3 - i * 0.9)) ** 2;
          setTRS(pucks, i, Math.cos(ang) * 0.9, BASE + 0.03 + lift, Math.sin(ang) * 0.9);
          setColor(pucks, i, sync && i <= idx ? gold : navy);
        }
        commit(pucks, true);
      }
      wasSync = sync;
      if (pillars) {
        const beat = sync ? 1 + 0.2 * Math.sin(a.t * 10) : 1;
        const r = R.map((v, i) => v * (0.8 + 0.2 * Math.sin(ph * 1.7 + i * 1.1)));
        const c = C.map((v, j) => v * (0.8 + 0.2 * Math.sin(ph * 1.3 + j * 0.7)));
        for (let i = 0; i < NF; i++)
          for (let j = 0; j < NF; j++) {
            const h = bars ? 0.06 + 0.42 * r[i] * c[j] * beat : 0.18 + 0.34 * (0.5 + 0.5 * Math.sin(ph * 2 + i * 1.7 + j * 2.3)) * beat;
            const wd = bars ? 0.07 : 0.13;
            setTRS(pillars, i * NF + j, grid(j), BASE, grid(i), 0, 0, 0, wd, h, wd);
          }
        commit(pillars);
        if (bars) {
          for (let i = 0; i < NF; i++) {
            setTRS(bars, i, -0.84, BASE, grid(i), 0, 0, 0, 0.12, r[i] * 0.55, 0.15);
            setTRS(bars, NF + i, grid(i), BASE, -0.84, 0, 0, 0, 0.15, c[i] * 0.55, 0.12);
          }
          commit(bars);
        }
      }
    },
  });
}

/* ───────────────────────────── Recompute ───────────────────────────── */

/**
 * Activation checkpointing: a stack of six clay activation slabs (kept = painted with a flag,
 * dropped = flattened unpainted clay) beside a frosted hourglass.
 * - Forward: the slabs swell as the pass reaches them; dropped ones flash then flatten (freed).
 * - Backward: dropped slabs re-inflate just ahead of the gradient front (recomputed), and the
 *   hourglass turns over while its sand runs, always falling (the sand stays in the upright frame).
 * - Selective drops the attention core (slabs 1, 4); with FlashAttention that core is never
 *   materialised, so they are thin SRAM wafers and nothing is recomputed. Full drops a share of
 *   layers set by checkpointedPct.
 */
export function buildRecompute(params: Params, theme: Theme, ctx: VisualBuildContext, mode: 'none' | 'selective' | 'full'): VisualHandle {
  const kit = createKit(theme, ctx, `recompute-${mode}`);
  glyphPlinth(kit, 'recompute');
  const N = 6;
  const fused = ctx.sim?.context.kernel?.fusedAttention ?? ctx.config.slots.kernel?.moduleId !== 'eager-attention';
  const pct = mode === 'full' ? num(params, 'checkpointedPct', 100, 0, 100) : 0;
  const nDropped = mode === 'full' ? Math.round((pct / 100) * (N - 1)) : 0;
  const core = (i: number) => i === 1 || i === 4;
  const wafer = (i: number) => mode === 'selective' && fused && core(i);
  const dropped = (i: number) => (mode === 'selective' ? !fused && core(i) : mode === 'full' ? i > 0 && (i * nDropped) % (N - 1) < nDropped : false);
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

  const paint = new Color(theme.slot.recompute), idle = new Color(CLAY_IDLE), cyan = new Color(theme.accent.cyan), tmp = new Color();
  const layoutSlabs = (a: Pick<Anim, 'phase' | 'phaseT'>) => {
    const fwd = a.phase === 'forward';
    const bwd = a.phase === 'backward';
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
        const g = fwd ? gaussBump(a.phaseT - at, 90) : bwd ? gaussBump(1 - a.phaseT - at - 0.07, 90) : 0;
        sy = lerp(0.45, bwd ? 1.15 : 1.05, g);
        k = g;
      } else if (fwd) sy = 1 + 0.25 * gaussBump(a.phaseT - at, 90);
      setTRS(slabs, i, -0.38, y, 0, 0, 0, 0, 1, sy, 1);
      setColor(slabs, i, tmp.copy(idle).lerp(paint, k));
    }
    commit(slabs, true);
  };
  layoutSlabs({ phase: 'loss', phaseT: 0 });
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.recompute },
    update(a) {
      layoutSlabs(a);
      const bwd = a.phase === 'backward';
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
  if (links.length) {
    const rods = instanced(kit, rodGeo, instanceClay(kit, { roughness: 0.7 }), links.length, 'axis-links');
    links.forEach((l, k) => {
      setAlong(rods, k, l.p[0] + l.d[0] / 2, l.p[1] + l.d[1] / 2, l.p[2] + l.d[2] / 2, l.d[0], l.d[1], l.d[2], rodR, Math.hypot(l.d[0], l.d[1], l.d[2]), rodR);
      setColor(rods, k, l.col);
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

  const cream = new Color(CLAY.cream), coral = new Color(theme.accent.coral), tmp = new Color();
  const clock = phaseClock();
  const bump = (row: number, w: number) => (w < 0 ? 0 : Math.exp(-(((row + 0.5) / ny - w) ** 2) * 20));
  // Wave crests per frame, preallocated (interleaved runs up to 4 forward crests).
  const fwdWaves = new Float32Array(4);
  const backWaves = new Float32Array(1);
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.parallelism },
    update(a) {
      spin.rotation.y = Math.sin(a.t * 0.3) * 0.5;
      const sync = a.phase === 'sync';
      const fb = a.phase === 'forward' || a.phase === 'backward';
      const bwd = a.phase === 'backward';
      // Wave crests: forward rises through the stages, backward falls; interleaved runs several
      // chunk crests, DualPipe one each way at once.
      const main = a.phase === 'forward' ? a.phaseT : bwd ? 1 - a.phaseT : -1;
      let nF = 0, nB = 0;
      if (fb) {
        if (sched === 'dualpipe') {
          fwdWaves[nF++] = a.phaseT;
          backWaves[nB++] = 1 - a.phaseT;
        } else if (sched === 'interleaved') {
          for (let k = 0; k < vStages; k++) fwdWaves[nF++] = (main + k) / vStages;
        } else fwdWaves[nF++] = main;
      }
      kit.root.userData.waveCount = nF + nB;
      const pulse = sync ? 0.5 + 0.5 * Math.sin(a.t * 10) : 0;
      for (let j = 0; j < rest.length; j++) {
        const s = rest[j];
        let gF = 0, gB = 0;
        for (let k = 0; k < nF; k++) gF = Math.max(gF, bump(s.row, fwdWaves[k]));
        for (let k = 0; k < nB; k++) gB = Math.max(gB, bump(s.row, backWaves[k]));
        gF *= a.activity;
        gB *= a.activity;
        const g = Math.max(gF, gB);
        let w = s.w, ox = s.ox, sh = 1;
        // ZeRO-3: per-layer weight all-gather as the stage computes (forward and backward).
        if (s.k === 0 && zero === 3 && fb) {
          w = lerp(s.w, cx, g);
          ox = lerp(s.ox, 0, g);
        }
        // ZeRO-2+: the full layer gradient appears in backward, then reduce-scatters to its shard.
        if (s.k === 1 && zero >= 2 && bwd) {
          w = lerp(s.w, cx, g);
          ox = lerp(s.ox, 0, g);
        }
        if (s.k === 2 && zero >= 1 && sync) sh = 1 + 0.3 * pulse * a.activity;
        setTRS(slabs, j, s.x + ox, s.y, s.z, 0, 0, 0, w * 0.92, h * 0.84 * sh, cz);
        const glow = sync ? (0.5 + 0.3 * Math.sin(a.t * 10)) * a.activity : gF;
        setColor(slabs, j, tmp.copy(kinds[s.k]).lerp(cream, 0.55 * glow).lerp(coral, 0.5 * gB));
      }
      commit(slabs, true);
      if (cpBeads) {
        // Ring attention: KV blocks circulate one way in forward, back the other way in backward.
        const ph = clock(a, a.phase === 'forward' ? 1 : bwd ? -1 : 0.2);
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
