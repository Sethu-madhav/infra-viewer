import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  DoubleSide,
  EdgesGeometry,
  Group,
  LatheGeometry,
  LineSegments,
  Mesh,
  Shape,
  TorusGeometry,
  Vector2,
  type BufferGeometry,
  type InstancedMesh,
} from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat, glassMat, lineMat } from '../lib/materials';
import { commit, instanced, setAlong, setColor, setTRS } from '../lib/instancing';
import { mesh } from '../lib/meshes';
import { particleStream } from '../lib/particles';
import { num, str } from '../lib/params';
import { seeded } from '../lib/rng';
import { CLAY } from '../theme';
import { coreOrb } from './common';
import { CLAY_IDLE, ballGeo, gaussBump, clayMesh, instanceClay, puckGeo, roundPlinth, roundedBoxGeo, slabFromShape } from '../lib/clay';

/**
 * Policy glyphs (precision, optimizer, recompute, parallelism): small clay dioramas on a round bone
 * plinth, sized to the slot's 1.3-unit footprint. The plinth's bottom sits on the halo ring.
 */
const GLYPH_HALO = { radius: 1.3, y: -1.15 };
const PLINTH_H = 0.16;
const BASE = GLYPH_HALO.y + PLINTH_H; // top of the plinth

function glyphPlinth(kit: Kit, name: string): void {
  kit.root.add(roundPlinth(kit, 1.12, PLINTH_H, GLYPH_HALO.y, CLAY.bone, `${name}-plinth`));
}

/** Thin bone orbit ring (a clay hoop) for moons to ride on. */
function orbitRing(kit: Kit, r: number, tiltX: number): Mesh {
  const m = clayMesh(kit, kit.bag.add(new TorusGeometry(r, 0.014, 6, kit.seg(96, 48))), CLAY.slate, { roughness: 0.8 });
  m.rotation.set(Math.PI / 2 + tiltX, 0, 0);
  kit.root.add(m);
  return m;
}

/* ───────────────────────────── Precision ───────────────────────────── */

const FIELDS: Record<string, [number, number, number]> = {
  fp32: [1, 8, 23],
  bf16: [1, 8, 7],
  e4m3: [1, 4, 3],
  e5m2: [1, 5, 2],
  fp4: [1, 2, 1],
};

/**
 * Precision: a lattice of clay bit-cubes. Cell count = bit width ×2 (FP32 dense 64-cube → NVFP4 eight
 * sparse 4-bit shards), painted by sign (magenta) / exponent (gold) / mantissa (cyan). A ring on the
 * plinth shows the bit width as a painted arc of 32. NVFP4 adds four amber block-scale balls
 * (per-16 FP8 scales) at the cage corners. A wave of cells swells layer by layer while it runs.
 */
export function buildPrecision(params: Params, theme: Theme, ctx: VisualBuildContext, fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4'): VisualHandle {
  const kit = createKit(theme, ctx, `precision-${fmt}`);
  const bits = fmt === 'fp32' ? 32 : fmt === 'bf16' ? 16 : fmt === 'fp8' ? 8 : 4;
  const fieldKey = fmt === 'fp8' ? (str(params, 'format', 'e4m3').toLowerCase().includes('e5m2') ? 'e5m2' : 'e4m3') : fmt === 'nvfp4' ? 'fp4' : fmt;
  const [fs, fe, fm] = FIELDS[fieldKey];
  const total = fs + fe + fm;
  const n = bits * 2;
  const spacing = 0.36;
  const cellSize = fmt === 'fp32' ? 0.3 : fmt === 'bf16' ? 0.27 : fmt === 'fp8' ? 0.24 : 0.26;
  const tall = fmt === 'nvfp4' ? 1.8 : 1;
  glyphPlinth(kit, 'precision');

  const cells = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.2), instanceClay(kit, { roughness: 0.7 }), n, 'bit-cells');
  const order = Array.from({ length: 64 }, (_, i) => i);
  const rand = seeded(`precision-${fmt}`);
  for (let i = 63; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const chosen = order.slice(0, n).sort((a, b) => a - b);
  const cs = new Color(theme.accent.magenta), ce = new Color(theme.accent.gold), cm = new Color(theme.accent.cyan);
  const at = chosen.map((cell) => [(cell % 4) - 1.5, Math.floor(cell / 16) - 1.5, (Math.floor(cell / 4) % 4) - 1.5]);
  chosen.forEach((_, k) => {
    const f = (k + 0.5) / n;
    setColor(cells, k, f < fs / total ? cs : f < (fs + fe) / total ? ce : cm);
  });
  commit(cells, true);
  const lattice = new Group();
  lattice.position.y = BASE + 0.3 + 2 * spacing;
  lattice.add(cells);
  // Hairline cage, ink on light stages: reads like the HUD's rules rather than a glowing wire.
  const cageSize = 4 * spacing + 0.06;
  const cage = new LineSegments(kit.bag.add(new EdgesGeometry(kit.bag.add(new BoxGeometry(cageSize, cageSize, cageSize)))), lineMat(kit, CLAY.ink, 1, 0.3));
  lattice.add(cage);
  if (fmt === 'nvfp4') {
    const sc = instanced(kit, ballGeo(kit, 0.08), clayMat(kit, theme.accent.amber, { roughness: 0.6 }), 4, 'block-scales');
    const e = cageSize / 2;
    for (let i = 0; i < 4; i++) setTRS(sc, i, i % 2 ? e : -e, i < 2 ? e : -e, e * (i % 3 ? 1 : -1));
    commit(sc);
    lattice.add(sc);
  }
  kit.root.add(lattice);

  // Bit-width dial: a painted arc for the used bits, the remainder in unpainted clay.
  const frac = bits / 32;
  const arcR = 0.92;
  const arc = clayMesh(kit, kit.bag.add(new TorusGeometry(arcR, 0.05, kit.seg(10, 6), kit.seg(96, 48), frac * Math.PI * 2)), theme.slot.precision, { roughness: 0.65 });
  arc.rotation.x = -Math.PI / 2;
  arc.position.y = BASE + 0.05;
  kit.root.add(arc);
  if (frac < 1) {
    const rest = clayMesh(kit, kit.bag.add(new TorusGeometry(arcR, 0.035, kit.seg(8, 6), kit.seg(96, 48), (1 - frac) * Math.PI * 2)), CLAY_IDLE, { roughness: 0.85 });
    rest.rotation.set(-Math.PI / 2, 0, frac * Math.PI * 2);
    rest.position.y = BASE + 0.035;
    kit.root.add(rest);
  }

  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.precision },
    update(a) {
      lattice.rotation.y = a.t * 0.3;
      const w = ((a.t * 0.6) % 1) * 4;
      for (let k = 0; k < n; k++) {
        const [x, y, z] = at[k];
        const g = gaussBump(y + 1.5 - w + 0.5, 3) * (0.3 + 0.7 * a.activity);
        const s = cellSize * (1 + 0.28 * g);
        const r = fmt === 'nvfp4' ? k : 0;
        setTRS(cells, k, x * spacing, y * spacing, z * spacing, r * 0.4, r * 0.7, 0, s, s * tall, s);
      }
      commit(cells);
    },
  });
}

/* ───────────────────────────── Optimizer ───────────────────────────── */

/**
 * Optimizer: a cobalt parameter ball with clay moons riding hoops for its state (AdamW m, v and a
 * gold master-weight ring; 8-bit Adam's moons are small cubes with quantisation studs on the ring;
 * Muon an orthogonal gimbal frame plus five Newton–Schulz pucks; Adafactor row/column factor bars).
 */
export function buildOptimizer(_params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'adamw' | 'adam8bit' | 'muon' | 'adafactor'): VisualHandle {
  const kit = createKit(theme, ctx, `optimizer-${kind}`);
  glyphPlinth(kit, 'optimizer');
  const CY = 0.05; // centre of the orbit system
  const orb = coreOrb(kit, theme.accent.cobalt, 0.3, 2);
  orb.shell.position.y = CY;
  kit.root.add(orb.shell);
  // Short bone post so the ball reads as standing on the plinth.
  const post = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.07, 0.1, CY - 0.3 - BASE + 0.02, kit.seg(16, 8))), CLAY.bone, { roughness: 0.85 });
  post.position.y = (BASE + CY - 0.3) / 2;
  kit.root.add(post);

  const moons: { m: Mesh; r: number; speed: number; tilt: number; phase: number }[] = [];
  const addMoon = (geo: BufferGeometry, color: string, r: number, speed: number, tilt: number, phase: number) => {
    const m = mesh(kit, geo, clayMat(kit, color, { roughness: 0.6 }));
    kit.root.add(m);
    orbitRing(kit, r, tilt).position.y = CY;
    moons.push({ m, r, speed, tilt, phase });
  };
  let frame: Group | null = null;
  const ticks: Mesh[] = [];
  if (kind === 'adamw' || kind === 'adam8bit') {
    const small = kind === 'adam8bit';
    const g = () => (small ? roundedBoxGeo(kit, 0.17, 0.17, 0.17, 0.04) : ballGeo(kit, 0.13));
    addMoon(g(), theme.accent.cyan, 0.62, 1.4, 0.35, 0);
    addMoon(g(), theme.accent.magenta, 0.86, 0.9, -0.5, 2);
    const master = clayMesh(kit, kit.bag.add(new TorusGeometry(1.04, small ? 0.03 : 0.045, kit.seg(10, 6), kit.seg(96, 48))), theme.accent.gold, { roughness: 0.6 });
    master.rotation.x = Math.PI / 2;
    master.position.y = CY;
    kit.root.add(master);
    if (small) {
      // Block-wise quantisation studs around the master ring.
      const q = instanced(kit, roundedBoxGeo(kit, 0.07, 0.12, 0.07, 0.025), clayMat(kit, theme.accent.amber, { roughness: 0.65 }), 16, 'quant-blocks');
      for (let i = 0; i < 16; i++) {
        const a = (i / 16) * Math.PI * 2;
        setTRS(q, i, Math.cos(a) * 1.04, CY, Math.sin(a) * 1.04, 0, -a, 0);
      }
      commit(q);
      kit.root.add(q);
    }
  } else if (kind === 'muon') {
    frame = new Group();
    frame.position.y = CY;
    const colors = [theme.accent.cyan, theme.accent.magenta, theme.accent.gold];
    for (let i = 0; i < 3; i++) {
      const ring = clayMesh(kit, kit.bag.add(new TorusGeometry(0.82, 0.035, kit.seg(10, 6), kit.seg(96, 48))), colors[i], { roughness: 0.6 });
      if (i === 0) ring.rotation.x = Math.PI / 2;
      if (i === 1) ring.rotation.y = Math.PI / 2;
      frame.add(ring);
      const axis = clayMesh(kit, kit.bag.add(new CylinderGeometry(0.025, 0.025, 1.9, kit.seg(10, 6))), colors[i], { roughness: 0.7 });
      if (i === 0) axis.rotation.z = Math.PI / 2;
      if (i === 2) axis.rotation.x = Math.PI / 2;
      frame.add(axis);
    }
    kit.root.add(frame);
    // Five Newton–Schulz iteration pucks along the front of the plinth.
    const puck = puckGeo(kit, 0.08, 0.06);
    const pm = clayMat(kit, CLAY.navy, { roughness: 0.7 });
    for (let i = 0; i < 5; i++) {
      const t = mesh(kit, puck, pm);
      t.position.set(-0.5 + i * 0.25, BASE + 0.03, 0.88);
      kit.root.add(t);
      ticks.push(t);
    }
  } else {
    // Adafactor: row factor bars (amber) and column factor bars (teal) framing the parameter matrix.
    const n = 6;
    const barGeo = roundedBoxGeo(kit, 1, 1, 1, 0.15);
    barGeo.translate(0, 0.5, 0);
    const bars = instanced(kit, barGeo, instanceClay(kit, { roughness: 0.7 }), n * 2, 'factor-bars');
    const rand = seeded('adafactor');
    for (let i = 0; i < n; i++) {
      const v = 0.3 + rand() * 0.7;
      setTRS(bars, i, -0.82, BASE, -0.6 + (i * 1.2) / (n - 1), 0, 0, 0, 0.12, v * 0.55, 0.15);
      setColor(bars, i, theme.accent.amber);
      const u = 0.3 + rand() * 0.7;
      setTRS(bars, n + i, -0.6 + (i * 1.2) / (n - 1), BASE, -0.82, 0, 0, 0, 0.15, u * 0.55, 0.12);
      setColor(bars, n + i, theme.accent.teal);
    }
    commit(bars, true);
    kit.root.add(bars);
    const dots = instanced(kit, ballGeo(kit, 0.035), clayMat(kit, CLAY.navy, { roughness: 0.7 }), n * n, 'outer-product');
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) setTRS(dots, i * n + j, -0.6 + (j * 1.2) / (n - 1), BASE + 0.035, -0.6 + (i * 1.2) / (n - 1));
    commit(dots);
    kit.root.add(dots);
    orb.shell.position.y = BASE + 0.6;
    post.visible = false;
  }
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.optimizer },
    update(a) {
      for (const mo of moons) {
        const ang = mo.phase + a.t * mo.speed;
        const x = Math.cos(ang) * mo.r, z = Math.sin(ang) * mo.r;
        mo.m.position.set(x, CY - z * Math.sin(mo.tilt), z * Math.cos(mo.tilt));
        mo.m.rotation.y = a.t;
      }
      if (frame) frame.rotation.set(a.t * 0.9, a.t * 1.3, a.t * 0.4);
      // NS pucks hop one after another.
      for (let i = 0; i < ticks.length; i++) ticks[i].position.y = BASE + 0.03 + 0.12 * Math.max(0, Math.sin(a.t * 6 - i * 0.9)) ** 2;
      orb.shell.rotation.y = a.t * 0.4;
    },
  });
}

/* ───────────────────────────── Recompute ───────────────────────────── */

/**
 * Activation checkpointing: a stack of clay activation slabs (kept = painted with a little flag,
 * dropped = unpainted clay) next to a frosted hourglass whose sand runs during backward recompute.
 */
export function buildRecompute(_params: Params, theme: Theme, ctx: VisualBuildContext, mode: 'none' | 'selective' | 'full'): VisualHandle {
  const kit = createKit(theme, ctx, `recompute-${mode}`);
  glyphPlinth(kit, 'recompute');
  const N = 6;
  const kept = (i: number) => (mode === 'none' ? true : mode === 'selective' ? i % 3 !== 1 : i === 0);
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
    const y = y0 + i * step;
    setTRS(slabs, i, -0.38, y, 0);
    setColor(slabs, i, kept(i) ? theme.slot.recompute : CLAY_IDLE);
    if (kept(i)) {
      setTRS(flagPole, nf, 0.04, y + 0.15, 0.32);
      setTRS(flags, nf, 0.05, y + 0.29, 0.32);
      nf++;
    }
  }
  flagPole.count = nf;
  flags.count = nf;
  commit(slabs, true);
  commit(flagPole);
  commit(flags);
  kit.root.add(slabs, flagPole, flags);
  // Spacer posts between the slabs so the stack stands rather than floats.
  const posts = instanced(kit, kit.bag.add(new CylinderGeometry(0.05, 0.05, step - 0.12, 8)), clayMat(kit, CLAY.bone, { roughness: 0.85 }), N - 1, 'slab-posts');
  for (let i = 0; i < N - 1; i++) setTRS(posts, i, -0.38, y0 + i * step + step / 2, 0);
  commit(posts);
  kit.root.add(posts);

  // Hourglass: frosted glass bulbs between two clay caps, standing on the plinth.
  const HG = 0.8;
  const hourglass = new Group();
  hourglass.position.set(0.62, BASE + 0.08 + HG, 0);
  const pts: Vector2[] = [];
  for (let i = 0; i <= 20; i++) {
    const y = -HG + (2 * HG * i) / 20;
    pts.push(new Vector2(0.06 + 0.3 * Math.pow(Math.abs(y) / HG, 1.4), y));
  }
  const glass = mesh(kit, new LatheGeometry(pts, kit.seg(32, 16)), glassMat(kit, '#ffffff', { opacity: 0.22 }));
  glass.userData.noShadow = true;
  hourglass.add(glass);
  const cap = puckGeo(kit, 0.42, 0.08);
  const capMat = clayMat(kit, CLAY.navy, { roughness: 0.7 });
  for (const s of [-1, 1]) {
    const c = mesh(kit, cap, capMat);
    c.position.y = s * (HG + 0.04);
    hourglass.add(c);
  }
  kit.root.add(hourglass);
  if (mode !== 'none') {
    const sand = particleStream(kit, { count: mode === 'full' ? 90 : 45, radiusMin: 0, radiusMax: 0.24, bottom: -HG + 0.02, height: 2 * HG - 0.04, size: 0.035, swirl: 0.2, pinch: 0.2, speed: mode === 'full' ? 1.2 : 0.6, color: theme.accent.amber, phaseMix: 0.3, seed: 'sand' });
    hourglass.add(sand);
  }
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.recompute },
    update(a) {
      hourglass.rotation.y = a.t * 0.3;
      hourglass.rotation.z = mode !== 'none' && a.phase === 'backward' ? Math.PI * Math.min(1, a.phaseT * 4) : 0;
    },
  });
}

/* ───────────────────────────── Parallelism ───────────────────────────── */

/**
 * Parallelism: a lattice of clay rank blocks joined by rods — x = TP (cyan), y = PP (magenta),
 * z = DP (gold). Each block stacks weight / grad / optimizer slabs; ZeRO stages shard those slabs
 * across DP (a rank keeps a 1/dp slice). The active pipeline stage lightens as work passes through.
 */
export function buildParallelism(params: Params, theme: Theme, ctx: VisualBuildContext, zero: 0 | 1 | 2 | 3): VisualHandle {
  const kit = createKit(theme, ctx, `parallel-zero${zero}`);
  glyphPlinth(kit, 'parallel');
  const tp = num(params, 'tp', 1, 1, 1024);
  const pp = num(params, 'pp', 1, 1, 1024);
  const cp = num(params, 'cp', 1, 1, 1024);
  const gpus = ctx.sim?.context.cluster.gpuCount ?? num(ctx.config.slots.hardware?.params, 'gpuCount', 64, 1, 1e7);
  const dp = ctx.sim?.context.parallel.dp ?? Math.max(1, Math.floor(gpus / (tp * pp * cp)));
  const nx = Math.min(4, Math.max(1, Math.round(tp)));
  const ny = Math.min(4, Math.max(1, Math.round(pp)));
  const nz = Math.min(4, Math.max(1, Math.round(dp)));
  const span = 1.8;
  const step = span / Math.max(nx, ny, nz, 2);
  const c = Math.min(0.4, step * 0.6);
  const pos = (i: number, n: number) => (i - (n - 1) / 2) * step;
  const total = nx * ny * nz;
  const slabs = instanced(kit, roundedBoxGeo(kit, 1, 1, 1, 0.12), instanceClay(kit, { roughness: 0.72 }), total * 3, 'zero-slabs');
  const sharded = [zero >= 3, zero >= 2, zero >= 1]; // weights, grads, optimizer
  const kinds = [new Color(theme.accent.ice), new Color(theme.accent.coral), new Color(theme.accent.amber)];
  const rows: number[] = []; // pipeline row (y) per slab instance
  const kindOf: number[] = [];
  let i = 0;
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++)
        for (let k = 0; k < 3; k++) {
          const h = c / 3;
          const w = sharded[k] ? c / nz : c;
          const ox = sharded[k] ? -c / 2 + w * (z + 0.5) : 0;
          setTRS(slabs, i, pos(x, nx) + ox, pos(y, ny) - c / 2 + h * (k + 0.5), pos(z, nz), 0, 0, 0, w * 0.92, h * 0.84, c);
          setColor(slabs, i, kinds[k]);
          rows.push(y);
          kindOf.push(k);
          i++;
        }
  commit(slabs, true);
  const spin = new Group();
  spin.position.y = BASE + 0.12 + (pos(ny - 1, ny) - pos(0, ny)) / 2 + c / 2;
  kit.root.add(spin);
  spin.add(slabs);

  // Axis links as thin clay rods, coloured per axis.
  const links: { p: number[]; d: number[]; col: string }[] = [];
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++) {
        const p = [pos(x, nx), pos(y, ny), pos(z, nz)];
        if (x + 1 < nx) links.push({ p, d: [step, 0, 0], col: theme.accent.cyan });
        if (y + 1 < ny) links.push({ p, d: [0, step, 0], col: theme.accent.magenta });
        if (z + 1 < nz) links.push({ p, d: [0, 0, step], col: theme.accent.gold });
      }
  let rods: InstancedMesh | null = null;
  if (links.length) {
    const rodGeo = kit.bag.add(new CylinderGeometry(1, 1, 1, kit.seg(8, 6)));
    rods = instanced(kit, rodGeo, instanceClay(kit, { roughness: 0.7 }), links.length, 'axis-links');
    links.forEach((l, k) => {
      setAlong(rods!, k, l.p[0] + l.d[0] / 2, l.p[1] + l.d[1] / 2, l.p[2] + l.d[2] / 2, l.d[0], l.d[1], l.d[2], 0.018, step, 0.018);
      setColor(rods!, k, l.col);
    });
    commit(rods, true);
    spin.add(rods);
  }
  // Base under the lattice.
  const foot = clayMesh(kit, roundedBoxGeo(kit, span * 0.75, 0.06, span * 0.75, 0.03), CLAY.boneLight, { roughness: 0.85 });
  foot.position.y = BASE + 0.03;
  kit.root.add(foot);

  const cream = new Color(CLAY.cream), tmp = new Color();
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.parallelism },
    update(a) {
      spin.rotation.y = Math.sin(a.t * 0.3) * 0.5;
      const sync = a.phase === 'sync';
      const w = a.phase === 'forward' ? a.phaseT : a.phase === 'backward' ? 1 - a.phaseT : -1;
      for (let j = 0; j < rows.length; j++) {
        const yy = (rows[j] + 0.5) / ny - w;
        const g = (w < 0 ? (sync ? 0.5 + 0.3 * Math.sin(a.t * 10) : 0) : Math.exp(-yy * yy * 20)) * a.activity;
        setColor(slabs, j, tmp.copy(kinds[kindOf[j]]).lerp(cream, 0.55 * g));
      }
      commit(slabs, true);
    },
  });
}
