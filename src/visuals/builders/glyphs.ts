import {
  BoxGeometry,
  BufferGeometry,
  Color,
  CylinderGeometry,
  EdgesGeometry,
  Float32BufferAttribute,
  Group,
  IcosahedronGeometry,
  LatheGeometry,
  LineSegments,
  Mesh,
  OctahedronGeometry,
  TetrahedronGeometry,
  TorusGeometry,
  Vector2,
} from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glassMat, glowMat, lineMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setColor, setTRS } from '../lib/instancing';
import { mesh, rimShell } from '../lib/meshes';
import { particleStream } from '../lib/particles';
import { num, str } from '../lib/params';
import { seeded } from '../lib/rng';
import { coreOrb } from './common';

const GLYPH_HALO = { radius: 1.3, y: -1.15 };

function orbitRing(kit: Kit, r: number, color: string, tiltX: number, tiltZ: number): Mesh {
  const m = new Mesh(kit.bag.add(new TorusGeometry(r, 0.012, 4, kit.seg(96, 48))), glowMat(kit, color, 1.6, { opacity: 0.6, additive: true }));
  m.rotation.set(Math.PI / 2 + tiltX, 0, tiltZ);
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
 * Precision: bit-crystal lattice. Cell count = bit width ×2 (FP32 dense 64-cube → NVFP4 eight
 * sparse 4-bit shards), coloured by sign (magenta) / exponent (gold) / mantissa (cyan) fields.
 * NVFP4 adds a micro-scaling cage (per-16 FP8 block scales).
 */
export function buildPrecision(params: Params, theme: Theme, ctx: VisualBuildContext, fmt: 'fp32' | 'bf16' | 'fp8' | 'nvfp4'): VisualHandle {
  const kit = createKit(theme, ctx, `precision-${fmt}`);
  const bits = fmt === 'fp32' ? 32 : fmt === 'bf16' ? 16 : fmt === 'fp8' ? 8 : 4;
  const fieldKey = fmt === 'fp8' ? (str(params, 'format', 'e4m3').toLowerCase().includes('e5m2') ? 'e5m2' : 'e4m3') : fmt === 'nvfp4' ? 'fp4' : fmt;
  const [fs, fe] = FIELDS[fieldKey];
  const n = bits * 2;
  const spacing = 0.4;
  const cellSize = fmt === 'fp32' ? 0.34 : fmt === 'bf16' ? 0.3 : fmt === 'fp8' ? 0.26 : 0.32;
  const geo = kit.bag.add(fmt === 'nvfp4' ? new TetrahedronGeometry(0.5, 0) : new BoxGeometry(1, 1, 1));
  const cells = instanced(kit, geo, crystalMat(kit, { body: 0.75, rim: 2, opacity: 0.7, glowAttr: true, glowGain: 2.4 }), n, 'bit-cells');
  const order = Array.from({ length: 64 }, (_, i) => i);
  const rand = seeded(`precision-${fmt}`);
  for (let i = 63; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const chosen = order.slice(0, n).sort((a, b) => a - b);
  const cs = new Color(theme.accent.magenta), ce = new Color(theme.accent.gold), cm = new Color(theme.accent.cyan);
  const total = fs + fe + (FIELDS[fieldKey][2]);
  chosen.forEach((cell, k) => {
    const x = cell % 4, y = Math.floor(cell / 16), z = Math.floor(cell / 4) % 4;
    const f = (k + 0.5) / n;
    const color = f < fs / total ? cs : f < (fs + fe) / total ? ce : cm;
    const sz = fmt === 'nvfp4' ? cellSize : cellSize;
    setTRS(cells, k, (x - 1.5) * spacing, (y - 1.5) * spacing, (z - 1.5) * spacing, fmt === 'nvfp4' ? k : 0, fmt === 'nvfp4' ? k * 0.7 : 0, 0, sz, fmt === 'nvfp4' ? sz * 1.8 : sz, sz);
    setColor(cells, k, color, 1.7);
  });
  commit(cells, true);
  const glow = instanceFloat(cells, 'aGlow', 0);
  const lattice = new Group();
  lattice.add(cells);
  const cage = new LineSegments(kit.bag.add(new EdgesGeometry(kit.bag.add(new BoxGeometry(1.75, 1.75, 1.75)))), lineMat(kit, fmt === 'nvfp4' ? theme.accent.gold : theme.slot.precision, 1.8, 0.6));
  lattice.add(cage);
  if (fmt === 'nvfp4') {
    // Block-scale cubes (FP8 E4M3 scale per 16 values).
    const sc = instanced(kit, kit.bag.add(new BoxGeometry(0.16, 0.16, 0.16)), glowMat(kit, theme.accent.amber, 3), 4, 'block-scales');
    for (let i = 0; i < 4; i++) setTRS(sc, i, i % 2 ? 0.88 : -0.88, i < 2 ? 0.88 : -0.88, 0.88 * (i % 3 ? 1 : -1), 0.5, 0.5, 0);
    commit(sc);
    lattice.add(sc);
  }
  kit.root.add(lattice);
  // Bit-width arc ring (fraction of 32 bits).
  const arc = new Mesh(kit.bag.add(new TorusGeometry(1.2, 0.03, 6, kit.seg(96, 48), (bits / 32) * Math.PI * 2)), glowMat(kit, theme.slot.precision, 2.6));
  arc.rotation.x = Math.PI / 2;
  arc.position.y = -1.05;
  kit.root.add(arc);
  const arr = glow.array as Float32Array;
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.precision },
    update(a) {
      lattice.rotation.y = a.t * 0.3;
      lattice.rotation.x = Math.sin(a.t * 0.4) * 0.15;
      const w = ((a.t * 0.6) % 1) * 4;
      for (let k = 0; k < n; k++) {
        const y = Math.floor(chosen[k] / 16);
        const d = y - w + 0.5;
        arr[k] = Math.exp(-d * d * 3) * (0.3 + 0.7 * a.activity);
      }
      glow.needsUpdate = true;
    },
  });
}

/* ───────────────────────────── Optimizer ───────────────────────────── */

/** Optimizer: parameter orb with orbiting state moons (AdamW m,v + master ring; 8-bit small quantised moons; Muon orthogonal NS frame; Adafactor row/col factor bars). */
export function buildOptimizer(_params: Params, theme: Theme, ctx: VisualBuildContext, kind: 'adamw' | 'adam8bit' | 'muon' | 'adafactor'): VisualHandle {
  const kit = createKit(theme, ctx, `optimizer-${kind}`);
  const orb = coreOrb(kit, theme.accent.cobalt, 0.32, 2);
  kit.root.add(orb.shell);
  const moons: { m: Mesh; r: number; speed: number; tilt: number; phase: number }[] = [];
  const addMoon = (geo: BufferGeometry, color: string, r: number, speed: number, tilt: number, phase: number) => {
    const m = mesh(kit, geo, crystalMat(kit, { color, intensity: 2.2, body: 0.9, rim: 2.4, opacity: 0.9 }));
    kit.root.add(m);
    orbitRing(kit, r, color, tilt, 0);
    moons.push({ m, r, speed, tilt, phase });
  };
  let frame: Group | null = null;
  const ticks: Mesh[] = [];
  if (kind === 'adamw' || kind === 'adam8bit') {
    const small = kind === 'adam8bit';
    const g = () => (small ? new BoxGeometry(0.15, 0.15, 0.15) : new IcosahedronGeometry(0.15, 1));
    addMoon(g(), theme.accent.cyan, 0.7, 1.4, 0.35, 0);
    addMoon(g(), theme.accent.magenta, 0.98, 0.9, -0.5, 2);
    const master = new Mesh(kit.bag.add(new TorusGeometry(1.18, small ? 0.02 : 0.035, 6, kit.seg(96, 48))), glowMat(kit, theme.accent.gold, 2.4));
    master.rotation.x = Math.PI / 2;
    kit.root.add(master);
    if (small) {
      // Block-wise quantisation ticks around the master ring.
      const q = instanced(kit, kit.bag.add(new BoxGeometry(0.05, 0.12, 0.05)), glowMat(kit, theme.accent.amber, 2.6), 16, 'quant-blocks');
      for (let i = 0; i < 16; i++) {
        const a = (i / 16) * Math.PI * 2;
        setTRS(q, i, Math.cos(a) * 1.18, 0, Math.sin(a) * 1.18, 0, -a, 0);
      }
      commit(q);
      kit.root.add(q);
    }
  } else if (kind === 'muon') {
    frame = new Group();
    const colors = [theme.accent.cyan, theme.accent.magenta, theme.accent.gold];
    for (let i = 0; i < 3; i++) {
      const ring = new Mesh(kit.bag.add(new TorusGeometry(0.95, 0.025, 6, kit.seg(96, 48))), glowMat(kit, colors[i], 2.4));
      if (i === 0) ring.rotation.x = Math.PI / 2;
      if (i === 1) ring.rotation.y = Math.PI / 2;
      frame.add(ring);
      const axis = new Mesh(kit.bag.add(new CylinderGeometry(0.02, 0.02, 2.2, 6)), glowMat(kit, colors[i], 2));
      if (i === 0) axis.rotation.z = Math.PI / 2;
      if (i === 2) axis.rotation.x = Math.PI / 2;
      frame.add(axis);
    }
    kit.root.add(frame);
    // Five Newton–Schulz iteration ticks.
    for (let i = 0; i < 5; i++) {
      const t = new Mesh(kit.bag.add(new TorusGeometry(0.12, 0.02, 4, 24)), glowMat(kit, theme.accent.ice, 2.4, { opacity: 1, additive: true }));
      t.position.set(-0.6 + i * 0.3, -1.1, 0);
      t.rotation.x = Math.PI / 2;
      kit.root.add(t);
      ticks.push(t);
    }
    addMoon(new IcosahedronGeometry(0.13, 1), theme.accent.cyan, 1.18, 1.1, 0.2, 0);
  } else {
    // Adafactor: row factor bars (amber) and column factor bars (teal) framing the parameter matrix.
    const n = 6;
    const bars = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), crystalMat(kit, { body: 0.8, opacity: 0.8, base: -0.5, height: 1 }), n * 2, 'factor-bars');
    const rand = seeded('adafactor');
    for (let i = 0; i < n; i++) {
      const v = 0.3 + rand() * 0.7;
      setTRS(bars, i, -1.0, -0.4 + (v * 0.6) / 2, -0.75 + (i * 1.5) / (n - 1), 0, 0, 0, 0.12, v * 0.6, 0.16);
      setColor(bars, i, theme.accent.amber, 1.8);
      const u = 0.3 + rand() * 0.7;
      setTRS(bars, n + i, -0.75 + (i * 1.5) / (n - 1), -0.4 + (u * 0.6) / 2, -1.0, 0, 0, 0, 0.16, u * 0.6, 0.12);
      setColor(bars, n + i, theme.accent.teal, 1.8);
    }
    commit(bars, true);
    kit.root.add(bars);
    const dots = instanced(kit, kit.bag.add(new OctahedronGeometry(0.03, 0)), glowMat(kit, theme.accent.ice, 1.6), n * n, 'outer-product');
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) setTRS(dots, i * n + j, -0.75 + (j * 1.5) / (n - 1), -0.45, -0.75 + (i * 1.5) / (n - 1));
    commit(dots);
    kit.root.add(dots);
    orb.shell.position.y = 0.35;
  }
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.optimizer },
    update(a) {
      for (const mo of moons) {
        const ang = mo.phase + a.t * mo.speed;
        const x = Math.cos(ang) * mo.r, z = Math.sin(ang) * mo.r;
        mo.m.position.set(x, -z * Math.sin(mo.tilt), z * Math.cos(mo.tilt));
        mo.m.rotation.y = a.t;
      }
      if (frame) frame.rotation.set(a.t * 0.9, a.t * 1.3, a.t * 0.4);
      for (let i = 0; i < ticks.length; i++) {
        const s = 1 + 0.6 * Math.max(0, Math.sin(a.t * 6 - i * 0.9));
        ticks[i].scale.setScalar(s);
      }
      orb.shell.rotation.y = a.t * 0.4;
    },
  });
}

/* ───────────────────────────── Recompute ───────────────────────────── */

/** Activation checkpointing: stack of activation slabs (kept = bright, dropped = ghosted) with checkpoint flags, and an hourglass whose sand flows during backward recompute. */
export function buildRecompute(_params: Params, theme: Theme, ctx: VisualBuildContext, mode: 'none' | 'selective' | 'full'): VisualHandle {
  const kit = createKit(theme, ctx, `recompute-${mode}`);
  const N = 6;
  const kept = (i: number) => (mode === 'none' ? true : mode === 'selective' ? i % 3 !== 1 : i === 0);
  const slabs = instanced(kit, kit.bag.add(new BoxGeometry(0.9, 0.14, 0.9)), crystalMat(kit, { body: 0.8, rim: 2, opacity: 0.7, base: -0.07, height: 0.14 }), N, 'activations');
  const flagPole = instanced(kit, kit.bag.add(new CylinderGeometry(0.012, 0.012, 0.36, 4)), glowMat(kit, theme.accent.ice, 1.6), N, 'flag-poles');
  const flagGeo = kit.bag.add(new BufferGeometry());
  flagGeo.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 0, -0.14, 0, 0.22, -0.07, 0], 3));
  flagGeo.computeVertexNormals();
  const flags = instanced(kit, flagGeo, glowMat(kit, theme.slot.recompute, 2.8, { side: 2 }), N, 'checkpoint-flags');
  let nf = 0;
  for (let i = 0; i < N; i++) {
    const y = -0.95 + i * 0.36;
    setTRS(slabs, i, -0.45, y, 0);
    setColor(slabs, i, kept(i) ? theme.slot.recompute : theme.accent.cobalt, kept(i) ? 1.8 : 0.35);
    if (kept(i)) {
      setTRS(flagPole, nf, 0.05, y + 0.2, 0.42);
      setTRS(flags, nf, 0.06, y + 0.37, 0.42);
      nf++;
    }
  }
  flagPole.count = nf;
  flags.count = nf;
  commit(slabs, true);
  commit(flagPole);
  commit(flags);
  kit.root.add(slabs, flagPole, flags);
  // Hourglass.
  const pts: Vector2[] = [];
  for (let i = 0; i <= 20; i++) {
    const y = -0.8 + (1.6 * i) / 20;
    pts.push(new Vector2(0.08 + 0.38 * Math.pow(Math.abs(y) / 0.8, 1.4), y));
  }
  const glass = mesh(kit, new LatheGeometry(pts, kit.seg(32, 16)), glassMat(kit, theme.accent.ice, { opacity: 0.22 }));
  glass.position.set(0.75, 0, 0);
  rimShell(kit, glass, theme.accent.ice, 1.6, 2.5, 1.01);
  kit.root.add(glass);
  if (mode !== 'none') {
    const sand = particleStream(kit, { count: mode === 'full' ? 90 : 45, radiusMin: 0, radiusMax: 0.3, bottom: -0.78, height: 1.56, size: 0.035, swirl: 0.2, pinch: 0.2, speed: mode === 'full' ? 1.2 : 0.6, color: theme.accent.amber, phaseMix: 0.3, seed: 'sand' });
    sand.position.copy(glass.position);
    kit.root.add(sand);
  }
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.recompute },
    update(a) {
      glass.rotation.y = a.t * 0.3;
      if (mode === 'none') glass.rotation.z = 0;
      else glass.rotation.z = a.phase === 'backward' ? Math.PI * Math.min(1, a.phaseT * 4) : 0;
    },
  });
}

/* ───────────────────────────── Parallelism ───────────────────────────── */

/**
 * Parallelism: lattice of rank cubes — x = TP (cyan links), y = PP (magenta links), z = DP (gold links).
 * Each cube stacks weight / grad / optimizer slabs; ZeRO stages shard those slabs across DP (a rank keeps a 1/dp slice).
 */
export function buildParallelism(params: Params, theme: Theme, ctx: VisualBuildContext, zero: 0 | 1 | 2 | 3): VisualHandle {
  const kit = createKit(theme, ctx, `parallel-zero${zero}`);
  const tp = num(params, 'tp', 1, 1, 1024);
  const pp = num(params, 'pp', 1, 1, 1024);
  const cp = num(params, 'cp', 1, 1, 1024);
  const gpus = ctx.sim?.context.cluster.gpuCount ?? num(ctx.config.slots.hardware?.params, 'gpuCount', 64, 1, 1e7);
  const dp = ctx.sim?.context.parallel.dp ?? Math.max(1, Math.floor(gpus / (tp * pp * cp)));
  const nx = Math.min(4, Math.max(1, Math.round(tp)));
  const ny = Math.min(4, Math.max(1, Math.round(pp)));
  const nz = Math.min(4, Math.max(1, Math.round(dp)));
  const span = 2.0;
  const step = span / Math.max(nx, ny, nz, 2);
  const c = Math.min(0.42, step * 0.62);
  const pos = (i: number, n: number) => (i - (n - 1) / 2) * step;
  const total = nx * ny * nz;
  const slabGeo = kit.bag.add(new BoxGeometry(1, 1, 1));
  const slabs = instanced(kit, slabGeo, crystalMat(kit, { body: 0.75, rim: 2, opacity: 0.75, base: -0.5, height: 1, glowAttr: true }), total * 3, 'zero-slabs');
  const sharded = [zero >= 3, zero >= 2, zero >= 1]; // weights, grads, optimizer
  const kinds = [theme.accent.ice, theme.accent.coral, theme.accent.amber];
  let i = 0;
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++)
        for (let k = 0; k < 3; k++) {
          const h = c / 3;
          const w = sharded[k] ? c / nz : c;
          const ox = sharded[k] ? -c / 2 + w * (z + 0.5) : 0;
          setTRS(slabs, i, pos(x, nx) + ox, pos(y, ny) - c / 2 + h * (k + 0.5), pos(z, nz), 0, 0, 0, w * 0.94, h * 0.85, c);
          setColor(slabs, i, kinds[k], 1.6);
          i++;
        }
  commit(slabs, true);
  const glow = instanceFloat(slabs, 'aGlow', 0);
  const spin = new Group();
  kit.root.add(spin);
  spin.add(slabs);
  // Axis links as HDR vertex-coloured line segments.
  const verts: number[] = [];
  const cols: number[] = [];
  const cx = new Color(theme.accent.cyan).multiplyScalar(2), cy = new Color(theme.accent.magenta).multiplyScalar(2), cz = new Color(theme.accent.gold).multiplyScalar(2);
  const seg = (a: number[], b: number[], col: Color) => {
    verts.push(...a, ...b);
    cols.push(col.r, col.g, col.b, col.r, col.g, col.b);
  };
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++)
      for (let z = 0; z < nz; z++) {
        const p = [pos(x, nx), pos(y, ny), pos(z, nz)];
        if (x + 1 < nx) seg(p, [pos(x + 1, nx), p[1], p[2]], cx);
        if (y + 1 < ny) seg(p, [p[0], pos(y + 1, ny), p[2]], cy);
        if (z + 1 < nz) seg(p, [p[0], p[1], pos(z + 1, nz)], cz);
      }
  const lg = kit.bag.add(new BufferGeometry());
  lg.setAttribute('position', new Float32BufferAttribute(verts, 3));
  lg.setAttribute('color', new Float32BufferAttribute(cols, 3));
  const lm = lineMat(kit, '#ffffff', 1, 0.85);
  lm.vertexColors = true;
  spin.add(new LineSegments(lg, lm));
  const arr = glow.array as Float32Array;
  return finishKit(kit, {
    radius: 1.3,
    halo: { ...GLYPH_HALO, color: theme.slot.parallelism },
    update(a) {
      spin.rotation.y = Math.sin(a.t * 0.3) * 0.5;
      const sync = a.phase === 'sync' ? 1 : 0;
      lm.opacity = 0.5 + 0.5 * (sync ? 0.6 + 0.4 * Math.sin(a.t * 10) : 0.3);
      const w = a.phase === 'forward' ? a.phaseT : a.phase === 'backward' ? 1 - a.phaseT : -1;
      let j = 0;
      for (let x = 0; x < nx; x++)
        for (let y = 0; y < ny; y++)
          for (let z = 0; z < nz; z++)
            for (let k = 0; k < 3; k++) {
              const yy = (y + 0.5) / ny - w;
              arr[j++] = (w < 0 ? sync * 0.8 : Math.exp(-yy * yy * 20)) * a.activity;
            }
      glow.needsUpdate = true;
    },
  });
}
