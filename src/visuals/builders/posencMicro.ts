import { BoxGeometry, ConeGeometry, CylinderGeometry, Color, TorusGeometry, Vector3, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { crystalMat, glowMat, heroGlassMat, phaseRingMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setColor, setTRS } from '../lib/instancing';
import { lineCurve } from '../lib/geo';
import { mesh, rimShell } from '../lib/meshes';
import { beamBundle } from '../lib/beams';
import { num } from '../lib/params';
import { seeded } from '../lib/rng';

/**
 * RoPE / YaRN micro: one unit circle per frequency pair. q (cyan) rotates by θ_i·m, k (magenta)
 * by θ_i·n with n = m − Δ: their angle stays constant — relative position. YaRN shows the original
 * (ghost) vector next to the interpolated one for low-frequency pairs.
 */
export function buildRotaryMicro(params: Params, theme: Theme, ctx: VisualBuildContext, yarnScale = 1): VisualHandle {
  const kit = createKit(theme, ctx, 'rotary-micro');
  const theta = num(params, 'theta', 10000, 2, 1e9);
  const K = 6;
  const lnB = Math.log(theta);
  const freqs: number[] = [];
  for (let i = 0; i < K; i++) {
    const f = 2.2 * Math.exp(-(i / (K - 1)) * (lnB / 4));
    const x = i / (K - 1);
    const ramp = yarnScale > 1 ? Math.min(1, Math.max(0, (x - 0.3) / 0.45)) : 0;
    freqs.push(f * (1 - ramp + ramp / yarnScale));
  }
  const ghostFreqs = freqs.map((_, i) => 2.2 * Math.exp(-(i / (K - 1)) * (lnB / 4)));
  const ringGeo = kit.bag.add(new TorusGeometry(1, 0.035, 8, kit.seg(96, 48)));
  const rings = instanced(kit, ringGeo, phaseRingMat(kit, { freqAttr: true, wobble: 0, speed: 1, hueShift: yarnScale > 1 ? 0.55 : 0 }), K, 'unit-circles');
  instanceFloat(rings, 'aFreq', (i) => freqs[i]);
  const cx = (i: number) => -5 + (10 * i) / (K - 1);
  for (let i = 0; i < K; i++) setTRS(rings, i, cx(i), i % 2 === 0 ? 0.6 : -0.6, 0, 0, 0, 0, 0.85);
  commit(rings);
  kit.root.add(rings);

  // Arrows: unit cylinder shaft (+Y) — instance per q, k, ghost.
  const shaft = kit.bag.add(new CylinderGeometry(0.03, 0.03, 1, 6));
  shaft.translate(0, 0.5, 0);
  const head = kit.bag.add(new ConeGeometry(0.08, 0.2, 8));
  head.translate(0, 0.9, 0);
  const nArrows = K * (yarnScale > 1 ? 3 : 2);
  const shafts = instanced(kit, shaft, glowMat(kit, '#ffffff', 1), nArrows, 'arrows');
  const heads = instanced(kit, head, glowMat(kit, '#ffffff', 1), nArrows, 'arrow-heads');
  const cq = new Color(theme.accent.cyan), ck = new Color(theme.accent.magenta), cg = new Color(theme.accent.violet);
  for (let j = 0; j < nArrows; j++) {
    const kind = Math.floor(j / K);
    const c = kind === 0 ? cq : kind === 1 ? ck : cg;
    const I = kind === 2 ? 0.8 : 2.6;
    setColor(shafts, j, c, I);
    setColor(heads, j, c, I);
  }
  commit(shafts, true);
  commit(heads, true);
  kit.root.add(shafts, heads);
  const hub = instanced(kit, kit.bag.add(new BoxGeometry(0.12, 0.12, 0.12)), glowMat(kit, theme.accent.ice, 2.5), K);
  for (let i = 0; i < K; i++) setTRS(hub, i, cx(i), i % 2 === 0 ? 0.6 : -0.6, 0, 0, 0, Math.PI / 4);
  commit(hub);
  kit.root.add(hub);

  const delta = 3;
  const place = (m: InstancedMesh, j: number, x: number, y: number, ang: number, len: number) => setTRS(m, j, x, y, 0.02, 0, 0, ang, len * 0.85);
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const pos = a.t * 1.4;
      for (let i = 0; i < K; i++) {
        const x = cx(i), y = i % 2 === 0 ? 0.6 : -0.6;
        const aq = -freqs[i] * pos;
        const ak = -freqs[i] * (pos - delta);
        place(shafts, i, x, y, aq, 1);
        place(heads, i, x, y, aq, 1);
        place(shafts, K + i, x, y, ak, 0.85);
        place(heads, K + i, x, y, ak, 0.85);
        if (yarnScale > 1) {
          const ag = -ghostFreqs[i] * pos;
          place(shafts, 2 * K + i, x, y, ag, 0.7);
          place(heads, 2 * K + i, x, y, ag, 0.7);
        }
      }
      commit(shafts);
      commit(heads);
    },
  });
}

/** ALiBi micro: causal bias bar-fields for three heads (steep → shallow slope), query row sweeping. */
export function buildAlibiMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'alibi-micro');
  const L = kit.low ? 8 : 12;
  const heads = [0, 1, 2];
  const cells: { h: number; i: number; j: number }[] = [];
  for (const h of heads) for (let i = 0; i < L; i++) for (let j = 0; j <= i; j++) cells.push({ h, i, j });
  const geo = kit.bag.add(new BoxGeometry(1, 1, 1));
  geo.translate(0, 0.5, 0);
  const bars = instanced(kit, geo, crystalMat(kit, { body: 0.7, opacity: 0.6, glowAttr: true, glowGain: 2.5, base: 0, height: 1 }), cells.length, 'bias-bars');
  const amber = new Color(theme.accent.amber), coral = new Color(theme.accent.coral), tmp = new Color();
  const cell = 2.8 / L;
  cells.forEach((c, k) => {
    const slope = [0.9, 0.45, 0.12][c.h];
    const d = (c.i - c.j) / (L - 1);
    const hgt = 0.08 + 2.2 * Math.max(0, 1 - slope * d * 1.05);
    const ox = -3.8 + c.h * 3.8;
    setTRS(bars, k, ox - 1.4 + (c.j + 0.5) * cell, -1.6, -1.4 + (c.i + 0.5) * cell, 0, 0, 0, cell * 0.8, hgt, cell * 0.8);
    tmp.copy(amber).lerp(coral, d);
    setColor(bars, k, tmp, 1.5);
  });
  commit(bars, true);
  const glow = instanceFloat(bars, 'aGlow', 0);
  kit.root.add(bars);
  const arr = glow.array as Float32Array;
  let last = -1;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const row = Math.floor(a.t * 2) % L;
      if (row === last) return;
      last = row;
      cells.forEach((c, k) => (arr[k] = c.i === row ? 1 : 0));
      glow.needsUpdate = true;
    },
  });
}

/** NoPE micro: tokens flow straight through a long refractive waveguide — no positional signal injected. */
export function buildNopeMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'nope-micro');
  const guide = mesh(kit, new CylinderGeometry(1.1, 1.1, 10, 6, 1, true), heroGlassMat(kit, theme.accent.ice, { thickness: 0.3 }));
  guide.rotation.z = Math.PI / 2;
  rimShell(kit, guide, theme.accent.ice, 1.8, 3, 1.01);
  kit.root.add(guide);
  const curves = [];
  const rand = seeded('nope-micro');
  for (let i = 0; i < 9; i++) {
    const y = (rand() - 0.5) * 1.4, z = (rand() - 0.5) * 1.4;
    curves.push(lineCurve(new Vector3(-5.5, y, z), new Vector3(5.5, y, z)));
  }
  kit.root.add(beamBundle(kit, curves, { radius: 0.025, tubular: 8, radial: 5 }, { color: theme.accent.ice, intensity: 2.4, dash: 5, speed: 0.6, useFlow: true }));
  const T = 8;
  const toks = instanced(kit, kit.bag.add(new BoxGeometry(0.35, 0.35, 0.35)), crystalMat(kit, { color: theme.slot.embedding, intensity: 1.6, opacity: 0.7 }), T, 'tokens');
  kit.root.add(toks);
  return finishKit(kit, {
    radius: 6,
    update(a) {
      for (let i = 0; i < T; i++) {
        const x = -5 + ((i / T + a.flow * 0.15) % 1 + 1) % 1 * 10;
        setTRS(toks, i, x, Math.sin(i * 2.1) * 0.4, Math.cos(i * 1.3) * 0.4, a.t, a.t * 0.7, 0);
      }
      commit(toks);
    },
  });
}

/** Learned absolute micro: the position-embedding table; the current position's row lifts out and glows. */
export function buildLearnedMicro(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'learned-micro');
  const P = kit.low ? 10 : 16, D = kit.low ? 16 : 24;
  const rand = seeded('learned-micro');
  const tiles = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), crystalMat(kit, { body: 0.75, opacity: 0.55, glowAttr: true, glowGain: 2.5 }), P * D, 'pos-table');
  const tmp = new Color(), c0 = new Color(theme.accent.violet), c1 = new Color(theme.accent.rose), c2 = new Color(theme.accent.cyan);
  const w = 10 / D, h = 7 / P;
  const vals: number[] = [];
  for (let p = 0; p < P; p++)
    for (let d = 0; d < D; d++) {
      const v = Math.sin(p * 0.45 + d * 0.9) * 0.6 + (rand() - 0.5) * 0.8;
      vals.push(v);
      tmp.copy(c0).lerp(v > 0 ? c1 : c2, Math.min(1, Math.abs(v)));
      setColor(tiles, p * D + d, tmp, 1.2 + Math.abs(v));
    }
  const glow = instanceFloat(tiles, 'aGlow', 0);
  const arr = glow.array as Float32Array;
  const layout = (row: number) => {
    for (let p = 0; p < P; p++)
      for (let d = 0; d < D; d++) {
        const i = p * D + d;
        const lift = p === row ? 0.6 : 0;
        setTRS(tiles, i, -5 + w * (d + 0.5), 3.5 - h * (p + 0.5), lift + vals[i] * 0.1, 0, 0, 0, w * 0.85, h * 0.8, 0.15 + Math.abs(vals[i]) * 0.2);
        arr[i] = p === row ? 1 : 0;
      }
    commit(tiles, true);
    glow.needsUpdate = true;
  };
  layout(0);
  kit.root.add(tiles);
  let last = 0;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const row = Math.floor(a.t * 1.2) % P;
      if (row !== last) {
        last = row;
        layout(row);
      }
    },
  });
}

