import { CylinderGeometry, IcosahedronGeometry, Mesh, BoxGeometry, TorusGeometry, TubeGeometry, Vector3, Color } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { crystalMat, glowMat, heroGlassMat, phaseRingMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setColor, setTRS } from '../lib/instancing';
import { helixCurve, polyCurve } from '../lib/geo';
import { mesh, rimShell } from '../lib/meshes';
import { particleStream } from '../lib/particles';
import { beamBundle } from '../lib/beams';
import { num, numAny } from '../lib/params';
import { seeded } from '../lib/rng';

/** Per-ring rotary frequency (visual speed) for N rings and RoPE base θ. */
function ropeFreqs(n: number, theta: number): number[] {
  const lnB = Math.log(Math.max(2, theta));
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(2.6 * Math.exp(-(i / Math.max(1, n - 1)) * (lnB / 4)));
  return out;
}

/**
 * RoPE (and YaRN when `yarnScale` > 1): interlocking gyroscope of rainbow phase rings
 * (hue = θ_i·pos, speed ∝ θ_i) wrapped by a double helix. YaRN stretches the low-frequency
 * (outer) rings into ellipses and slows them by the scale factor; nested spirals replace the helix.
 */
export function buildRotary(params: Params, theme: Theme, ctx: VisualBuildContext, yarnScale = 1): VisualHandle {
  const kit = createKit(theme, ctx, yarnScale > 1 ? 'yarn' : 'rope');
  const theta = num(params, 'theta', 10000, 2, 1e9);
  const isYarn = yarnScale > 1;
  const N = kit.low ? 6 : 10;
  const base = ropeFreqs(N, theta);
  const ramp = (i: number) => {
    const x = i / Math.max(1, N - 1);
    const t = Math.min(1, Math.max(0, (x - 0.3) / 0.45));
    return t * t * (3 - 2 * t);
  };
  const freqs = base.map((f, i) => (isYarn ? f * (1 - ramp(i) + ramp(i) / yarnScale) : f));

  const torus = kit.bag.add(new TorusGeometry(1, 0.05, kit.seg(10, 6), kit.seg(128, 64)));
  torus.rotateX(Math.PI / 2);
  const rings = instanced(kit, torus, phaseRingMat(kit, { freqAttr: true, cycles: 1, speed: 1, wobble: 0.1, hueShift: isYarn ? 0.55 : 0 }), N, 'rotary-rings');
  instanceFloat(rings, 'aFreq', (i) => freqs[i]);
  for (let i = 0; i < N; i++) {
    const r = 2.35 - (1.45 * i) / Math.max(1, N - 1);
    const tilt = Math.min(0.62, 0.75 / r) * (i % 2 === 0 ? 1 : -1);
    const phi = i * 1.1;
    const stretch = isYarn ? 1 + ramp(i) * Math.min(0.5, Math.log2(yarnScale) / 8) : 1;
    const sx = Math.min(r * stretch, 2.55);
    setTRS(rings, i, 0, 0, 0, tilt * Math.cos(phi), 0, tilt * Math.sin(phi), sx, r, r * (isYarn ? 1 / Math.sqrt(stretch) : 1));
  }
  commit(rings);
  kit.root.add(rings);

  // Double helix (RoPE) or nested multi-frequency spirals (YaRN).
  const spirals = isYarn
    ? [
        { r: 2.5, turns: 3.5, phase: 0, f: freqs[0] },
        { r: 1.95, turns: 2.2, phase: 1.2, f: freqs[Math.floor(N / 2)] },
        { r: 1.35, turns: 1.2, phase: 2.4, f: freqs[N - 1] },
      ]
    : [
        { r: 2.5, turns: 3, phase: 0, f: freqs[0] },
        { r: 2.5, turns: 3, phase: Math.PI, f: freqs[0] },
      ];
  for (const s of spirals) {
    const curve = helixCurve(isYarn ? (t: number) => s.r * (0.82 + 0.18 * Math.sin(t * Math.PI)) : s.r, -0.72, 0.72, s.turns, s.phase);
    const geo = kit.bag.add(new TubeGeometry(curve, kit.seg(160, 80), 0.028, kit.seg(6, 4), false));
    kit.root.add(new Mesh(geo, phaseRingMat(kit, { freq: s.f, cycles: s.turns, speed: 0.6, wobble: 0, hueShift: isYarn ? 0.5 : 0.25 })));
  }

  // Position counter core.
  const core = mesh(kit, new IcosahedronGeometry(0.28, 2), glowMat(kit, isYarn ? theme.accent.violet : theme.slot.posenc, 2.6));
  rimShell(kit, core, theme.accent.ice, 2, 2, 1.25);
  kit.root.add(core);
  kit.root.add(particleStream(kit, { count: 90, radiusMin: 0, radiusMax: 0.7, bottom: -0.8, height: 1.6, size: 0.05, swirl: 1.2, speed: 0.6, color: theme.slot.posenc, phaseMix: 0.6, seed: 'rope' }));

  return finishKit(kit, {
    radius: 2.6,
    halo: { radius: 2.75, y: -0.82, color: theme.slot.posenc },
    update(a) {
      core.scale.setScalar(1 + 0.15 * Math.sin(a.t * 5) * a.activity);
      rings.rotation.y = a.t * 0.08;
    },
  });
}

/** ALiBi: cascading translucent amber→coral stepped fins, one per head; step height decays linearly with distance at the head's slope m_h. */
export function buildAlibi(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'alibi');
  const H = Math.max(2, Math.min(ctx.config.model.nHeads || 16, kit.low ? 8 : 16));
  const S = kit.low ? 6 : 9;
  const box = kit.bag.add(new BoxGeometry(1, 1, 1));
  const fins = instanced(kit, box, crystalMat(kit, { body: 0.6, rim: 1.8, opacity: 0.45, glowAttr: true, glowGain: 2.2, base: -0.5, height: 1 }), H * S, 'alibi-fins');
  const amber = new Color(theme.accent.amber), coral = new Color(theme.accent.coral), tmp = new Color();
  for (let h = 0; h < H; h++) {
    const m = Math.pow(2, (-8 * (h + 1)) / H);
    const slope = (0.94 * m) / Math.pow(2, -8 / H);
    const ang = (h / H) * Math.PI * 2;
    for (let j = 0; j < S; j++) {
      const i = h * S + j;
      const r = 0.55 + (j / (S - 1)) * 1.9;
      const hgt = Math.max(0.06, 1.5 * (1 - slope * (j / (S - 1))));
      const c = Math.cos(ang), s = Math.sin(ang);
      setTRS(fins, i, c * r, -0.8 + hgt / 2, s * r, 0, -ang, 0, 0.22, hgt, 0.07 + 0.05 * (j / S));
      tmp.copy(amber).lerp(coral, h / (H - 1));
      setColor(fins, i, tmp, 1.6);
    }
  }
  commit(fins, true);
  const glow = instanceFloat(fins, 'aGlow', 0);
  kit.root.add(fins);
  const pillar = mesh(kit, new CylinderGeometry(0.16, 0.22, 1.6, 6), glowMat(kit, theme.accent.coral, 2.4));
  kit.root.add(pillar);
  kit.root.add(particleStream(kit, { count: 60, radiusMin: 0.2, radiusMax: 2.3, bottom: -0.8, height: 1.6, size: 0.045, swirl: 0.15, color: theme.accent.amber, phaseMix: 0.4, seed: 'alibi' }));
  const arr = glow.array as Float32Array;
  return finishKit(kit, {
    radius: 2.6,
    halo: { radius: 2.75, y: -0.82, color: theme.accent.amber },
    update(a) {
      const wave = (a.t * 0.45) % 1;
      for (let h = 0; h < H; h++)
        for (let j = 0; j < S; j++) {
          const d = j / (S - 1) - wave;
          arr[h * S + j] = Math.exp(-d * d * 40) * (0.3 + 0.7 * a.activity);
        }
      glow.needsUpdate = true;
    },
  });
}

/** NoPE: minimalist refractive crystal waveguide (hero transmission glass) with a straight light path. */
export function buildNope(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'nope');
  const slab = mesh(kit, new CylinderGeometry(2.0, 2.0, 0.34, 6, 1), heroGlassMat(kit, theme.accent.ice, { thickness: 0.4 }));
  slab.rotation.y = Math.PI / 6;
  rimShell(kit, slab, theme.accent.ice, 1.6, 3, 1.01);
  kit.root.add(slab);
  const ringGeo = kit.bag.add(new TorusGeometry(2.25, 0.02, 6, kit.seg(96, 48)));
  ringGeo.rotateX(Math.PI / 2);
  kit.root.add(new Mesh(ringGeo, glowMat(kit, theme.accent.ice, 2.2)));
  const beam = mesh(kit, new CylinderGeometry(0.03, 0.03, 1.6, 8), glowMat(kit, theme.accent.ice, 3));
  kit.root.add(beam);
  // Total-internal-reflection zigzag inside the slab.
  const pts: Vector3[] = [];
  for (let i = 0; i <= 8; i++) pts.push(new Vector3(-1.6 + (3.2 * i) / 8, i % 2 === 0 ? -0.12 : 0.12, 0));
  kit.root.add(beamBundle(kit, [polyCurve(pts)], { radius: 0.015, tubular: 64, radial: 4 }, { color: theme.accent.ice, intensity: 2.2, speed: 0.5, dash: 4 }));
  kit.root.add(particleStream(kit, { count: 70, radiusMin: 0, radiusMax: 1.7, bottom: -0.8, height: 1.6, size: 0.04, swirl: 0, color: theme.accent.ice, phaseMix: 0.7, seed: 'nope' }));
  return finishKit(kit, { radius: 2.4, halo: { radius: 2.45, y: -0.8, color: theme.accent.ice } });
}

/** Learned absolute: stacked glowing prismatic matrix tiles (positions × dims), current position row lights up. */
export function buildLearnedAbsolute(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'learned-absolute');
  const maxPos = numAny(params, ['maxPositions', 'maxPos', 'maxSeqLen'], ctx.config.training.seqLen || 4096, 16, 1e7);
  const P = Math.round(Math.min(10, Math.max(5, Math.log2(maxPos) - 4)));
  const D = kit.low ? 8 : 12;
  const L = 3;
  const rand = seeded('learned-abs');
  const geo = kit.bag.add(new BoxGeometry(1, 1, 1));
  const tiles = instanced(kit, geo, crystalMat(kit, { body: 0.7, rim: 1.4, opacity: 0.5, glowAttr: true, glowGain: 3, base: -0.5, height: 1 }), P * D * L, 'pos-tiles');
  const c0 = new Color(theme.accent.violet), c1 = new Color(theme.accent.rose), c2 = new Color(theme.accent.cyan), tmp = new Color();
  const w = 4.2 / D, dz = 2.2 / P;
  for (let l = 0; l < L; l++)
    for (let p = 0; p < P; p++)
      for (let d = 0; d < D; d++) {
        const i = (l * P + p) * D + d;
        const v = 0.5 + 0.5 * Math.sin(p * 0.7 + d * (0.3 + l * 0.2)) * (0.6 + 0.4 * rand());
        setTRS(tiles, i, -2.1 + w * (d + 0.5) + l * 0.08, -0.55 + l * 0.5, -1.1 + dz * (p + 0.5) - l * 0.08, 0, 0, 0, w * 0.82, 0.06 + 0.1 * v, dz * 0.8);
        tmp.copy(c0).lerp(v > 0.5 ? c1 : c2, Math.abs(v - 0.5) * 2);
        setColor(tiles, i, tmp, 1.2 + v);
      }
  commit(tiles, true);
  const glow = instanceFloat(tiles, 'aGlow', 0);
  kit.root.add(tiles);
  kit.root.add(particleStream(kit, { count: 60, radiusMin: 0.3, radiusMax: 2.2, bottom: -0.8, height: 1.6, size: 0.04, swirl: 0.1, color: theme.accent.rose, phaseMix: 0.5, seed: 'learned' }));
  const arr = glow.array as Float32Array;
  let lastRow = -1;
  return finishKit(kit, {
    radius: 2.6,
    halo: { radius: 2.7, y: -0.8, color: theme.accent.rose },
    update(a) {
      const row = Math.floor(a.t * 1.5) % P;
      if (row === lastRow) return;
      lastRow = row;
      for (let l = 0; l < L; l++) for (let p = 0; p < P; p++) for (let d = 0; d < D; d++) arr[(l * P + p) * D + d] = p === row ? 1 : 0;
      glow.needsUpdate = true;
    },
  });
}

