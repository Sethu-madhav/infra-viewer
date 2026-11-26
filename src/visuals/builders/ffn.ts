import { Color, CylinderGeometry, DodecahedronGeometry, Group, Mesh, OctahedronGeometry, TorusGeometry, TubeGeometry, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit } from '../lib/kit';
import { crystalMat, glassMat, glowMat, iridescentMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setAlong, setColor, setTRS } from '../lib/instancing';
import { arcCurve, helixCurve, polyCurve } from '../lib/geo';
import { mesh, rimShell } from '../lib/meshes';
import { particleStream } from '../lib/particles';
import { beamBundle, setBeamActive } from '../lib/beams';
import { num } from '../lib/params';
import { hash01, pickK } from '../lib/rng';
import { GOLDEN, coreOrb } from './common';

/**
 * Dense gated FFN (SwiGLU / GeGLU): twin interlocking wave-prisms (Up + Gate) twisted like a DNA
 * ladder whose rungs are the elementwise ⊙ products, feeding a wide Down-projection prism crown.
 */
export function buildGatedFfn(params: Params, theme: Theme, ctx: VisualBuildContext, variant: 'swiglu' | 'geglu'): VisualHandle {
  const kit = createKit(theme, ctx, variant);
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * 2.67, 16, 1e6);
  const ratio = Math.min(1, Math.max(0, Math.log2(ffnDim / dModel) / 2.5));
  const R = 0.85 + 0.55 * ratio;
  const turns = variant === 'swiglu' ? 1.5 : 2;
  const sides = variant === 'swiglu' ? 4 : 3;
  const gateColor = variant === 'swiglu' ? theme.accent.magenta : theme.accent.amber;
  const y0 = -2.3, y1 = 1.0;
  const helices = [
    { phase: 0, color: theme.accent.cyan },
    { phase: Math.PI, color: gateColor },
  ];
  for (const h of helices) {
    const curve = helixCurve(R, y0, y1, turns, h.phase);
    const geo = kit.bag.add(new TubeGeometry(curve, kit.seg(140, 70), 0.2, sides, false));
    const m = new Mesh(geo, crystalMat(kit, { color: h.color, intensity: 1.8, body: 0.65, rim: 2.2, opacity: 0.6, base: y0, height: y1 - y0, bands: 2 }));
    kit.root.add(m);
  }
  // Rungs (⊙ products) + product nodes on the axis.
  const rungs = kit.low ? 6 : 10;
  const rungGeo = kit.bag.add(new CylinderGeometry(0.035, 0.035, 1, 6));
  const rungMesh = instanced(kit, rungGeo, crystalMat(kit, { color: theme.accent.gold, intensity: 2.2, opacity: 0.8, glowAttr: true, glowGain: 2.5 }), rungs, 'gate-rungs');
  const nodes = instanced(kit, kit.bag.add(new OctahedronGeometry(0.11, 0)), glowMat(kit, theme.accent.gold, 3), rungs, 'product-nodes');
  for (let i = 0; i < rungs; i++) {
    const t = (i + 0.5) / rungs;
    const a = t * turns * Math.PI * 2;
    const y = y0 + (y1 - y0) * t;
    setAlong(rungMesh, i, 0, y, 0, Math.cos(a), 0, Math.sin(a), 1, 2 * R, 1);
    setTRS(nodes, i, 0, y, 0, 0, a, 0);
  }
  commit(rungMesh);
  commit(nodes);
  const glow = instanceFloat(rungMesh, 'aGlow', 0);
  kit.root.add(rungMesh, nodes);
  // Down-projection crown.
  const crown = mesh(kit, new CylinderGeometry(2.2, 1.25, 0.8, 6, 1), glassMat(kit, theme.accent.violet, { opacity: 0.3, emissiveIntensity: 0.5 }));
  crown.position.y = 1.85;
  rimShell(kit, crown, theme.accent.violet, 2.2, 2.2, 1.01);
  kit.root.add(crown);
  const crownRing = kit.bag.add(new TorusGeometry(2.2, 0.03, 6, kit.seg(6 * 8, 24)));
  crownRing.rotateX(Math.PI / 2);
  const cr = new Mesh(crownRing, glowMat(kit, theme.accent.violet, 2.6));
  cr.position.y = 2.25;
  kit.root.add(cr);
  const baseRing = kit.bag.add(new TorusGeometry(R + 0.4, 0.03, 6, kit.seg(64, 32)));
  baseRing.rotateX(Math.PI / 2);
  const br = new Mesh(baseRing, glowMat(kit, theme.accent.cyan, 2.2));
  br.position.y = y0 - 0.15;
  kit.root.add(br);
  kit.root.add(particleStream(kit, { count: 110, radiusMin: 0, radiusMax: R * 0.8, bottom: -2.4, height: 4.6, size: 0.05, swirl: 1.0, color: gateColor, phaseMix: 0.6, seed: variant }));
  const arr = glow.array as Float32Array;
  return finishKit(kit, {
    radius: 3.0,
    halo: { radius: Math.max(2.4, R + 0.8), y: -2.5, color: gateColor },
    update(a) {
      const w = ((a.flow * 0.5) % 1 + 1) % 1;
      for (let i = 0; i < rungs; i++) {
        const d = (i + 0.5) / rungs - w;
        arr[i] = Math.exp(-d * d * 30) * (0.3 + 0.7 * a.activity);
      }
      glow.needsUpdate = true;
      crown.rotation.y = a.t * 0.15;
    },
  });
}

/** ReLU MLP: an up-projection prism and a down-projection prism joined by a glowing hinge (the ReLU kink). */
export function buildReluMlp(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'relu-mlp');
  const dModel = Math.max(64, ctx.config.model.dModel || 4096);
  const ffnDim = num(params, 'ffnDim', dModel * 4, 16, 1e6);
  const W = 1.7 + 0.6 * Math.min(1, Math.max(0, Math.log2(ffnDim / dModel) / 2.5));
  const up = mesh(kit, new CylinderGeometry(W, 0.85, 2.0, 4, 1), glassMat(kit, theme.accent.cyan, { opacity: 0.3, emissiveIntensity: 0.5 }));
  up.position.y = -1.35;
  up.rotation.y = Math.PI / 4;
  rimShell(kit, up, theme.accent.cyan, 2.2, 2, 1.01);
  const down = mesh(kit, new CylinderGeometry(0.85, W, 2.0, 4, 1), glassMat(kit, theme.accent.magenta, { opacity: 0.3, emissiveIntensity: 0.5 }));
  down.rotation.y = Math.PI / 4;
  rimShell(kit, down, theme.accent.magenta, 2.2, 2, 1.01);
  const hinge = new Mesh(kit.bag.add(new TorusGeometry(W * 0.95, 0.06, 8, kit.seg(4 * 12, 16))), glowMat(kit, theme.accent.gold, 2.6));
  hinge.rotation.x = Math.PI / 2;
  hinge.position.y = -0.2;
  const pin = mesh(kit, new CylinderGeometry(0.09, 0.09, W * 2.3, 12), iridescentMat(kit, theme.accent.gold, { emissiveIntensity: 0.5 }));
  pin.rotation.z = Math.PI / 2;
  pin.position.y = -0.2;
  const pivot = new Group();
  pivot.position.y = -0.2;
  down.position.y = 1.15;
  pivot.add(down);
  kit.root.add(up, hinge, pin, pivot);
  // The ReLU curve itself, glowing on the front face of the hinge.
  const z = W * 0.75;
  kit.root.add(beamBundle(kit, [polyCurve([new Vector3(-1.4, -0.2, z), new Vector3(0, -0.2, z), new Vector3(1.2, 1.0, z)])], { radius: 0.045, tubular: 48 }, { color: theme.accent.gold, intensity: 2.8, dash: 2, speed: 0.6, useFlow: true }));
  kit.root.add(particleStream(kit, { count: 90, radiusMin: 0.1, radiusMax: 0.9, bottom: -2.4, height: 4.6, size: 0.05, swirl: 0.3, pinch: 0.6, color: theme.accent.cyan, seed: 'relu' }));
  return finishKit(kit, {
    radius: 2.9,
    halo: { radius: W + 0.5, y: -2.45, color: theme.accent.gold },
    update(a) {
      pivot.rotation.x = Math.sin(a.t * 1.3) * 0.07 * (0.3 + a.activity);
    },
  });
}

/**
 * MoE: radial constellation of dodecahedral expert pods around a pulsing router orb; neon arcs fire
 * ONLY to the top-k active experts (re-picked each forward phase / micro-batch); shared experts are
 * luminous central pillars.
 */
export function buildMoe(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'moe');
  const E = Math.max(1, Math.min(Math.round(num(params, 'numExperts', 64, 1, 4096)), kit.low ? 32 : 64));
  const K = Math.max(1, Math.min(Math.round(num(params, 'topK', 8, 1, 64)), E));
  const S = Math.max(0, Math.min(Math.round(num(params, 'numShared', 1, 0, 16)), 4));
  const pod = Math.min(0.26, Math.max(0.13, 0.26 * Math.sqrt(16 / E)));
  const pos: Vector3[] = [];
  for (let i = 0; i < E; i++) {
    const y = -1.95 + (3.9 * (i + 0.5)) / E;
    const r = Math.max(1.6, 2.75 * Math.sqrt(Math.max(0, 1 - (y / 2.6) * (y / 2.6))));
    const a = i * GOLDEN;
    pos.push(new Vector3(Math.cos(a) * r, y, Math.sin(a) * r));
  }
  const pods = instanced(kit, kit.bag.add(new DodecahedronGeometry(1, 0)), crystalMat(kit, { body: 0.6, rim: 2.2, opacity: 0.6, glowAttr: true, glowGain: 2.4, base: -1, height: 2 }), E, 'expert-pods');
  const hue = new Color();
  for (let i = 0; i < E; i++) {
    setTRS(pods, i, pos[i].x, pos[i].y, pos[i].z, i, i * 0.7, 0, pod);
    hue.set(theme.accent.magenta).lerp(new Color(i % 3 === 0 ? theme.accent.violet : theme.accent.rose), (i % 7) / 7);
    setColor(pods, i, hue, 1.5);
  }
  commit(pods, true);
  const podGlow = instanceFloat(pods, 'aGlow', 0);
  kit.root.add(pods);
  const router = coreOrb(kit, theme.accent.ice, 0.42);
  kit.root.add(router.shell);
  if (S > 0) {
    const pillar = instanced(kit, kit.bag.add(new CylinderGeometry(0.1, 0.1, 4.6, 8)), crystalMat(kit, { color: theme.accent.gold, intensity: 2.4, body: 0.9, rim: 2.4, opacity: 0.8, base: -2.3, height: 4.6, bands: 2 }), S, 'shared-experts');
    for (let s = 0; s < S; s++) {
      const a = (s / S) * Math.PI * 2 + 0.3;
      setTRS(pillar, s, Math.cos(a) * 0.8, 0, Math.sin(a) * 0.8);
    }
    commit(pillar);
    kit.root.add(pillar);
  }
  const origin = new Vector3(0, 0, 0);
  const arcs = beamBundle(
    kit,
    pos.map((p, i) => arcCurve(origin, p.clone().multiplyScalar(1 - (pod * 1.1) / p.length()), 0.5 + 0.3 * hash01(i, 3))),
    { radius: 0.022, tubular: 28, radial: 4 },
    { color: theme.accent.magenta, intensity: 3, base: 0.5, dash: 2, speed: 1.2, active: true, phaseMix: 0.25 },
  );
  kit.root.add(arcs);
  const glowArr = podGlow.array as Float32Array;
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
  repick(1);
  level.set(target);
  kit.root.add(particleStream(kit, { count: 80, radiusMin: 0, radiusMax: 0.5, bottom: -2.4, height: 4.8, size: 0.05, swirl: 1.4, color: theme.accent.ice, phaseMix: 0.7, seed: 'moe' }));
  return finishKit(kit, {
    radius: 3.1,
    halo: { radius: 3.1, y: -2.45, color: theme.accent.magenta },
    update(a) {
      const sub = a.phase === 'forward' ? Math.min(2, Math.floor(a.phaseT * 3)) : -1;
      const nt = a.stepIndex * 4 + (sub < 0 ? 3 : sub);
      if ((a.phase === 'forward' && nt !== tick) || a.stepChanged) {
        tick = nt;
        if (a.phase === 'forward' || tick < 0) repick(nt * 2654435761);
      }
      const k = Math.min(1, a.dt * 8);
      const fwd = a.phase === 'forward' ? 1 : a.phase === 'backward' ? 0.7 : 0.35;
      for (let i = 0; i < E; i++) {
        level[i] += (target[i] - level[i]) * k;
        glowArr[i] = level[i] * (0.4 + 0.6 * fwd);
        setBeamActive(arcs, i, level[i] < 0.02 ? 0 : level[i] * fwd);
      }
      podGlow.needsUpdate = true;
      router.shell.scale.setScalar(1 + 0.15 * Math.sin(a.t * 6) * a.activity);
      pods.rotation.y = a.t * 0.05;
      arcs.rotation.y = pods.rotation.y;
    },
  });
}

