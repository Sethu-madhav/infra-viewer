import {
  BoxGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  IcosahedronGeometry,
  LatheGeometry,
  Mesh,
  OctahedronGeometry,
  TorusGeometry,
  TubeGeometry,
  Vector2,
  Vector3,
} from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glassMat, glowMat, iridescentMat, phaseRingMat, rimMat, vortexMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setAlong, setColor, setTRS } from '../lib/instancing';
import { FnCurve, helixCurve, lineCurve } from '../lib/geo';
import { mesh, rimShell } from '../lib/meshes';
import { particleStream } from '../lib/particles';
import { beamBundle } from '../lib/beams';
import { num } from '../lib/params';
import { coreOrb } from './common';

const BLOCK_R = 3.1;

function headCount(kit: Kit): number {
  return Math.max(1, Math.min(kit.ctx.config.model.nHeads || 16, kit.low ? 16 : 32));
}

function plinth(kit: Kit, color: string, y: number, r = 2.95): void {
  const g = mesh(kit, new CylinderGeometry(r, r * 1.03, 0.12, kit.seg(64, 32)), glassMat(kit, color, { opacity: 0.22, emissiveIntensity: 0.4 }));
  g.position.y = y;
  kit.root.add(g);
  const ringGeo = kit.bag.add(new TorusGeometry(r, 0.025, 6, kit.seg(96, 48)));
  ringGeo.rotateX(Math.PI / 2);
  const ring = new Mesh(ringGeo, glowMat(kit, color, 2.4));
  ring.position.y = y + 0.07;
  kit.root.add(ring);
}

/** MHA: wide parallel cathedral — per head a cyan Q, magenta K and violet V crystal column on radial naves. */
export function buildMha(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mha');
  const H = headCount(kit);
  const col = kit.bag.add(new CylinderGeometry(0.075, 0.09, 1, 6));
  const cols = instanced(kit, col, crystalMat(kit, { body: 0.6, rim: 2, opacity: 0.55, base: -0.5, height: 1, bands: 1 }), H * 3, 'qkv-columns');
  const cQ = new Color(theme.accent.cyan), cK = new Color(theme.accent.magenta), cV = new Color(theme.accent.violet);
  const thick = Math.min(1.4, 18 / H);
  for (let h = 0; h < H; h++) {
    const a = (h / H) * Math.PI * 2;
    const c = Math.cos(a), s = Math.sin(a);
    const specs: [number, number, Color][] = [
      [1.3, 3.4, cQ],
      [2.1, 4.2, cK],
      [2.75, 4.6, cV],
    ];
    specs.forEach(([r, hgt, color], k) => {
      setTRS(cols, h * 3 + k, c * r, -2.3 + hgt / 2, s * r, 0, 0, 0, thick, hgt, thick);
      setColor(cols, h * 3 + k, color, 1.7);
    });
  }
  commit(cols, true);
  kit.root.add(cols);
  // Cathedral vault: arches over each nave.
  const archGeo = kit.bag.add(new TorusGeometry(0.72, 0.018, 5, kit.seg(24, 12), Math.PI));
  const arches = instanced(kit, archGeo, glowMat(kit, theme.accent.ice, 1.8), H, 'arches');
  for (let h = 0; h < H; h++) {
    const a = (h / H) * Math.PI * 2;
    setTRS(arches, h, Math.cos(a) * 2.02, 1.8, Math.sin(a) * 2.02, 0, -a, 0, 1);
  }
  commit(arches);
  kit.root.add(arches);
  const vault = kit.bag.add(new TorusGeometry(2.75, 0.035, 6, kit.seg(96, 48)));
  vault.rotateX(Math.PI / 2);
  const vaultM = new Mesh(vault, glowMat(kit, theme.accent.cyan, 2.4));
  vaultM.position.y = 2.32;
  kit.root.add(vaultM);
  plinth(kit, theme.accent.cyan, -2.42);
  const core = coreOrb(kit, theme.accent.ice, 0.45);
  kit.root.add(core.shell);
  kit.root.add(particleStream(kit, { count: 140, radiusMin: 0.2, radiusMax: 2.9, bottom: -2.3, height: 4.6, size: 0.05, swirl: 0.12, color: theme.accent.cyan, seed: 'mha' }));
  return finishKit(kit, {
    radius: BLOCK_R,
    halo: { radius: 3.2, y: -2.5, color: theme.accent.cyan },
    update(a) {
      core.shell.scale.setScalar(1 + 0.12 * Math.sin(a.t * 4) * a.activity);
      core.shell.rotation.y = a.t * 0.5;
    },
  });
}

/** GQA: query beams braided through fibre-optic conduits into fewer shared emerald KV cores. */
export function buildGqa(params: Params, theme: Theme, ctx: VisualBuildContext, forceKv?: number): VisualHandle {
  const kit = createKit(theme, ctx, forceKv === 1 ? 'mqa' : 'gqa');
  const H = headCount(kit);
  const G = Math.max(1, Math.min(forceKv ?? num(params, 'numKvHeads', 8, 1, 1024), H, 16));
  const qGeo = kit.bag.add(new CylinderGeometry(0.07, 0.085, 3.2, 6));
  const q = instanced(kit, qGeo, crystalMat(kit, { color: theme.accent.cyan, intensity: 1.7, rim: 2, opacity: 0.55, base: -1.6, height: 3.2 }), H, 'q-columns');
  const qPos: Vector3[] = [];
  for (let h = 0; h < H; h++) {
    const a = (h / H) * Math.PI * 2;
    const p = new Vector3(Math.cos(a) * 1.35, -0.6, Math.sin(a) * 1.35);
    qPos.push(p);
    setTRS(q, h, p.x, p.y, p.z, 0, 0, 0, Math.min(1.3, 18 / H));
  }
  commit(q);
  kit.root.add(q);

  const kvGeo = kit.bag.add(new OctahedronGeometry(0.3, 0));
  const kvScale = Math.min(1.6, 0.7 + 3.2 / G);
  const kv = instanced(kit, kvGeo, crystalMat(kit, { color: theme.accent.emerald, intensity: 1.8, body: 0.8, rim: 2.4, opacity: 0.75, base: -0.3, height: 0.6, glowAttr: true, glowGain: 1.8 }), G, 'kv-cores');
  const kvPos: Vector3[] = [];
  for (let g = 0; g < G; g++) {
    const a = ((g + 0.5) / G) * Math.PI * 2 - Math.PI / H;
    const p = new Vector3(Math.cos(a) * 2.55, 0.9, Math.sin(a) * 2.55);
    if (G === 1) p.set(0, 0.9, 0);
    kvPos.push(p);
    setTRS(kv, g, p.x, p.y, p.z, 0, -a, 0, kvScale, kvScale * 2.1, kvScale);
  }
  commit(kv);
  const kvGlow = instanceFloat(kv, 'aGlow', 0.3);
  kit.root.add(kv);
  // Inner glowing hearts of each KV core.
  const heart = instanced(kit, kit.bag.add(new IcosahedronGeometry(0.11, 1)), glowMat(kit, theme.accent.emerald, 3), G);
  kvPos.forEach((p, g) => setTRS(heart, g, p.x, p.y, p.z, 0, 0, 0, kvScale));
  commit(heart);
  kit.root.add(heart);

  // Braided conduits: each query column top → its group's KV core, twisting around the group axis.
  const curves = [];
  for (let h = 0; h < H; h++) {
    const g = Math.floor((h * G) / H);
    const a = qPos[h].clone().setY(1.0);
    const b = kvPos[g];
    const k = (h % Math.max(1, H / G)) / Math.max(1, H / G);
    const twist = k * Math.PI * 2;
    const mid = a.clone().lerp(b, 0.5).add(new Vector3(0, 0.9, 0));
    const pa = a.clone(), pb = b.clone();
    curves.push(
      new FnCurve((t, out) => {
        const it = 1 - t;
        out.set(0, 0, 0).addScaledVector(pa, it * it).addScaledVector(mid, 2 * it * t).addScaledVector(pb, t * t);
        const w = Math.sin(t * Math.PI) * 0.18;
        out.x += Math.cos(twist + t * 9) * w;
        out.y += Math.sin(twist + t * 9) * w;
        return out;
      }),
    );
  }
  kit.root.add(beamBundle(kit, curves, { radius: 0.022, tubular: 40, radial: 4 }, { color: theme.accent.teal, intensity: 2.6, dash: 2, speed: 0.6, useFlow: true, phaseMix: 0.3 }));
  plinth(kit, theme.accent.emerald, -2.42);
  kit.root.add(particleStream(kit, { count: 110, radiusMin: 0.3, radiusMax: 2.6, bottom: -2.3, height: 4.6, size: 0.05, swirl: 0.25, color: theme.accent.cyan, seed: 'gqa' }));
  const arr = kvGlow.array as Float32Array;
  return finishKit(kit, {
    radius: BLOCK_R,
    halo: { radius: 3.2, y: -2.5, color: theme.accent.emerald },
    update(a) {
      for (let g = 0; g < G; g++) arr[g] = 0.3 + 0.5 * a.activity * (0.5 + 0.5 * Math.sin(a.t * 3 + g * 1.7));
      kvGlow.needsUpdate = true;
    },
  });
}

/** MQA: a dramatic fan-in cone collapsing every query beam into one golden KV monolith. */
export function buildMqa(_params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mqa');
  const H = headCount(kit);
  const tips: Vector3[] = [];
  const qs = instanced(kit, kit.bag.add(new OctahedronGeometry(0.12, 0)), crystalMat(kit, { color: theme.accent.cyan, intensity: 2, opacity: 0.8, base: -0.12, height: 0.24 }), H, 'q-tips');
  for (let h = 0; h < H; h++) {
    const a = (h / H) * Math.PI * 2;
    const p = new Vector3(Math.cos(a) * 2.9, 2.3, Math.sin(a) * 2.9);
    tips.push(p);
    setTRS(qs, h, p.x, p.y, p.z, 0, a, 0, 1, 1.8, 1);
  }
  commit(qs);
  kit.root.add(qs);
  const apex = new Vector3(0, 1.05, 0);
  kit.root.add(beamBundle(kit, tips.map((t) => lineCurve(t, apex)), { radius: 0.02, tubular: 12, radial: 4 }, { color: theme.accent.cyan, intensity: 2.6, dash: 2.5, speed: 0.7, useFlow: true }));
  const coneGeo = kit.bag.add(new ConeGeometry(2.9, 1.25, kit.seg(64, 32), 1, true));
  coneGeo.rotateX(Math.PI);
  const cone = new Mesh(coneGeo, rimMat(kit, theme.accent.gold, 1.2, 1.4));
  cone.position.y = 1.67;
  kit.root.add(cone);
  const mono = mesh(kit, new BoxGeometry(0.75, 3.2, 0.75, 1, 4, 1), iridescentMat(kit, theme.accent.gold, { emissive: theme.accent.amber, emissiveIntensity: 0.55, metalness: 0.75, roughness: 0.15 }));
  mono.position.y = -0.55;
  rimShell(kit, mono, theme.accent.gold, 2.6, 2, 1.03);
  kit.root.add(mono);
  const seam = mesh(kit, new BoxGeometry(0.08, 3.3, 0.78), glowMat(kit, theme.accent.gold, 3));
  seam.position.y = -0.55;
  kit.root.add(seam);
  plinth(kit, theme.accent.gold, -2.42, 2.2);
  kit.root.add(particleStream(kit, { count: 90, radiusMin: 0.5, radiusMax: 1.4, bottom: -2.3, height: 3.3, size: 0.05, swirl: 0.6, color: theme.accent.gold, phaseMix: 0.5, seed: 'mqa' }));
  return finishKit(kit, {
    radius: BLOCK_R,
    halo: { radius: 3.2, y: -2.5, color: theme.accent.gold },
    update(a) {
      mono.rotation.y = Math.sin(a.t * 0.4) * 0.25;
      seam.rotation.y = mono.rotation.y;
    },
  });
}

/** MLA: hyperbolic vortex funnel compressing into a pulsing ultraviolet latent core (∝ kvLoraRank), expanding via up-projection prisms. */
export function buildMla(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mla');
  const rank = num(params, 'kvLoraRank', 512, 8, 8192);
  const rc = Math.min(0.75, Math.max(0.25, 0.1 + 0.1 * Math.log2(rank / 16)));
  const waist = Math.max(0.42, rc * 0.85);
  const pts: Vector2[] = [];
  const N = kit.seg(40, 20);
  for (let i = 0; i <= N; i++) {
    const y = -2.4 + (4.8 * i) / N;
    pts.push(new Vector2(waist + (2.65 - waist) * Math.pow(Math.abs(y) / 2.4, 1.6), y));
  }
  const lathe = kit.bag.add(new LatheGeometry(pts, kit.seg(72, 36)));
  kit.root.add(new Mesh(lathe, vortexMat(kit, theme.accent.cyan, theme.accent.ultraviolet, theme.accent.magenta, { arms: 6, twist: 0.7, intensity: 1.6 })));
  const core = coreOrb(kit, theme.accent.ultraviolet, rc);
  kit.root.add(core.shell);
  // Up-projection prisms (W_UK magenta / W_UV violet) on the upper flare; down-projection (W_DKV) below.
  const prismGeo = kit.bag.add(new CylinderGeometry(0.0, 0.16, 0.7, 4));
  const nUp = 8, nDown = 4;
  const prisms = instanced(kit, prismGeo, crystalMat(kit, { body: 0.7, rim: 2, opacity: 0.7, base: -0.35, height: 0.7 }), nUp + nDown, 'projections');
  for (let i = 0; i < nUp; i++) {
    const a = (i / nUp) * Math.PI * 2;
    const r = 1.75;
    setAlong(prisms, i, Math.cos(a) * r, 1.55, Math.sin(a) * r, Math.cos(a), 0.9, Math.sin(a));
    setColor(prisms, i, i % 2 === 0 ? theme.accent.magenta : theme.accent.violet, 1.8);
  }
  for (let i = 0; i < nDown; i++) {
    const a = ((i + 0.5) / nDown) * Math.PI * 2;
    const r = 1.6;
    setAlong(prisms, nUp + i, Math.cos(a) * r, -1.45, Math.sin(a) * r, -Math.cos(a) * 0.8, 1, -Math.sin(a) * 0.8, 1.2, 1.2, 1.2);
    setColor(prisms, nUp + i, theme.accent.cyan, 1.8);
  }
  commit(prisms, true);
  kit.root.add(prisms);
  // Decoupled RoPE key strand bypassing the latent.
  const ropeHelix = helixCurve(0.9 + rc * 0.4, -2.3, 2.3, 2.5, 0.4);
  const ropeGeo = kit.bag.add(new TubeGeometry(ropeHelix, kit.seg(120, 60), 0.025, 5, false));
  kit.root.add(new Mesh(ropeGeo, phaseRingMat(kit, { freq: 1.5, cycles: 3, speed: 0.6, wobble: 0, hueShift: 0.85, saturation: 0.45 })));
  kit.root.add(particleStream(kit, { count: 180, radiusMin: 0.9, radiusMax: 2.4, bottom: -2.4, height: 4.8, size: 0.05, swirl: 0.9, pinch: waist / 2, color: theme.accent.ultraviolet, phaseMix: 0.55, seed: 'mla' }));
  return finishKit(kit, {
    radius: BLOCK_R,
    halo: { radius: 3.0, y: -2.45, color: theme.accent.ultraviolet },
    update(a) {
      const beat = Math.pow(0.5 + 0.5 * Math.sin(a.t * 3.2), 3);
      core.shell.scale.setScalar(1 + 0.18 * beat * a.activity);
      core.shell.rotation.y = a.t * 0.7;
      prisms.rotation.y = -a.t * 0.12;
    },
  });
}

/** SWA: stacked striped token rings with a luminous sliding window arc (arc length = window / seqLen). */
export function buildSwa(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'swa');
  const seqLen = Math.max(1, ctx.config.training.seqLen || 8192);
  const window = num(params, 'window', 4096, 1, 1e8);
  const frac = Math.min(1, Math.max(0.04, window / seqLen));
  const R = 6;
  const ringGeo = kit.bag.add(new TorusGeometry(2.5, 0.03, 5, kit.seg(96, 48)));
  ringGeo.rotateX(Math.PI / 2);
  const rings = instanced(kit, ringGeo, glowMat(kit, theme.accent.cobalt, 0.9, { opacity: 0.5, additive: true }), R, 'stripe-rings');
  const arcGeo = kit.bag.add(new TorusGeometry(2.5, 0.12, 6, kit.seg(64, 24), frac * Math.PI * 2));
  arcGeo.rotateX(Math.PI / 2);
  const arcs = instanced(kit, arcGeo, crystalMat(kit, { color: theme.accent.teal, intensity: 2.2, body: 0.9, rim: 2.2, opacity: 0.8, pulse: 0.6, base: -0.12, height: 0.24 }), R, 'window-arcs');
  const yOf = (r: number) => -1.9 + (3.8 * r) / (R - 1);
  for (let r = 0; r < R; r++) setTRS(rings, r, 0, yOf(r), 0);
  commit(rings);
  kit.root.add(rings, arcs);
  // Token pillars around the ring; those inside the window glow.
  const T = kit.low ? 32 : 48;
  const pillars = instanced(kit, kit.bag.add(new BoxGeometry(0.09, 4.3, 0.09)), crystalMat(kit, { color: theme.accent.cyan, intensity: 1.2, opacity: 0.35, glowAttr: true, glowGain: 3, base: -2.15, height: 4.3 }), T, 'token-pillars');
  for (let t = 0; t < T; t++) {
    const a = (t / T) * Math.PI * 2;
    setTRS(pillars, t, Math.cos(a) * 2.78, 0, Math.sin(a) * 2.78, 0, -a, 0);
  }
  commit(pillars);
  const glow = instanceFloat(pillars, 'aGlow', 0);
  kit.root.add(pillars);
  // KV heads column at the centre.
  const G = Math.max(1, Math.min(num(params, 'numKvHeads', 8, 1, 128), 12));
  const kv = instanced(kit, kit.bag.add(new OctahedronGeometry(0.16, 0)), crystalMat(kit, { color: theme.accent.emerald, intensity: 2, opacity: 0.8, base: -0.16, height: 0.32 }), G, 'kv');
  for (let g = 0; g < G; g++) setTRS(kv, g, Math.cos(g * 2.4) * 0.35, -1.9 + (3.8 * g) / Math.max(1, G - 1), Math.sin(g * 2.4) * 0.35, 0, g, 0, 1, 1.6, 1);
  commit(kv);
  kit.root.add(kv);
  plinth(kit, theme.accent.teal, -2.42);
  const arr = glow.array as Float32Array;
  const span = frac * Math.PI * 2;
  return finishKit(kit, {
    radius: BLOCK_R,
    halo: { radius: 3.2, y: -2.5, color: theme.accent.teal },
    update(a) {
      const head = a.t * 0.5;
      for (let r = 0; r < R; r++) setTRS(arcs, r, 0, yOf(r), 0, 0, -(head + r * 0.35), 0);
      commit(arcs);
      // Glow pillars inside window of the middle ring (angle measured like TorusGeometry arc after rotateX).
      const start = head + 2.5 * 0.35;
      for (let t = 0; t < T; t++) {
        const ang = (t / T) * Math.PI * 2;
        let d = (ang - start) % (Math.PI * 2);
        if (d < 0) d += Math.PI * 2;
        arr[t] = d <= span ? 0.6 + 0.4 * a.activity : 0;
      }
      glow.needsUpdate = true;
    },
  });
}

