import { BoxGeometry, CylinderGeometry, EdgesGeometry, LineSegments, Mesh, OctahedronGeometry, TorusGeometry, Vector3 } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glowMat, lineMat, phaseRingMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setColor, setTRS } from '../lib/instancing';
import { arcCurve, lineCurve } from '../lib/geo';
import { beamBundle } from '../lib/beams';
import { num } from '../lib/params';

/**
 * Head → KV mapping close-up (MHA / GQA / MQA / SWA): query heads (top row) wired to their KV heads
 * (bottom row) plus an assignment grid (rows = Q heads, cols = KV heads) on the back plane.
 */
export function buildHeadMapping(theme: Theme, ctx: VisualBuildContext, kvHeads: number, accent: string, windowFrac = 0): VisualHandle {
  const kit = createKit(theme, ctx, 'head-mapping');
  const H = Math.max(1, Math.min(ctx.config.model.nHeads || 16, 32));
  const G = Math.max(1, Math.min(kvHeads, H));
  const qx = (h: number) => -5.4 + (10.8 * (h + 0.5)) / H;
  const kx = (g: number) => -5.4 + (10.8 * (g + 0.5)) / G;
  const q = instanced(kit, kit.bag.add(new CylinderGeometry(0.1, 0.12, 1.2, 6)), crystalMat(kit, { color: theme.accent.cyan, intensity: 1.8, opacity: 0.7, base: -0.6, height: 1.2 }), H, 'q-heads');
  for (let h = 0; h < H; h++) setTRS(q, h, qx(h), 3.0, 0, 0, 0, 0, Math.min(1.6, 20 / H), 1, Math.min(1.6, 20 / H));
  commit(q);
  const kvS = Math.min(2.2, 0.6 + 6 / G);
  const kv = instanced(kit, kit.bag.add(new OctahedronGeometry(0.28, 0)), crystalMat(kit, { color: accent, intensity: 2, opacity: 0.8, base: -0.28, height: 0.56, glowAttr: true }), G, 'kv-heads');
  for (let g = 0; g < G; g++) setTRS(kv, g, kx(g), -1.2, 0, 0, 0, 0, kvS, kvS * 1.3, kvS);
  commit(kv);
  const kvGlow = instanceFloat(kv, 'aGlow', 0);
  kit.root.add(q, kv);
  const curves = [];
  for (let h = 0; h < H; h++) {
    const g = Math.floor((h * G) / H);
    curves.push(arcCurve(new Vector3(qx(h), 2.4, 0), new Vector3(kx(g), -0.8, 0), 0.0, new Vector3(0, 0, 1)));
  }
  kit.root.add(beamBundle(kit, curves, { radius: 0.025, tubular: 24, radial: 4 }, { color: theme.accent.cyan, intensity: 2.4, dash: 2, speed: 0.7, useFlow: true }));
  // Assignment grid.
  const cell = Math.min(4.2 / H, 10 / G, 0.4);
  const grid = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), crystalMat(kit, { body: 0.8, opacity: 0.6, glowAttr: true, glowGain: 2 }), H * G, 'assign-grid');
  for (let h = 0; h < H; h++)
    for (let g = 0; g < G; g++) {
      const on = Math.floor((h * G) / H) === g;
      const i = h * G + g;
      setTRS(grid, i, (g - (G - 1) / 2) * cell, -3.0 - (h - (H - 1) / 2) * cell * 0.5, -1.5 - h * 0.0, 0, 0, 0, cell * 0.85, cell * 0.42, on ? 0.3 : 0.06);
      setColor(grid, i, on ? accent : theme.accent.cobalt, on ? 2 : 0.4);
    }
  commit(grid, true);
  kit.root.add(grid);
  // SWA: sliding-window band matrix to the right.
  let band: ReturnType<typeof instanced> | null = null;
  let bandGlow: ReturnType<typeof instanceFloat> | null = null;
  const L = 14;
  const w = Math.max(1, Math.round(L * windowFrac));
  const cellsIdx: [number, number][] = [];
  if (windowFrac > 0) {
    for (let i = 0; i < L; i++) for (let j = 0; j <= i; j++) cellsIdx.push([i, j]);
    band = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), crystalMat(kit, { body: 0.8, opacity: 0.6, glowAttr: true, glowGain: 2.5 }), cellsIdx.length, 'window-band');
    const c = 2.2 / L;
    cellsIdx.forEach(([i, j], k) => {
      const inWin = i - j < w;
      setTRS(band!, k, 3.0 + (j + 0.5) * c, -1.9 - (i + 0.5) * c * 0.9, 0.6, 0, 0, 0, c * 0.85, c * 0.8, inWin ? 0.25 : 0.04);
      setColor(band!, k, inWin ? theme.accent.teal : theme.accent.cobalt, inWin ? 1.8 : 0.35);
    });
    commit(band, true);
    bandGlow = instanceFloat(band, 'aGlow', 0);
    kit.root.add(band);
  }
  const kvArr = kvGlow.array as Float32Array;
  let last = -1;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      for (let g = 0; g < G; g++) kvArr[g] = 0.3 + 0.5 * a.activity * (0.5 + 0.5 * Math.sin(a.t * 3 + g));
      kvGlow.needsUpdate = true;
      if (bandGlow) {
        const row = Math.floor(a.t * 2) % L;
        if (row !== last) {
          last = row;
          const arr = bandGlow.array as Float32Array;
          cellsIdx.forEach(([i, j], k) => (arr[k] = i === row && i - j < w ? 1 : 0));
          bandGlow.needsUpdate = true;
        }
      }
    },
  });
}

function matrixBox(kit: Kit, w: number, h: number, d: number, color: string, x: number, y: number): Mesh {
  const geo = kit.bag.add(new BoxGeometry(w, h, d));
  const m = new Mesh(geo, crystalMat(kit, { color, intensity: 1.4, body: 0.5, rim: 1.8, opacity: 0.35, base: -h / 2, height: h }));
  m.position.set(x, y, 0);
  const edges = new LineSegments(kit.bag.add(new EdgesGeometry(geo)), lineMat(kit, color, 2.2));
  m.add(edges);
  kit.root.add(m);
  return m;
}

/** MLA micro: x → W_DKV (tall-skinny) → latent c_KV (d_c, cached) → W_UK / W_UV → per-head K, V; decoupled RoPE key path. */
export function buildMlaMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'mla-micro');
  const rank = num(params, 'kvLoraRank', 512, 8, 8192);
  const d = Math.max(256, ctx.config.model.dModel || 4096);
  const latentH = Math.min(4.2, Math.max(0.5, 4.2 * Math.sqrt(rank / d)));
  matrixBox(kit, 0.32, 4.2, 0.32, theme.accent.cyan, -5.4, 0); // x
  matrixBox(kit, Math.max(0.3, 1.6 * Math.sqrt(rank / d)), 4.2, 1.0, theme.accent.cyan, -3.7, 0); // W_DKV
  const latent = matrixBox(kit, 0.42, latentH, 0.42, theme.accent.ultraviolet, -1.7, 0); // c_KV
  const cache = new LineSegments(kit.bag.add(new EdgesGeometry(kit.bag.add(new BoxGeometry(0.8, latentH + 0.4, 0.8)))), lineMat(kit, theme.accent.gold, 2.6));
  cache.position.set(-1.7, 0, 0);
  kit.root.add(cache);
  const core = new Mesh(kit.bag.add(new BoxGeometry(0.2, latentH * 0.95, 0.2)), glowMat(kit, theme.accent.ultraviolet, 3));
  latent.add(core);
  matrixBox(kit, 1.5, latentH, 0.8, theme.accent.magenta, 0.6, 1.6); // W_UK
  matrixBox(kit, 1.5, latentH, 0.8, theme.accent.violet, 0.6, -1.6); // W_UV
  const H = Math.max(1, Math.min(ctx.config.model.nHeads || 16, 16));
  const heads = instanced(kit, kit.bag.add(new BoxGeometry(0.16, 1.1, 0.16)), crystalMat(kit, { body: 0.7, opacity: 0.7, base: -0.55, height: 1.1 }), H * 2, 'kv-heads');
  for (let h = 0; h < H; h++) {
    const x = 2.6 + (3 * (h + 0.5)) / H;
    setTRS(heads, h, x, 1.6, 0);
    setColor(heads, h, theme.accent.magenta, 1.8);
    setTRS(heads, H + h, x, -1.6, 0);
    setColor(heads, H + h, theme.accent.violet, 1.8);
  }
  commit(heads, true);
  kit.root.add(heads);
  const P = (x: number, y: number, z = 0) => new Vector3(x, y, z);
  kit.root.add(
    beamBundle(
      kit,
      [lineCurve(P(-5.2, 0), P(-3.9, 0)), lineCurve(P(-3.4, 0), P(-1.9, 0)), arcCurve(P(-1.5, 0.2), P(-0.15, 1.6), 0.5), arcCurve(P(-1.5, -0.2), P(-0.15, -1.6), -0.5), lineCurve(P(1.35, 1.6), P(2.55, 1.6)), lineCurve(P(1.35, -1.6), P(2.55, -1.6))],
      { radius: 0.045, tubular: 24 },
      { color: theme.accent.ultraviolet, intensity: 2.4, dash: 2, speed: 0.6, useFlow: true },
    ),
  );
  // Decoupled RoPE key path (pink phase ring around the bypass).
  kit.root.add(beamBundle(kit, [arcCurve(P(-5.2, -2.2), P(4.2, 3.1), 2.2, new Vector3(0, -1, 0.4))], { radius: 0.03, tubular: 64 }, { color: theme.accent.rose, intensity: 2, dash: 4, speed: 0.5, useFlow: true }));
  const ropeRing = new Mesh(kit.bag.add(new TorusGeometry(0.35, 0.04, 6, kit.seg(48, 24))), phaseRingMat(kit, { freq: 2, cycles: 1, speed: 1 }));
  ropeRing.position.set(-0.4, -3.6, 0.5);
  kit.root.add(ropeRing);
  return finishKit(kit, {
    radius: 6,
    update(a) {
      core.scale.y = 0.85 + 0.15 * Math.sin(a.t * 4);
      ropeRing.rotation.y = a.t;
    },
  });
}

export const kvAccent = (theme: Theme, kind: 'mha' | 'gqa' | 'mqa' | 'swa'): string =>
  kind === 'mha' ? theme.accent.magenta : kind === 'mqa' ? theme.accent.gold : kind === 'swa' ? theme.accent.teal : theme.accent.emerald;

