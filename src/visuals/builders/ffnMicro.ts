import { BoxGeometry, CylinderGeometry, Mesh, OctahedronGeometry, Vector3, type InstancedMesh } from 'three';
import type { Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glowMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setColor, setTRS } from '../lib/instancing';
import { FnCurve, lineCurve } from '../lib/geo';
import { beamBundle } from '../lib/beams';
import { num } from '../lib/params';
import { hash01, pickK } from '../lib/rng';

type Act = 'silu' | 'gelu' | 'relu';
const ACT: Record<Act, (x: number) => number> = {
  silu: (x) => x / (1 + Math.exp(-x)),
  gelu: (x) => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x))),
  relu: (x) => Math.max(0, x),
};

interface BarRow {
  mesh: InstancedMesh;
  n: number;
  x0: number;
  dx: number;
  y: number;
  z: number;
}

function barRow(kit: Kit, n: number, width: number, y: number, z: number, color: string, name: string): BarRow {
  const geo = kit.bag.add(new BoxGeometry(1, 1, 1));
  const mesh = instanced(kit, geo, crystalMat(kit, { color, intensity: 1.8, body: 0.7, opacity: 0.7, base: -0.5, height: 1 }), n, name);
  kit.root.add(mesh);
  const dx = width / n;
  return { mesh, n, x0: -width / 2 + dx / 2, dx, y, z };
}

function setBars(r: BarRow, vals: Float32Array, scale: number, dim: (v: number) => boolean = () => false): void {
  for (let i = 0; i < r.n; i++) {
    const v = vals[i] * scale;
    const h = Math.max(0.04, Math.abs(v));
    setTRS(r.mesh, i, r.x0 + i * r.dx, r.y + (v >= 0 ? h / 2 : -h / 2), r.z, 0, 0, 0, r.dx * 0.7, dim(vals[i]) ? 0.04 : h, 0.25);
  }
  r.mesh.instanceMatrix.needsUpdate = true;
}

/**
 * Gated FFN micro (SwiGLU / GeGLU) or ReLU MLP: x → Up (and Gate) → act(Gate) ⊙ Up → Down, with the
 * activation curve plotted at the side and values re-sampled every step.
 */
export function buildFfnMicro(_params: Params, theme: Theme, ctx: VisualBuildContext, act: Act): VisualHandle {
  const kit = createKit(theme, ctx, `${act}-micro`);
  const gated = act !== 'relu';
  const D = 10, F = 16;
  const gateColor = act === 'silu' ? theme.accent.magenta : act === 'gelu' ? theme.accent.amber : theme.accent.gold;
  const xRow = barRow(kit, D, 6, -4.2, 0, theme.accent.cyan, 'x');
  const upRow = barRow(kit, F, 9, -1.6, gated ? 0.6 : 0, theme.accent.cyan, 'up');
  const gateRow = gated ? barRow(kit, F, 9, -1.6, -0.6, gateColor, 'gate') : null;
  const prodRow = barRow(kit, F, 9, 1.2, 0, theme.accent.gold, 'product');
  const downRow = barRow(kit, D, 6, 3.8, 0, theme.accent.violet, 'down');
  const xv = new Float32Array(D), uv = new Float32Array(F), gv = new Float32Array(F), pv = new Float32Array(F), dv = new Float32Array(D);
  const f = ACT[act];
  const resample = (seed: number) => {
    for (let i = 0; i < D; i++) xv[i] = (hash01(seed, i) - 0.5) * 2;
    for (let i = 0; i < F; i++) {
      uv[i] = (hash01(seed + 7, i) - 0.5) * 2.4;
      gv[i] = (hash01(seed + 13, i) - 0.5) * 4;
      pv[i] = gated ? uv[i] * f(gv[i]) : f(uv[i]);
    }
    for (let i = 0; i < D; i++) {
      let s = 0;
      for (let j = 0; j < F; j++) s += pv[j] * (hash01(i, j) - 0.5);
      dv[i] = s * 0.6;
    }
    setBars(xRow, xv, 0.9);
    setBars(upRow, uv, 0.7, gated ? undefined : (v) => v < 0);
    if (gateRow) setBars(gateRow, gv, 0.35);
    setBars(prodRow, pv, 0.7);
    setBars(downRow, dv, 0.9);
  };
  resample(0);
  // Elementwise ⊙ connectors: up[i], gate[i] → product[i].
  const curves = [];
  for (let i = 0; i < F; i++) {
    const x = upRow.x0 + i * upRow.dx;
    curves.push(lineCurve(new Vector3(x, -0.8, upRow.z), new Vector3(x, 0.9, 0)));
    if (gateRow) curves.push(lineCurve(new Vector3(x, -0.8, gateRow.z), new Vector3(x, 0.9, 0)));
  }
  kit.root.add(beamBundle(kit, curves, { radius: 0.018, tubular: 4, radial: 4 }, { color: gateColor, intensity: 2.2, dash: 2, speed: 0.8, useFlow: true }));
  // Activation plot at the side.
  const plot = new FnCurve((t, out) => {
    const x = -4 + 8 * t;
    return out.set(4.9 + x * 0.17, 0.2 + f(x) * 0.3, 0);
  });
  kit.root.add(beamBundle(kit, [plot], { radius: 0.035, tubular: 64 }, { color: gateColor, intensity: 2.8, dash: 3, speed: 0.4 }));
  const axis = new Mesh(kit.bag.add(new CylinderGeometry(0.01, 0.01, 1.5, 4)), glowMat(kit, theme.accent.ice, 1.2));
  axis.rotation.z = Math.PI / 2;
  axis.position.set(4.9, 0.2, 0);
  kit.root.add(axis);
  const dot = new Mesh(kit.bag.add(new OctahedronGeometry(0.09, 0)), glowMat(kit, theme.accent.ice, 3.2));
  kit.root.add(dot);
  let last = -1;
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 3) : a.stepIndex;
      if (s !== last) {
        last = s;
        resample(s + 1);
      }
      const x = -4 + 8 * ((a.t * 0.2) % 1);
      dot.position.set(4.9 + x * 0.17, 0.2 + f(x) * 0.3, 0);
    },
  });
}

/** MoE micro: token × expert routing matrix (top-k cells per token lit), expert load bars and the capacity line. */
export function buildMoeMicro(params: Params, theme: Theme, ctx: VisualBuildContext): VisualHandle {
  const kit = createKit(theme, ctx, 'moe-micro');
  const E = Math.max(2, Math.min(Math.round(num(params, 'numExperts', 64, 1, 4096)), 24));
  const K = Math.max(1, Math.min(Math.round(num(params, 'topK', 8, 1, 64)), E));
  const cap = num(params, 'capacityFactor', 1.25, 0.1, 8);
  const T = 12;
  const cw = 8.4 / E, ch = 0.36;
  const cells = instanced(kit, kit.bag.add(new BoxGeometry(1, 1, 1)), crystalMat(kit, { body: 0.6, opacity: 0.55, glowAttr: true, glowGain: 3 }), T * E, 'routing-matrix');
  const x0 = -4.2 + cw / 2, yTop = 1.6;
  for (let t = 0; t < T; t++)
    for (let e = 0; e < E; e++) {
      setTRS(cells, t * E + e, x0 + e * cw, yTop - t * ch, 0, 0, 0, 0, cw * 0.85, ch * 0.8, 0.08);
      setColor(cells, t * E + e, theme.accent.violet, 0.5);
    }
  commit(cells, true);
  const glow = instanceFloat(cells, 'aGlow', 0);
  kit.root.add(cells);
  const toks = instanced(kit, kit.bag.add(new BoxGeometry(0.28, 0.28, 0.28)), crystalMat(kit, { color: theme.slot.embedding, intensity: 1.8, opacity: 0.8 }), T, 'tokens');
  for (let t = 0; t < T; t++) setTRS(toks, t, -4.9, yTop - t * ch, 0, 0.4, 0.4, 0);
  commit(toks);
  kit.root.add(toks);
  const loadGeo = kit.bag.add(new BoxGeometry(1, 1, 1));
  loadGeo.translate(0, 0.5, 0);
  const load = instanced(kit, loadGeo, crystalMat(kit, { color: theme.accent.magenta, intensity: 1.8, opacity: 0.7, base: 0, height: 1 }), E, 'expert-load');
  kit.root.add(load);
  const capY = 2.2 + (cap * (T * K)) / E * 0.22;
  const capLine = new Mesh(kit.bag.add(new BoxGeometry(8.6, 0.03, 0.03)), glowMat(kit, theme.accent.gold, 3));
  capLine.position.set(0, Math.min(5.6, capY), 0);
  kit.root.add(capLine);
  const garr = glow.array as Float32Array;
  const counts = new Float32Array(E);
  const scratch = new Int32Array(E), picked = new Int32Array(K);
  let last = -1;
  const route = (seed: number) => {
    garr.fill(0);
    counts.fill(0);
    for (let t = 0; t < T; t++) {
      const n = pickK(E, K, seed * 131 + t, scratch, picked);
      for (let i = 0; i < n; i++) {
        garr[t * E + picked[i]] = 1;
        counts[picked[i]]++;
      }
    }
    glow.needsUpdate = true;
    for (let e = 0; e < E; e++) setTRS(load, e, x0 + e * cw, 2.2, 0, 0, 0, 0, cw * 0.7, Math.max(0.03, counts[e] * 0.22), 0.3);
    commit(load);
  };
  route(1);
  return finishKit(kit, {
    radius: 6,
    update(a) {
      const s = a.stepIndex < 0 ? Math.floor(a.t / 2) : a.stepIndex * 3 + (a.phase === 'forward' ? Math.min(2, Math.floor(a.phaseT * 3)) : 0);
      if (s !== last) {
        last = s;
        route(s + 2);
      }
    },
  });
}

