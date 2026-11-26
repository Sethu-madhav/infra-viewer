import { BoxGeometry, TorusGeometry, Vector3, type Curve, type InstancedMesh, type Material } from 'three';
import type { AcceleratorSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { crystalMat, glowMat, iridescentMat, metalMat } from '../lib/materials';
import { commit, instanced, instanceFloat, setTRS } from '../lib/instancing';
import { polyCurve } from '../lib/geo';
import { beamBundle } from '../lib/beams';
import { familyStyle, type FamilyStyle } from '../lib/hardware';
import { num } from '../lib/params';

/** [x, y, z, sx, sy, sz] in node-local space (node base at y = 0). */
type Box = [number, number, number, number, number, number];
/** [x, y, z, rx, ry, rz, scale]. */
type Ring = [number, number, number, number, number, number, number];

interface Recipe {
  chassis: Box[];
  trim: Box[];
  blades: Box[];
  leds: Box[];
  hbm: Box[];
  bus: Box[];
  chiplets: Box[];
  rings: Ring[];
  pipes: Vector3[][];
}

const empty = (): Recipe => ({ chassis: [], trim: [], blades: [], leds: [], hbm: [], bus: [], chiplets: [], rings: [], pipes: [] });
const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function hgx(n: number, hbmH: number, cooling: boolean): Recipe {
  const r = empty();
  r.chassis.push([0, 0.5, 0, 4.8, 1.0, 4.0]);
  r.trim.push([0, 1.02, 2.0, 4.85, 0.05, 0.05], [0, 1.02, -2.0, 4.85, 0.05, 0.05], [2.42, 0.5, 2.0, 0.05, 1.0, 0.05], [-2.42, 0.5, 2.0, 0.05, 1.0, 0.05]);
  const sp = 4.2 / n;
  for (let i = 0; i < n; i++) {
    const x = -2.1 + sp * (i + 0.5);
    r.blades.push([x, 1.6, 0.2, sp * 0.68, 1.2, 2.8]);
    r.leds.push([x, 1.6, 1.62, sp * 0.72, 1.05, 0.04]);
    r.hbm.push([x, 2.2 + hbmH / 2, 0.2, sp * 0.45, hbmH, 0.9]);
  }
  r.bus.push([0, 1.6, -1.45, 4.3, 0.1, 0.1], [0, 2.05, -1.45, 4.3, 0.06, 0.06]);
  for (let s = 0; s < 4; s++) r.bus.push([-1.5 + s, 1.6, -1.45, 0.3, 0.3, 0.3]);
  if (cooling) {
    r.pipes.push([V(-2.35, 1.1, 1.85), V(2.35, 1.1, 1.85), V(2.35, 1.1, -1.85), V(-2.35, 1.1, -1.85)]);
    for (let i = 0; i < n; i += 2) {
      const x = -2.1 + sp * (i + 0.5);
      r.pipes.push([V(x, 1.1, 1.85), V(x, 2.15, 1.5), V(x, 2.15, -1.1), V(x, 1.1, -1.85)]);
    }
  }
  return r;
}

function rack(n: number, hbmH: number, cooling: boolean): Recipe {
  const r = empty();
  r.chassis.push([0, 0.1, 0, 3.2, 0.2, 2.1], [0, 6.75, 0, 3.2, 0.2, 2.1]);
  for (const x of [-1.55, 1.55]) for (const z of [-1.0, 1.0]) r.trim.push([x, 3.4, z, 0.07, 6.6, 0.07]);
  const trays = Math.ceil(n / 4);
  const switches = Math.max(1, Math.round(trays / 2));
  const slots = trays + switches;
  const h = 6.3 / slots;
  let gpu = 0;
  for (let s = 0; s < slots; s++) {
    const y = 0.35 + h * (s + 0.5);
    const mid = s >= Math.floor((slots - switches) / 2) && s < Math.floor((slots - switches) / 2) + switches;
    if (mid) {
      r.bus.push([0, y, 0, 2.8, h * 0.55, 1.6]);
      continue;
    }
    for (let j = 0; j < 4 && gpu < n; j++, gpu++) {
      const x = -1.05 + 0.7 * j;
      r.blades.push([x, y, 0, 0.6, h * 0.62, 1.7]);
      r.leds.push([x, y, 0.87, 0.6, h * 0.4, 0.03]);
      r.hbm.push([x, y + h * 0.31 + (hbmH * 0.2) / 2, -0.35, 0.16, hbmH * 0.2, 0.4]);
    }
  }
  // NVLink spine at the back.
  r.bus.push([0, 3.4, -1.0, 0.2, 6.3, 0.12], [-0.55, 3.4, -1.0, 0.06, 6.3, 0.06], [0.55, 3.4, -1.0, 0.06, 6.3, 0.06]);
  if (cooling) for (const x of [-1.45, 1.45]) r.pipes.push([V(x, 0.3, 0.95), V(x, 6.5, 0.95), V(x, 6.5, -0.85), V(x, 0.3, -0.85)]);
  return r;
}

function oam(n: number, hbmH: number): Recipe {
  const r = empty();
  r.chassis.push([0, 0.4, 0, 4.8, 0.8, 4.0]);
  r.trim.push([0, 0.82, 2.0, 4.85, 0.05, 0.05], [0, 0.82, -2.0, 4.85, 0.05, 0.05]);
  const cols = Math.ceil(n / 2);
  const sx = 4.4 / cols;
  for (let i = 0; i < n; i++) {
    const x = -2.2 + sx * ((i % cols) + 0.5);
    const z = i < cols ? 0.95 : -0.95;
    r.blades.push([x, 0.86, z, sx * 0.82, 0.1, 1.6]);
    for (let c = 0; c < 8; c++) r.chiplets.push([x - 0.14 + 0.28 * (c % 2), 0.95, z - 0.45 + 0.3 * Math.floor(c / 2), 0.22, 0.07, 0.24]);
    for (let k = 0; k < 4; k++) {
      r.hbm.push([x - sx * 0.33, 0.92 + hbmH / 2, z - 0.55 + 0.37 * k, 0.12, hbmH, 0.2]);
      r.hbm.push([x + sx * 0.33, 0.92 + hbmH / 2, z - 0.55 + 0.37 * k, 0.12, hbmH, 0.2]);
    }
  }
  r.bus.push([0, 0.9, 0, 4.4, 0.06, 0.06], [0, 0.9, 1.85, 4.4, 0.06, 0.06], [0, 0.9, -1.85, 4.4, 0.06, 0.06]);
  return r;
}

function tpu(n: number, hbmGB: number, cooling: boolean): Recipe {
  const r = empty();
  r.chassis.push([0, 0.15, 0, 4.4, 0.3, 4.4]);
  const s = 0.85 + Math.min(0.35, hbmGB / 400);
  const side = Math.ceil(Math.sqrt(n));
  const step = 3.2 / side;
  const pos: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = -1.6 + step * ((i % side) + 0.5), z = -1.6 + step * (Math.floor(i / side) + 0.5);
    pos.push([x, z]);
    const sz = Math.min(s, step * 0.7);
    r.blades.push([x, 0.3 + sz / 2, z, sz, sz, sz]);
    r.leds.push([x, 0.32 + sz, z, sz * 0.7, 0.04, sz * 0.7]);
  }
  // ICI links between neighbours (rings in the link plane).
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const dx = pos[j][0] - pos[i][0], dz = pos[j][1] - pos[i][1];
      if (Math.abs(Math.hypot(dx, dz) - step) > 1e-3) continue;
      r.rings.push([(pos[i][0] + pos[j][0]) / 2, 0.75, (pos[i][1] + pos[j][1]) / 2, 0, Math.abs(dx) > 0 ? Math.PI / 2 : 0, 0, step * 0.3]);
    }
  r.rings.push([0, 1.75, 0, Math.PI / 2, 0, 0, 1.8]);
  if (cooling) r.pipes.push([V(-2.1, 0.35, 2.1), V(2.1, 0.35, 2.1), V(2.1, 0.35, -2.1), V(-2.1, 0.35, -2.1)]);
  return r;
}

function boxes(kit: Kit, list: Box[], nodes: readonly (readonly number[])[], mat: Material, name: string): InstancedMesh | null {
  if (list.length === 0) return null;
  const geo = kit.bag.add(new BoxGeometry(1, 1, 1));
  const m = instanced(kit, geo, mat, list.length * nodes.length, name);
  let i = 0;
  for (const p of nodes) for (const b of list) setTRS(m, i++, p[0] + b[0], p[1] + b[1], p[2] + b[2], 0, 0, 0, b[3], b[4], b[5]);
  commit(m);
  kit.root.add(m);
  return m;
}

/** Cluster view: every visible node as a family-specific chassis with instanced GPU blades, HBM stacks and NVLink bus. */
export function buildCluster(params: Params, theme: Theme, ctx: VisualBuildContext, spec: AcceleratorSpec): VisualHandle {
  const kit = createKit(theme, ctx, `cluster-${spec.id}`);
  const gpuCount = Math.round(num(params, 'gpuCount', ctx.sim?.context.cluster.gpuCount ?? 64, 1, 1e7));
  const L = clusterLayout(gpuCount, spec.devicesPerNode, kit.low ? 16 : 32);
  const st: FamilyStyle = familyStyle(spec, theme);
  const hbmH = 0.15 + Math.min(1, spec.hbmGB / 300) * 0.55;
  const tdp = Math.max(100, spec.tdpWatts || 700);
  const tdpGlow = 0.6 + Math.min(2, tdp / 700);
  const dpn = L.devicesPerNode;
  const recipe = st.form === 'rack' ? rack(dpn, hbmH, st.cooling) : st.form === 'oam' ? oam(dpn, hbmH) : st.form === 'tpu' ? tpu(dpn, spec.hbmGB, st.cooling) : hgx(dpn, hbmH, st.cooling);
  const nodes = L.nodePositions;
  boxes(kit, recipe.chassis, nodes, metalMat(kit, st.chassis, { emissive: st.trim, emissiveIntensity: 0.05 }), 'chassis');
  boxes(kit, recipe.trim, nodes, glowMat(kit, st.trim, 2.2), 'trim');
  boxes(kit, recipe.blades, nodes, st.form === 'tpu' ? iridescentMat(kit, st.blade, { emissive: st.glow, emissiveIntensity: 0.25 * tdpGlow, metalness: 0.4 }) : metalMat(kit, st.blade, { emissive: st.glow, emissiveIntensity: 0.18 * tdpGlow }), 'gpu-blades');
  const leds = boxes(kit, recipe.leds, nodes, crystalMat(kit, { color: st.glow, intensity: 0.9 + 0.6 * tdpGlow, body: 1, rim: 1, opacity: 0.95, glowAttr: true, glowGain: 1.5, depthWrite: true }), 'blade-leds');
  boxes(kit, recipe.hbm, nodes, crystalMat(kit, { color: st.form === 'oam' ? theme.accent.amber : theme.accent.violet, intensity: 1.5, body: 0.8, opacity: 0.85, base: -0.5, height: 1, depthWrite: true }), 'hbm-stacks');
  boxes(kit, recipe.bus, nodes, crystalMat(kit, { color: st.form === 'oam' ? theme.accent.coral : theme.accent.ice, intensity: 2.2, body: 1, rim: 1.5, opacity: 0.9, pulse: 1.4, depthWrite: true }), 'nvlink-bus');
  boxes(kit, recipe.chiplets, nodes, glowMat(kit, st.glow, 1.4 + 0.5 * tdpGlow), 'chiplets');
  if (recipe.rings.length) {
    const tg = kit.bag.add(new TorusGeometry(1, 0.06, 6, kit.seg(32, 16)));
    const rings = instanced(kit, tg, glowMat(kit, theme.accent.teal, 2.6), recipe.rings.length * nodes.length, 'ici-rings');
    let i = 0;
    for (const p of nodes) for (const r of recipe.rings) setTRS(rings, i++, p[0] + r[0], p[1] + r[1], p[2] + r[2], r[3], r[4], r[5], r[6]);
    commit(rings);
    kit.root.add(rings);
  }
  if (recipe.pipes.length) {
    const curves: Curve<Vector3>[] = [];
    for (const p of nodes) for (const pts of recipe.pipes) curves.push(polyCurve(pts.map((v) => v.clone().add(V(p[0], p[1], p[2])))));
    kit.root.add(beamBundle(kit, curves, { radius: 0.06, tubular: 32, radial: 6 }, { color: '#9fe8ff', intensity: 1.8, base: 0.5, dash: 6, speed: 0.5 }));
  }
  const glow = leds ? instanceFloat(leds, 'aGlow', 0) : null;
  const perNode = recipe.leds.length;
  const half = ((L.cols - 1) / 2) * L.spacing || 1;
  return finishKit(kit, {
    radius: Math.max(4, Math.hypot(L.cols, L.rows) * L.spacing * 0.5 + 3),
    halo: false,
    update(a) {
      if (!glow) return;
      const arr = glow.array as Float32Array;
      const sync = a.phase === 'sync';
      for (let n = 0; n < nodes.length; n++) {
        const x = nodes[n][0] / half;
        const wave = sync ? 0.6 + 0.4 * Math.sin(a.t * 8) : 0.5 + 0.5 * Math.sin(a.t * 3 - x * 2 * a.dir);
        const v = wave * a.activity;
        for (let k = 0; k < perNode; k++) arr[n * perNode + k] = v;
      }
      glow.needsUpdate = true;
    },
  });
}
