import { CatmullRomCurve3, Color, Mesh, TorusGeometry, Vector3, type Curve, type InstancedMesh, type Material } from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { AcceleratorSpec, Params, Theme, VisualBuildContext, VisualHandle } from '@/core/types';
import { clusterLayout } from '@/core/layout';
import { CLAY } from '../theme';
import { createKit, finishKit, type Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { commit, instanced, setTRS } from '../lib/instancing';
import { tubeBundle } from '../lib/beams';
import { clusterPP, clusterStages, familyStyle, HBM_CLAY, stagePalette, type FamilyStyle } from '../lib/hardware';
import { num } from '../lib/params';

/** [x, y, z, sx, sy, sz] in node-local space (node base at y = 0). */
type Box = [number, number, number, number, number, number];
/** [x, y, z, rx, ry, rz, scale]. */
type Ring = [number, number, number, number, number, number, number];

interface Recipe {
  /** Tray or rack frame (family chassis clay). */
  tray: Box[];
  /** Navy GPU packages under the dies. */
  packages: Box[];
  /** One per GPU, in the family colour; these lift when the node is busy. */
  dies: Box[];
  hbm: Box[];
  /** Scale-up fabric inside the node: NVSwitch chips, switch trays, IF rails, ICI bridges. */
  bus: Box[];
  chiplets: Box[];
  rings: Ring[];
  pipes: Vector3[][];
}

const empty = (): Recipe => ({ tray: [], packages: [], dies: [], hbm: [], bus: [], chiplets: [], rings: [], pipes: [] });
const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** HGX baseboard: GPUs in two rows on a tray, each a navy package with its die and two HBM banks. */
function hgx(n: number, hbmH: number, cooling: boolean): Recipe {
  const r = empty();
  r.tray.push([0, 0.3, 0, 5.0, 0.6, 4.2]);
  const rows = n > 1 ? 2 : 1;
  const cols = Math.ceil(n / rows);
  const px = 4.4 / cols;
  const hh = Math.min(0.6, hbmH);
  for (let i = 0; i < n; i++) {
    const c = i % cols;
    const x = -2.2 + px * (c + 0.5);
    const z = rows === 1 ? 0 : i < cols ? 0.95 : -0.95;
    r.packages.push([x, 0.72, z, px * 0.86, 0.24, 1.5]);
    r.dies.push([x, 1.09, z, px * 0.46, 0.5, 0.78]);
    for (const s of [-1, 1]) r.hbm.push([x + s * px * 0.34, 0.84 + hh / 2, z, px * 0.13, hh, 1.0]);
  }
  if (rows === 2) for (let s = 0; s < 4; s++) r.bus.push([-1.65 + s * 1.1, 0.74, 0, 0.6, 0.28, 0.34]);
  if (cooling) {
    r.pipes.push([V(-2.4, 0.72, 1.95), V(2.4, 0.72, 1.95), V(2.4, 0.72, -1.95), V(-2.4, 0.72, -1.95), V(-2.4, 0.72, 1.95)]);
    for (let c = 0; c < cols; c += 2) {
      const x = -2.2 + px * (c + 0.5);
      r.pipes.push([V(x, 0.72, 1.95), V(x, 1.5, 1.3), V(x, 1.5, -1.3), V(x, 0.72, -1.95)]);
    }
  }
  return r;
}

/** NVL72-style rack: a frame with compute trays (four dies each) and the NVSwitch trays mid-rack. */
function rack(n: number, hbmH: number, cooling: boolean): Recipe {
  const r = empty();
  r.tray.push([0, 0.15, 0, 3.4, 0.3, 2.4], [0, 6.85, 0, 3.4, 0.3, 2.4], [0, 3.5, -1.0, 3.2, 6.4, 0.3]);
  for (const x of [-1.55, 1.55]) r.tray.push([x, 3.5, 0.95, 0.26, 6.4, 0.26]);
  const trays = Math.ceil(n / 4);
  const switches = Math.max(1, Math.round(trays / 2));
  const slots = trays + switches;
  const h = 6.4 / slots;
  const first = Math.floor((slots - switches) / 2);
  let gpu = 0;
  for (let s = 0; s < slots; s++) {
    const y = 0.3 + h * (s + 0.5);
    if (s >= first && s < first + switches) {
      r.bus.push([0, y, 0.1, 2.7, h * 0.62, 1.6]);
      continue;
    }
    for (let j = 0; j < 4 && gpu < n; j++, gpu++) {
      const x = -1.05 + 0.7 * j;
      r.dies.push([x, y, 0.1, 0.58, h * 0.66, 1.6]);
      r.hbm.push([x, y, -0.78, 0.4, h * (0.3 + 0.4 * Math.min(1, hbmH / 0.7)), 0.24]);
    }
  }
  if (cooling) for (const x of [-1.8, 1.8]) r.pipes.push([V(x, 0.4, 1.0), V(x, 6.6, 1.0), V(x, 6.6, -0.9), V(x, 0.4, -0.9)]);
  return r;
}

/** AMD OAM tray: square modules in two rows, eight chiplets and eight HBM stacks each, IF rails between. */
function oam(n: number, hbmH: number, cooling: boolean): Recipe {
  const r = empty();
  r.tray.push([0, 0.25, 0, 5.0, 0.5, 4.2]);
  const rows = n > 1 ? 2 : 1;
  const cols = Math.ceil(n / rows);
  const sx = 4.4 / cols;
  const hh = Math.min(0.5, hbmH * 0.8);
  for (let i = 0; i < n; i++) {
    const x = -2.2 + sx * ((i % cols) + 0.5);
    const z = rows === 1 ? 0 : i < cols ? 0.95 : -0.95;
    r.dies.push([x, 0.62, z, sx * 0.84, 0.24, 1.6]);
    for (let c = 0; c < 8; c++) r.chiplets.push([x - 0.13 + 0.26 * (c % 2), 0.79, z - 0.45 + 0.3 * Math.floor(c / 2), 0.2, 0.1, 0.22]);
    for (let k = 0; k < 4; k++)
      for (const s of [-1, 1]) r.hbm.push([x + s * sx * 0.3, 0.74 + hh / 2, z - 0.55 + 0.37 * k, 0.11, hh, 0.22]);
  }
  if (rows === 2) r.bus.push([0, 0.56, 0, 4.4, 0.12, 0.14]);
  if (cooling) r.pipes.push([V(-2.4, 0.6, 1.95), V(2.4, 0.6, 1.95), V(2.4, 0.6, -1.95), V(-2.4, 0.6, -1.95), V(-2.4, 0.6, 1.95)]);
  return r;
}

/** TPU tray: chip cubes on a grid, ICI bridges between neighbours and a torus loop for the wrap-around. */
function tpu(n: number, hbmGB: number, cooling: boolean): Recipe {
  const r = empty();
  r.tray.push([0, 0.2, 0, 4.4, 0.4, 4.4]);
  const side = Math.ceil(Math.sqrt(n));
  const step = 3.2 / side;
  const sz = Math.min(0.85 + Math.min(0.35, hbmGB / 400), step * 0.7);
  const pos: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = -1.6 + step * ((i % side) + 0.5), z = -1.6 + step * (Math.floor(i / side) + 0.5);
    pos.push([x, z]);
    r.dies.push([x, 0.4 + sz / 2, z, sz, sz, sz]);
  }
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const dx = pos[j][0] - pos[i][0], dz = pos[j][1] - pos[i][1];
      if (Math.abs(Math.hypot(dx, dz) - step) > 1e-3) continue;
      const len = step - sz + 0.3;
      const mx = (pos[i][0] + pos[j][0]) / 2, mz = (pos[i][1] + pos[j][1]) / 2;
      r.bus.push(Math.abs(dx) > 0 ? [mx, 0.4 + sz * 0.35, mz, len, 0.2, 0.24] : [mx, 0.4 + sz * 0.35, mz, 0.24, 0.2, len]);
    }
  r.rings.push([0, 0.4 + sz + 0.3, 0, Math.PI / 2, 0, 0, 1.75]);
  if (cooling) r.pipes.push([V(-2.0, 0.45, 2.0), V(2.0, 0.45, 2.0), V(2.0, 0.45, -2.0), V(-2.0, 0.45, -2.0), V(-2.0, 0.45, 2.0)]);
  return r;
}

/**
 * Instanced rounded boxes: one InstancedMesh per distinct box size, so the corner radius never
 * stretches. Small parts use the cheapest rounding (thousands of them per cluster).
 */
function rboxes(kit: Kit, list: Box[], nodes: readonly (readonly number[])[], mat: Material, name: string, round = 0.28): InstancedMesh[] {
  if (list.length === 0 || nodes.length === 0) return [];
  const groups = new Map<string, Box[]>();
  for (const b of list) {
    const key = `${b[3].toFixed(3)}|${b[4].toFixed(3)}|${b[5].toFixed(3)}`;
    const g = groups.get(key);
    if (g) g.push(b);
    else groups.set(key, [b]);
  }
  const out: InstancedMesh[] = [];
  for (const g of groups.values()) {
    const [, , , w, h, d] = g[0];
    const big = Math.max(w, h, d) > 2;
    const r = Math.min(w, h, d) * round;
    const geo = kit.bag.add(new RoundedBoxGeometry(w, h, d, big && !kit.low ? 3 : 1, Math.max(0.01, r)));
    const m = instanced(kit, geo, mat, g.length * nodes.length, name);
    let i = 0;
    for (const p of nodes) for (const b of g) setTRS(m, i++, p[0] + b[0], p[1] + b[1], p[2] + b[2]);
    commit(m);
    kit.root.add(m);
    out.push(m);
  }
  return out;
}

/**
 * Cluster view as a Soft 3D diorama. A bone ground plinth carries one stepped platform per
 * pipeline stage (pale clay tinted with the stage colour, each a step higher than the last), and on
 * them every visible node from clusterLayout: a family-specific tray or rack holding instanced GPU
 * dies, HBM stacks and the scale-up fabric. Busy dies lift a little in a wave that follows the
 * training phase. Everything repeated is instanced, so even a 72-GPU rack × 32 nodes is a handful of
 * draw calls.
 */
export function buildCluster(params: Params, theme: Theme, ctx: VisualBuildContext, spec: AcceleratorSpec): VisualHandle {
  const kit = createKit(theme, ctx, `cluster-${spec.id}`);
  const gpuCount = Math.round(num(params, 'gpuCount', ctx.sim?.context.cluster.gpuCount ?? 64, 1, 1e7));
  const L = clusterLayout(gpuCount, spec.devicesPerNode, kit.low ? 16 : 32);
  const st: FamilyStyle = familyStyle(spec, theme);
  const hbmH = 0.15 + Math.min(1, spec.hbmGB / 300) * 0.55;
  const dpn = L.devicesPerNode;
  const recipe = st.form === 'rack' ? rack(dpn, hbmH, st.cooling) : st.form === 'oam' ? oam(dpn, hbmH, st.cooling) : st.form === 'tpu' ? tpu(dpn, spec.hbmGB, st.cooling) : hgx(dpn, hbmH, st.cooling);
  const stages = clusterStages(L, clusterPP(ctx));
  const nodes = L.nodePositions.map((p, i) => [p[0], p[1] + stages.nodeLift[i], p[2]] as const);

  // Ground plinth: its top is the cluster's y = 0, its base the stage floor (VIEW_ORIGIN.cluster.y below).
  const PLINTH_H = 1.2;
  const margin = 1.4;
  const gw = Math.max(1, L.cols) * L.spacing + margin * 2 - L.spacing * 0.2;
  const gd = Math.max(1, L.rows) * L.spacing + margin * 2 - L.spacing * 0.2;
  const ground = new Mesh(kit.bag.add(new RoundedBoxGeometry(gw, PLINTH_H, gd, kit.seg(4, 2), 0.55)), clayMat(kit, CLAY.bone));
  ground.position.y = -PLINTH_H / 2;
  ground.name = 'ground-plinth';
  kit.root.add(ground);

  // Stage platforms: one rounded slab per stage, each a step higher, tinted with the stage colour.
  const palette = stagePalette(theme);
  for (const p of stages.platforms) {
    const tint = stages.count > 1 ? new Color(CLAY.boneLight).lerp(new Color(palette[p.stage % palette.length]), 0.42) : CLAY.boneLight;
    const w = p.x1 - p.x0, d = p.z1 - p.z0;
    const plat = new Mesh(kit.bag.add(new RoundedBoxGeometry(w, p.top, d, kit.seg(3, 1), Math.min(0.32, p.top * 0.45))), clayMat(kit, tint, { roughness: 0.85 }));
    plat.position.set((p.x0 + p.x1) / 2, p.top / 2, (p.z0 + p.z1) / 2);
    plat.name = `stage-platform-${p.stage}`;
    kit.root.add(plat);
  }

  rboxes(kit, recipe.tray, nodes, clayMat(kit, st.chassis, { roughness: 0.7 }), 'node-trays', 0.12);
  rboxes(kit, recipe.packages, nodes, clayMat(kit, CLAY.navy), 'gpu-packages', 0.2);
  const dies = rboxes(kit, recipe.dies, nodes, clayMat(kit, st.blade, { roughness: 0.65, clearcoat: 0.2 }), 'gpu-dies', 0.22);
  const hbm = rboxes(kit, recipe.hbm, nodes, clayMat(kit, HBM_CLAY), 'hbm-stacks', 0.3);
  rboxes(kit, recipe.bus, nodes, clayMat(kit, st.trim, { roughness: 0.7 }), 'scale-up-bus', 0.3);
  const chiplets = rboxes(kit, recipe.chiplets, nodes, clayMat(kit, st.glow), 'chiplets', 0.3);
  if (recipe.rings.length) {
    const tg = kit.bag.add(new TorusGeometry(1, 0.07, kit.seg(10, 6), kit.seg(40, 20)));
    const rings = instanced(kit, tg, clayMat(kit, st.trim), recipe.rings.length * nodes.length, 'ici-rings');
    let i = 0;
    for (const p of nodes) for (const r of recipe.rings) setTRS(rings, i++, p[0] + r[0], p[1] + r[1], p[2] + r[2], r[3], r[4], r[5], r[6]);
    commit(rings);
    kit.root.add(rings);
  }
  if (recipe.pipes.length) {
    const curves: Curve<Vector3>[] = [];
    for (const p of nodes) for (const pts of recipe.pipes) curves.push(new CatmullRomCurve3(pts.map((v) => v.clone().add(V(p[0], p[1], p[2]))), false, 'catmullrom', 0.1));
    const pipes = new Mesh(tubeBundle(kit, curves, { radius: 0.075, tubular: 40, radial: 8 }), clayMat(kit, st.glow, { roughness: 0.6 }));
    pipes.name = 'cooling-loops';
    pipes.frustumCulled = false;
    kit.root.add(pipes);
  }

  // Busy dies lift (racks: slide out like drawers; OAM modules carry their chiplets and HBM along).
  // Only one matrix element per instance is rewritten each frame.
  const moving = st.form === 'oam' ? [...dies, ...chiplets, ...hbm] : dies;
  const axis = st.form === 'rack' ? 14 : 13;
  const amp = st.form === 'rack' ? 0.22 : st.form === 'tpu' ? 0.16 : 0.12;
  const perNode = moving.map((m) => m.count / Math.max(1, nodes.length));
  const baseVal = moving.map((m) => Float32Array.from({ length: m.count }, (_, i) => m.instanceMatrix.array[i * 16 + axis]));
  const half = ((L.cols - 1) / 2) * L.spacing || 1;
  const nodeX = nodes.map((p) => p[0] / half);
  return finishKit(kit, {
    radius: Math.max(4, Math.hypot(L.cols, L.rows) * L.spacing * 0.5 + 3),
    halo: false,
    update(a) {
      const sync = a.phase === 'sync';
      for (let d = 0; d < moving.length; d++) {
        const m = moving[d];
        const arr = m.instanceMatrix.array as Float32Array;
        const base = baseVal[d];
        const k = perNode[d];
        for (let n = 0; n < nodes.length; n++) {
          const wave = sync ? 0.5 + 0.5 * Math.sin(a.t * 6) : Math.max(0, Math.sin(a.t * 3 - nodeX[n] * 2 * a.dir));
          const off = amp * wave * a.activity;
          for (let j = 0; j < k; j++) {
            const i = n * k + j;
            arr[i * 16 + axis] = base[i] + off;
          }
        }
        m.instanceMatrix.needsUpdate = true;
      }
    },
  });
}
