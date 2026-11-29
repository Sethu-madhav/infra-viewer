import type { AcceleratorSpec } from '@/core/types';

/**
 * Node geometry for the cluster view as plain data (no three.js objects), so the cluster builder can
 * instance it and `nodeTopFor` can read the exact top height the fabric ports and traffic pipes sit
 * on. Every one of the 13 registry accelerators has its own variant; unknown specs fall back by family.
 */

export type NodeForm = 'hgx' | 'rack' | 'oam' | 'tpu';

export type HwVariant = 'h100' | 'h800' | 'h200' | 'b200' | 'b300' | 'gb300' | 'rubin' | 'mi300x' | 'mi325x' | 'mi355x' | 'v5p' | 'v6e' | 'v7';

/** The spec fields a node recipe reads (the rest only refine the variant when the id is unknown). */
export type RecipeSpec = Pick<AcceleratorSpec, 'family' | 'devicesPerNode'> &
  Partial<Pick<AcceleratorSpec, 'id' | 'scaleUpBandwidthGBs' | 'hbmGB' | 'tdpWatts' | 'iciTorusDims'>>;

/**
 * [x, y, z, sx, sy, sz, slot?] in node-local space (node base at y = 0). `slot` is the device the
 * part belongs to: it is only drawn while that device slot is populated (`empty-sockets` the reverse).
 */
export type Box = [number, number, number, number, number, number, number?];
export type P3 = [number, number, number];

/** Torus of radius 1 scaled by `s`: upright (vertical, turned by `ry`) or lying flat. */
export interface Ring {
  at: P3;
  s: number;
  ry: number;
  upright: boolean;
}

export interface Pipe {
  pts: P3[];
  /** glow = the family's coolant colour; supply / return = the cool / warm headers of a dual loop. */
  tone: 'glow' | 'supply' | 'return';
  r: number;
}

/**
 * Scale-up link between two device slots (MI full-mesh Infinity Fabric), drawn as a raised arc:
 * `h` is how far its midpoint stands above the higher end (0: straight).
 */
export interface Link {
  a: P3;
  b: P3;
  slots: [number, number];
  h: number;
}

/** Air: fin-stack heatsink towers over each package. Liquid: flat cold plates on manifold rails. */
export type Cooling = 'air' | 'liquid';

export interface Recipe {
  variant: HwVariant;
  form: NodeForm;
  cooling: Cooling;
  /** Physical device slots of the node (spec.devicesPerNode), populated or not. */
  slots: number;
  /** Instanced rounded boxes by part name (the name the cluster builder gives the mesh). */
  boxes: Record<string, Box[]>;
  rings: Ring[];
  pipes: Pipe[];
  links: Link[];
  linkR: number;
  /** Parts that lift (or slide out, racks) while the node is busy. */
  moving: string[];
  axis: 'y' | 'z';
  /** Highest point of the node; fabric leaf pads and traffic ports sit here. */
  top: number;
}

const KNOWN: Record<string, HwVariant> = {
  h100: 'h100',
  h800: 'h800',
  h200: 'h200',
  b200: 'b200',
  b300: 'b300',
  'gb300-nvl72': 'gb300',
  'rubin-nvl72': 'rubin',
  mi300x: 'mi300x',
  mi325x: 'mi325x',
  mi355x: 'mi355x',
  'tpu-v5p': 'v5p',
  'tpu-v6e': 'v6e',
  'tpu-v7': 'v7',
};

const RACKS: HwVariant[] = ['gb300', 'rubin'];

/** Which of the 13 node recipes draws `spec` (registry id first, then family + numbers). */
export function hwVariant(spec: RecipeSpec): HwVariant {
  const rack = spec.devicesPerNode >= 36;
  const known = spec.id ? KNOWN[spec.id] : undefined;
  if (known && RACKS.includes(known) === rack) return known;
  const hbm = spec.hbmGB ?? 80;
  switch (spec.family) {
    case 'hopper':
      return (spec.scaleUpBandwidthGBs ?? 900) < 600 ? 'h800' : hbm > 100 ? 'h200' : 'h100';
    case 'blackwell':
      return rack ? 'gb300' : 'b200';
    case 'blackwell-ultra':
      return rack ? 'gb300' : 'b300';
    case 'rubin':
      return rack ? 'rubin' : 'b300';
    case 'cdna3':
      return hbm >= 220 || (spec.tdpWatts ?? 0) >= 900 ? 'mi325x' : 'mi300x';
    case 'cdna4':
      return 'mi355x';
    case 'tpu-v5':
      return 'v5p';
    case 'tpu-v6':
      return 'v6e';
    case 'tpu-v7':
      return 'v7';
    default:
      return rack ? 'gb300' : 'h100';
  }
}

export function formOf(v: HwVariant): NodeForm {
  if (v === 'gb300' || v === 'rubin') return 'rack';
  if (v === 'mi300x' || v === 'mi325x' || v === 'mi355x') return 'oam';
  if (v === 'v5p' || v === 'v6e' || v === 'v7') return 'tpu';
  return 'hgx';
}

/** HBM stack height per unit: ∝ capacity, unclamped, so 12-Hi 288 GB parts stand visibly tallest. */
const stackH = (hbmGB: number) => 0.1 + Math.max(0, hbmGB) * 0.0019;

/** Air-cooled parts: fin-plate height of the heatsink tower, ∝ TDP (350 W v6e 0.55 … 1000 W B200 / MI325X 1.1). */
export const towerH = (tdpWatts: number) => 0.25 + 0.00085 * Math.max(0, tdpWatts);
/** Fins per tower and the tower's base-plate thickness. */
export const TOWER_FINS = 4;
const TOWER_BASE = 0.08;
/** Cold-plate thickness (liquid parts): low profile, on top of the die. */
export const PLATE_H = 0.1;

/** Air-cooled variants (HGX H100 / H800 / H200 / B200, MI300X / MI325X, TPU v6e); the rest run on liquid. */
const AIR: HwVariant[] = ['h100', 'h800', 'h200', 'b200', 'mi300x', 'mi325x', 'v6e'];

export function coolingOf(v: HwVariant): Cooling {
  return AIR.includes(v) ? 'air' : 'liquid';
}

function blank(variant: HwVariant, slots: number): Recipe {
  return { variant, form: formOf(variant), cooling: coolingOf(variant), slots, boxes: {}, rings: [], pipes: [], links: [], linkR: 0.03, moving: [], axis: 'y', top: 0 };
}

function add(r: Recipe, name: string, b: Box): void {
  (r.boxes[name] ??= []).push(b);
}

/**
 * Fin-stack heatsink over one package, standing on `y`: a base plate and TOWER_FINS upright fin
 * plates running front to back (the airflow direction), `w` × `d` in plan. Returns its top.
 */
function finTower(r: Recipe, x: number, y: number, z: number, w: number, d: number, h: number, slot: number): number {
  add(r, 'heatsink-bases', [x, y + TOWER_BASE / 2, z, w, TOWER_BASE, d, slot]);
  const t = w * 0.13;
  for (let k = 0; k < TOWER_FINS; k++) {
    const fx = x - w / 2 + t / 2 + (k * (w - t)) / (TOWER_FINS - 1);
    add(r, 'heatsink-towers', [fx, y + TOWER_BASE + h / 2, z, t, h, d * 0.96, slot]);
  }
  return y + TOWER_BASE + h;
}

/**
 * Cold plate over one package on `y`, with a coolant stub running out to the manifold rail at
 * `railZ` (the rail itself is a pipe, added once per row by `manifoldRail`). Returns the plate top.
 */
function coldPlate(r: Recipe, x: number, y: number, z: number, w: number, d: number, railZ: number, slot: number): number {
  add(r, 'cold-plates', [x, y + PLATE_H / 2, z, w, PLATE_H, d, slot]);
  const edge = z + Math.sign(railZ - z) * (d / 2);
  const len = Math.abs(railZ - edge);
  if (len > 0.02) add(r, 'coolant-stubs', [x, y + PLATE_H * 0.6, (edge + railZ) / 2, 0.14, 0.08, len, slot]);
  return y + PLATE_H;
}

/** Low manifold rail along x at `z`, level with the plate stubs, diving into the board at both ends. */
function manifoldRail(r: Recipe, x0: number, x1: number, y: number, z: number, board: number): void {
  r.pipes.push({ tone: 'glow', r: 0.06, pts: [[x0 - 0.2, board, z], [x0, y, z], [x1, y, z], [x1 + 0.2, board, z]] });
}

/* ───────────────────────── HGX baseboards (H100 / H800 / H200 / B200 / B300) ───────────────────────── */

function hgx(v: HwVariant, n: number, hbmGB: number, tdp: number): Recipe {
  const r = blank(v, n);
  add(r, 'node-trays', [0, 0.3, 0, 5.0, 0.6, 4.2]);
  const rows = n > 1 ? 2 : 1;
  const cols = Math.ceil(n / rows);
  const px = 4.4 / cols;
  const twin = v === 'b200' || v === 'b300';
  const air = r.cooling === 'air';
  const hh = stackH(hbmGB);
  const perSide = twin ? 4 : 3;
  const dh = twin ? 0.34 : 0.36;
  const sd = twin ? 0.28 : 0.36;
  const step = twin ? 0.34 : 0.44;
  const pkgW = px * 0.86;
  const th = towerH(tdp);
  for (let i = 0; i < n; i++) {
    const c = i % cols;
    const x = -2.2 + px * (c + 0.5);
    const z = rows === 1 ? 0 : i < cols ? 0.95 : -0.95;
    add(r, 'gpu-packages', [x, 0.72, z, pkgW, 0.24, 1.5, i]);
    add(r, 'empty-sockets', [x, 0.625, z, pkgW * 0.92, 0.05, 1.38, i]);
    if (twin) {
      // Blackwell: two reticle-sized dies stitched by the 10 TB/s NV-HBI seam.
      for (const s of [-1, 1]) add(r, 'gpu-dies', [x + s * px * 0.12, 0.84 + dh / 2, z, px * 0.22, dh, 0.74, i]);
      add(r, 'nv-hbi-seams', [x, 0.84 + dh / 2 + 0.005, z, 0.05, dh + 0.01, 0.76, i]);
    } else add(r, 'gpu-dies', [x, 0.84 + dh / 2, z, px * 0.42, dh, 0.72, i]);
    // HBM stays outside the heatsink footprint, so its fill gauge reads on every part.
    for (const s of [-1, 1])
      for (let k = 0; k < perSide; k++) add(r, 'hbm-stacks', [x + s * px * 0.355, 0.84 + hh / 2, z + (k - (perSide - 1) / 2) * step, px * 0.1, hh, sd, i]);
    const top = 0.84 + dh;
    if (air) finTower(r, x, top, z, px * 0.5, 0.9, th, i);
    else coldPlate(r, x, top, z, px * 0.5, 1.0, z >= 0 ? 1.85 : -1.85, i);
  }
  if (!air) {
    // B300 liquid: one low manifold rail along each GPU row's outer edge.
    for (const zr of rows === 2 ? [1.85, -1.85] : [1.85]) manifoldRail(r, -2.2, 2.2, 0.84 + dh + PLATE_H * 0.6, zr, 0.62);
    // HGX B300 puts eight ConnectX-8 SuperNICs on the baseboard (1:1 with the GPUs): cages along both side edges.
    for (const sx of [-1, 1]) for (const cz of [-1.45, -0.55, 0.55, 1.45]) add(r, 'nic-cages', [sx * 2.36, 0.7, cz, 0.2, 0.2, 0.5]);
  }
  if (rows === 2) {
    if (twin) {
      // HGX B200 / B300: two wide NVSwitch-5 ASICs.
      for (const s of [-1, 1]) add(r, 'scale-up-bus', [s * 1.1, 0.75, 0, 1.5, 0.3, 0.36]);
    } else {
      // HGX H100 / H800 / H200: four NVSwitch-4 chips along the spine (the H800 keeps the same board).
      for (let s = 0; s < 4; s++) add(r, 'scale-up-bus', [-1.65 + s * 1.1, 0.74, 0, 0.6, 0.28, 0.34]);
    }
    // NVLink trace ribs from the spine out to each GPU row, in the gaps between packages. The H800's
    // NVLink is cut to 400 GB/s (8 links vs 18): fewer, thinner ribs (outer gaps only, half width).
    const ribW = v === 'h800' ? 0.035 : twin ? 0.09 : 0.07;
    for (let c = 0; c < cols - 1; c++) {
      if (v === 'h800' && cols > 2 && c > 0 && c < cols - 2) continue;
      for (const z of [0.85, -0.85]) add(r, 'nvlink-traces', [-2.2 + px * (c + 1), 0.63, z, ribW, 0.05, 1.4]);
    }
  }
  r.moving = ['gpu-dies', 'nv-hbi-seams', 'heatsink-bases', 'heatsink-towers', 'cold-plates', 'coolant-stubs'];
  return r;
}

/* ───────────────────────── NVL72 racks (GB300 / Vera Rubin) ───────────────────────── */

/**
 * Tray split of an NVL rack of n GPUs: NVL72 (Oberon) = 18 compute trays of 4 GPUs + 9 NVLink switch
 * trays (27 slots), 8 compute trays below the switches and 10 above. Smaller racks keep the same 8 : 10 split.
 */
export function rackTrays(n: number): { trays: number; switches: number; lower: number; upper: number } {
  const trays = Math.ceil(Math.max(1, Math.round(n)) / 4);
  const switches = Math.max(1, Math.ceil(trays / 2));
  const lower = Math.floor((trays * 8) / 18);
  return { trays, switches, lower, upper: trays - lower };
}

function rack(v: HwVariant, n: number, hbmGB: number, scaleUpGBs: number): Recipe {
  const r = blank(v, n);
  const rubin = v === 'rubin';
  add(r, 'node-trays', [0, 0.15, 0, 3.4, 0.3, 2.4]);
  add(r, 'node-trays', [0, 6.85, 0, 3.4, 0.3, 2.4]);
  add(r, 'node-trays', [0, 3.5, -1.05, 3.2, 6.4, 0.2]);
  for (const x of [-1.55, 1.55]) add(r, 'node-trays', [x, 3.5, 0.95, 0.26, 6.4, 0.26]);
  const { trays, switches, lower } = rackTrays(n);
  const slots = trays + switches;
  const h = 6.4 / slots;
  const mh = h * 0.36;
  const hbH = h * (0.16 + 0.1 * Math.min(1, hbmGB / 288));
  const base4 = rubin ? 0.024 : 0;
  let tray = 0;
  for (let s = 0; s < slots; s++) {
    const y = 0.3 + h * (s + 0.5);
    if (s >= lower && s < lower + switches) {
      add(r, 'scale-up-bus', [0, y, 0.1, 2.7, h * 0.58, 1.6]);
      continue;
    }
    const y0 = y - h * 0.32;
    add(r, 'tray-shelves', [0, y - h * 0.38, 0.1, 2.95, h * 0.12, 2.0]);
    const first = tray * 4;
    // Grace / Vera CPUs at the front of the tray, present once the tray holds a GPU.
    for (const sx of [-0.55, 0.55]) add(r, 'cpu-tiles', [sx, y0 + h * 0.15, 0.72, 0.6, h * 0.3, 0.34, first]);
    for (let j = 0; j < 4; j++) {
      const gi = first + j;
      if (gi >= n) break;
      const x = -1.05 + 0.7 * j;
      add(r, 'empty-sockets', [x, y0 + 0.012, -0.05, 0.5, 0.024, 0.8, gi]);
      // Blackwell Ultra and Rubin are both two reticle dies joined by NV-HBI.
      for (const s2 of [-1, 1]) add(r, 'gpu-dies', [x + s2 * 0.135, y0 + mh / 2, -0.05, 0.25, mh, 0.9, gi]);
      add(r, 'nv-hbi-seams', [x, y0 + mh / 2 + 0.004, -0.05, 0.04, mh + 0.008, 0.92, gi]);
      // HBM on top of each module, inside the rack (never hidden behind the backplate). HBM4 (Rubin)
      // stands on a logic-process base die: a bright tile under every stack.
      for (const sx of [-0.18, 0.18])
        for (const dz of [-0.22, 0.22]) {
          if (rubin) add(r, 'hbm4-base-dies', [x + sx, y0 + mh + base4 / 2, -0.05 + dz, 0.15, base4, 0.21, gi]);
          add(r, 'hbm-stacks', [x + sx, y0 + mh + base4 + hbH / 2, -0.05 + dz, 0.12, hbH, 0.18, gi]);
        }
    }
    if (rubin) add(r, 'tray-manifolds', [0, y - h * 0.1, 1.04, 3.6, 0.05, 0.07]);
    tray++;
  }
  // Copper NVLink cable cartridges down the back (Oberon spine, on GB300 and Vera Rubin NVL72 alike),
  // bridging compute and switch trays: denser with NVLink bandwidth (7 bars at 1.8 TB/s, 12 at 3.0 TB/s).
  const bars = Math.max(4, Math.min(14, Math.round((7 * scaleUpGBs) / 1800)));
  const pitch = 2.4 / Math.max(1, bars - 1);
  const bw = Math.min(0.09, pitch * 0.4);
  for (let k = 0; k < bars; k++) add(r, 'nvlink-cable-spine', [-1.2 + pitch * k, 3.5, -0.82, bw, 6.2, 0.1]);
  if (rubin) {
    // Heavy dual coolant headers (cool supply, warm return).
    r.pipes.push({ tone: 'supply', r: 0.11, pts: [[-1.85, 0.4, 1.0], [-1.85, 3.5, 1.0], [-1.85, 6.6, 1.0]] });
    r.pipes.push({ tone: 'return', r: 0.11, pts: [[1.85, 0.4, 1.0], [1.85, 3.5, 1.0], [1.85, 6.6, 1.0]] });
  } else {
    for (const x of [-1.8, 1.8]) r.pipes.push({ tone: 'glow', r: 0.075, pts: [[x, 0.4, 1.0], [x, 6.6, 1.0], [x, 6.6, -0.9], [x, 0.4, -0.9]] });
  }
  r.moving = ['gpu-dies', 'nv-hbi-seams', 'hbm-stacks', 'hbm4-base-dies'];
  r.axis = 'z';
  return r;
}

/* ───────────────────────── AMD OAM trays (MI300X / MI325X / MI355X) ───────────────────────── */

function oam(v: HwVariant, n: number, hbmGB: number, tdp: number): Recipe {
  const r = blank(v, n);
  const cdna4 = v === 'mi355x';
  const air = r.cooling === 'air';
  add(r, 'node-trays', [0, 0.25, 0, 5.0, 0.5, 4.2]);
  const rows = n > 1 ? 2 : 1;
  const cols = Math.ceil(n / rows);
  const sx = 4.4 / cols;
  const hh = stackH(hbmGB);
  // Square OAM packages (unlike the long HGX SXM packages), sized to the column pitch.
  const pk = Math.min(1.1, sx * 0.9);
  const th = towerH(tdp);
  const ends: P3[] = [];
  for (let i = 0; i < n; i++) {
    const x = -2.2 + sx * ((i % cols) + 0.5);
    const z = rows === 1 ? 0 : i < cols ? 0.95 : -0.95;
    add(r, 'gpu-packages', [x, 0.62, z, pk, 0.24, pk, i]);
    add(r, 'empty-sockets', [x, 0.52, z, pk * 0.94, 0.04, pk * 0.94, i]);
    // I/O dies under the compute chiplets: four on CDNA 3, two larger ones on CDNA 4.
    if (cdna4) for (const dz of [-0.2, 0.2]) add(r, 'iod-dies', [x, 0.785, z + dz, 0.52, 0.09, 0.38, i]);
    else for (const dx of [-0.135, 0.135]) for (const dz of [-0.2, 0.2]) add(r, 'iod-dies', [x + dx, 0.785, z + dz, 0.25, 0.09, 0.38, i]);
    // Eight XCDs: two per IOD on CDNA 3, four per IOD on CDNA 4 (same grid, different grouping).
    for (const dx of [-0.135, 0.135]) for (const dz of [-0.3, -0.1, 0.1, 0.3]) add(r, 'gpu-dies', [x + dx, 0.87, z + dz, 0.21, 0.08, 0.17, i]);
    for (const s of [-1, 1]) for (let k = 0; k < 4; k++) add(r, 'hbm-stacks', [x + s * pk * 0.38, 0.74 + hh / 2, z - 0.36 + 0.24 * k, 0.11, hh, 0.2, i]);
    const top = air ? finTower(r, x, 0.91, z, 0.5, 0.84, th, i) : coldPlate(r, x, 0.91, z, 0.5, 0.84, z >= 0 ? 1.85 : -1.85, i);
    ends.push([x, top, z]);
  }
  if (!air) for (const zr of rows === 2 ? [1.85, -1.85] : [1.85]) manifoldRail(r, -2.2, 2.2, 0.91 + PLATE_H * 0.6, zr, 0.52);
  // Switchless: every OAM links straight to every other one (Infinity Fabric full mesh), drawn as
  // raised arcs from heatsink / plate top to top that clear the towers in between and always show.
  for (let a = 0; a < n; a++)
    for (let b = a + 1; b < n; b++) {
      const d = Math.hypot(ends[b][0] - ends[a][0], ends[b][2] - ends[a][2]);
      r.links.push({ a: ends[a], b: ends[b], slots: [a, b], h: 0.3 + 0.12 * d });
    }
  r.linkR = cdna4 ? 0.065 : 0.055;
  r.moving = ['gpu-packages', 'iod-dies', 'gpu-dies', 'hbm-stacks', 'heatsink-bases', 'heatsink-towers', 'cold-plates', 'coolant-stubs'];
  return r;
}

/* ───────────────────────── TPU trays (v5p / v6e Trillium / v7 Ironwood) ───────────────────────── */

/** Grid for a tray of n chips: 2×2 for 4, a clean 4×2 for 8 (never a 3×3 with a gap). */
function tpuGrid(n: number): { cols: number; rows: number } {
  if (n <= 1) return { cols: 1, rows: 1 };
  if (n === 2) return { cols: 2, rows: 1 };
  if (n <= 4) return { cols: 2, rows: 2 };
  if (n <= 8) return { cols: 4, rows: 2 };
  const cols = Math.ceil(Math.sqrt(n));
  return { cols, rows: Math.ceil(n / cols) };
}

/**
 * TPU hosts: smaller, squarer trays than the 5 × 4.2 HGX / OAM boards (v5p / v7 3.7 × 3.7 for 4
 * chips, v6e 4.0 × 3.1 for 8), so the family reads apart before the chips do.
 */
function tpu(v: HwVariant, n: number, hbmGB: number, tdp: number): Recipe {
  const r = blank(v, n);
  const { cols, rows } = tpuGrid(n);
  const v6 = v === 'v6e';
  const v7 = v === 'v7';
  const stepX = v6 ? 0.85 : 1.55;
  const stepZ = v6 ? 1.25 : 1.55;
  const w = cols * stepX + 0.6;
  const d = rows * stepZ + 0.6;
  add(r, 'node-trays', [0, 0.2, 0, w, 0.4, d]);
  const pw = v6 ? 0.72 : 1.25;
  const pd = v6 ? 0.95 : pw;
  const hh = stackH(hbmGB);
  const th = towerH(tdp);
  const railZ = (z: number) => (z >= 0 ? 1 : -1) * (d / 2 - 0.22);
  const pos: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = ((i % cols) - (cols - 1) / 2) * stepX;
    const z = (Math.floor(i / cols) - (rows - 1) / 2) * stepZ;
    pos.push([x, z]);
    add(r, 'gpu-packages', [x, 0.5, z, pw, 0.2, pd, i]);
    add(r, 'empty-sockets', [x, 0.42, z, pw * 0.9, 0.04, pd * 0.9, i]);
    if (v7) {
      // Ironwood: two compute chiplets per package, eight HBM3e stacks.
      for (const s of [-1, 1]) add(r, 'gpu-dies', [x + s * 0.17, 0.78, z, 0.3, 0.36, 0.66, i]);
      for (const s of [-1, 1]) for (let k = 0; k < 4; k++) add(r, 'hbm-stacks', [x + s * 0.5, 0.6 + hh / 2, z - 0.405 + 0.27 * k, 0.13, hh, 0.22, i]);
      coldPlate(r, x, 0.96, z, 0.7, 0.72, railZ(z), i);
    } else if (v6) {
      add(r, 'gpu-dies', [x, 0.72, z, 0.42, 0.24, 0.5, i]);
      for (const s of [-1, 1]) add(r, 'hbm-stacks', [x + s * 0.28, 0.6 + hh / 2, z, 0.1, hh, 0.4, i]);
      finTower(r, x, 0.84, z, 0.42, 0.62, th, i);
    } else {
      add(r, 'gpu-dies', [x, 0.78, z, 0.66, 0.36, 0.66, i]);
      for (const s of [-1, 1]) for (const dz of [-0.26, 0.26]) add(r, 'hbm-stacks', [x + s * 0.5, 0.6 + hh / 2, z + dz, 0.14, hh, 0.36, i]);
      coldPlate(r, x, 0.96, z, 0.7, 0.72, railZ(z), i);
    }
  }
  // In-plane ICI bridges between neighbouring chips (thick on Ironwood).
  const bh = v7 ? 0.2 : v6 ? 0.1 : 0.14;
  const bd = v7 ? 0.36 : v6 ? 0.2 : 0.26;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const dx = pos[j][0] - pos[i][0], dz = pos[j][1] - pos[i][1];
      const mx = (pos[i][0] + pos[j][0]) / 2, mz = (pos[i][1] + pos[j][1]) / 2;
      if (Math.abs(dz) < 1e-6 && Math.abs(Math.abs(dx) - stepX) < 1e-6) add(r, 'scale-up-bus', [mx, 0.62, mz, stepX - pw + 0.3, bh, bd]);
      else if (Math.abs(dx) < 1e-6 && Math.abs(Math.abs(dz) - stepZ) < 1e-6) add(r, 'scale-up-bus', [mx, 0.62, mz, bd, bh, stepZ - pd + 0.3]);
    }
  if (!v6) {
    // 3D torus: an upright ring over the tray (two crossed on Ironwood). The optical circuit switches
    // that wire the cubes together are data-centre switches, not tray parts (see the ICI fabric).
    if (v7) for (const ry of [Math.PI / 4, -Math.PI / 4]) r.rings.push({ at: [0, 1.35, 0], s: 0.55, ry, upright: true });
    else r.rings.push({ at: [0, 1.35, 0], s: 0.55, ry: 0, upright: true });
    // Liquid: a low manifold rail along each row's outer edge, fed by every plate's stub.
    const ex = w / 2 - 0.25;
    for (const zr of rows > 1 ? [railZ(1), railZ(-1)] : [railZ(1)]) manifoldRail(r, -ex, ex, 0.96 + PLATE_H * 0.6, zr, 0.42);
  }
  r.moving = ['gpu-dies', 'heatsink-bases', 'heatsink-towers', 'cold-plates', 'coolant-stubs'];
  return r;
}

function measureTop(r: Recipe): number {
  let top = 0;
  for (const list of Object.values(r.boxes)) for (const b of list) top = Math.max(top, b[1] + b[4] / 2);
  for (const p of r.pipes) for (const q of p.pts) top = Math.max(top, q[1] + p.r);
  for (const g of r.rings) top = Math.max(top, g.at[1] + (g.upright ? g.s * 1.07 : g.s * 0.07));
  for (const l of r.links) top = Math.max(top, Math.max(l.a[1], l.b[1]) + l.h + r.linkR);
  return top;
}

/** Default TDP per variant when a spec leaves it out (registry values). */
const TDP: Record<HwVariant, number> = { h100: 700, h800: 700, h200: 700, b200: 1000, b300: 1100, gb300: 1400, rubin: 2300, mi300x: 750, mi325x: 1000, mi355x: 1400, v5p: 450, v6e: 350, v7: 600 };

/** The node recipe for an accelerator, built on its physical slot count (spec.devicesPerNode). */
export function nodeRecipe(spec: RecipeSpec): Recipe {
  const v = hwVariant(spec);
  const n = Math.max(1, Math.round(spec.devicesPerNode));
  const hbm = spec.hbmGB ?? 80;
  const tdp = spec.tdpWatts ?? TDP[v];
  const form = formOf(v);
  const r =
    form === 'rack'
      ? rack(v, n, hbm, spec.scaleUpBandwidthGBs ?? (v === 'rubin' ? 3000 : 1800))
      : form === 'oam'
        ? oam(v, n, hbm, tdp)
        : form === 'tpu'
          ? tpu(v, n, hbm, tdp)
          : hgx(v, n, hbm, tdp);
  r.top = measureTop(r);
  return r;
}
