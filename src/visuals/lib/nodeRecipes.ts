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

/** Straight scale-up link between two device slots (MI full-mesh Infinity Fabric). */
export interface Link {
  a: P3;
  b: P3;
  slots: [number, number];
}

export interface Recipe {
  variant: HwVariant;
  form: NodeForm;
  /** Physical device slots of the node (spec.devicesPerNode), populated or not. */
  slots: number;
  /** Instanced rounded boxes by part name (the name the cluster builder gives the mesh). */
  boxes: Record<string, Box[]>;
  rings: Ring[];
  /** OCS mirror prisms at the tray corners (TPU v5p / v7). */
  prisms: P3[];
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

function blank(variant: HwVariant, slots: number): Recipe {
  return { variant, form: formOf(variant), slots, boxes: {}, rings: [], prisms: [], pipes: [], links: [], linkR: 0.03, moving: [], axis: 'y', top: 0 };
}

function add(r: Recipe, name: string, b: Box): void {
  (r.boxes[name] ??= []).push(b);
}

/* ───────────────────────── HGX baseboards (H100 / H800 / H200 / B200 / B300) ───────────────────────── */

function hgx(v: HwVariant, n: number, hbmGB: number): Recipe {
  const r = blank(v, n);
  add(r, 'node-trays', [0, 0.3, 0, 5.0, 0.6, 4.2]);
  const rows = n > 1 ? 2 : 1;
  const cols = Math.ceil(n / rows);
  const px = 4.4 / cols;
  const twin = v === 'b200' || v === 'b300';
  const hh = stackH(hbmGB);
  const perSide = twin ? 4 : 3;
  const dh = twin ? 0.34 : 0.36;
  const sd = twin ? 0.28 : 0.36;
  const step = twin ? 0.34 : 0.44;
  const pkgW = px * 0.86;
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
    for (const s of [-1, 1])
      for (let k = 0; k < perSide; k++) {
        const zz = z + (k - (perSide - 1) / 2) * step;
        add(r, 'hbm-stacks', [x + s * px * 0.355, 0.84 + hh / 2, zz, px * 0.1, hh, sd, i]);
        if (v === 'h200') add(r, 'hbm-caps', [x + s * px * 0.355, 0.84 + hh + 0.025, zz, px * 0.11, 0.05, sd + 0.02, i]);
      }
  }
  if (rows === 2) {
    const ribW = v === 'h800' ? 0.035 : twin ? 0.09 : 0.07;
    if (v === 'h800') {
      // Export Hopper: NVLink throttled to 400 GB/s, two narrow switches on a thin bridge.
      for (const s of [-1, 1]) add(r, 'scale-up-bus', [s * 0.85, 0.72, 0, 0.42, 0.22, 0.22]);
      add(r, 'nvlink-traces', [0, 0.65, 0, 3.4, 0.06, 0.08]);
    } else if (twin) {
      // HGX B200 / B300: two wide NVSwitch-5 ASICs.
      for (const s of [-1, 1]) add(r, 'scale-up-bus', [s * 1.1, 0.75, 0, 1.5, 0.3, 0.36]);
    } else {
      // HGX H100 / H200: four NVSwitch-4 chips along the spine.
      for (let s = 0; s < 4; s++) add(r, 'scale-up-bus', [-1.65 + s * 1.1, 0.74, 0, 0.6, 0.28, 0.34]);
    }
    // NVLink trace ribs from the spine out to each GPU row, in the gaps between packages.
    for (let c = 0; c < cols - 1; c++) for (const z of [0.85, -0.85]) add(r, 'nvlink-traces', [-2.2 + px * (c + 1), 0.63, z, ribW, 0.05, 1.4]);
  }
  if (v === 'b300') {
    // Liquid cold plates: a perimeter loop and a manifold arch over every GPU column.
    r.pipes.push({ tone: 'glow', r: 0.075, pts: [[-2.4, 0.72, 1.95], [2.4, 0.72, 1.95], [2.4, 0.72, -1.95], [-2.4, 0.72, -1.95], [-2.4, 0.72, 1.95]] });
    for (let c = 0; c < cols; c++) {
      const x = -2.2 + px * (c + 0.5);
      r.pipes.push({ tone: 'glow', r: 0.075, pts: [[x, 0.72, 1.95], [x, 1.52, 1.3], [x, 1.52, -1.3], [x, 0.72, -1.95]] });
    }
  }
  r.moving = ['gpu-dies', 'nv-hbi-seams'];
  return r;
}

/* ───────────────────────── NVL72 racks (GB300 / Vera Rubin) ───────────────────────── */

function rack(v: HwVariant, n: number, hbmGB: number): Recipe {
  const r = blank(v, n);
  const rubin = v === 'rubin';
  add(r, 'node-trays', [0, 0.15, 0, 3.4, 0.3, 2.4]);
  add(r, 'node-trays', [0, 6.85, 0, 3.4, 0.3, 2.4]);
  add(r, 'node-trays', [0, 3.5, -1.05, 3.2, 6.4, 0.2]);
  for (const x of [-1.55, 1.55]) add(r, 'node-trays', [x, 3.5, 0.95, 0.26, 6.4, 0.26]);
  // NVL72 = 18 compute trays of 4 GPUs + 9 NVSwitch trays mid-rack (27 slots); smaller racks scale.
  const trays = Math.ceil(n / 4);
  const switches = Math.max(1, Math.ceil(trays / 2));
  const lower = Math.ceil(trays / 2);
  const slots = trays + switches;
  const h = 6.4 / slots;
  const mh = h * 0.36;
  const hbH = h * (0.16 + 0.1 * Math.min(1, hbmGB / 288));
  let tray = 0;
  for (let s = 0; s < slots; s++) {
    const y = 0.3 + h * (s + 0.5);
    if (rubin) add(r, 'midplane-blades', [0, y, -0.66, 2.6, h * 0.2, 0.1]);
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
      if (rubin) {
        for (const s2 of [-1, 1]) add(r, 'gpu-dies', [x + s2 * 0.135, y0 + mh / 2, -0.05, 0.25, mh, 0.9, gi]);
        add(r, 'nv-hbi-seams', [x, y0 + mh / 2 + 0.004, -0.05, 0.04, mh + 0.008, 0.92, gi]);
      } else add(r, 'gpu-dies', [x, y0 + mh / 2, -0.05, 0.56, mh, 0.9, gi]);
      // HBM on top of each module, inside the rack (never hidden behind the backplate).
      for (const sx of [-0.18, 0.18])
        for (const dz of [-0.22, 0.22]) {
          add(r, 'hbm-stacks', [x + sx, y0 + mh + hbH / 2, -0.05 + dz, 0.12, hbH, 0.18, gi]);
          if (rubin) add(r, 'hbm-caps', [x + sx, y0 + mh + hbH + 0.012, -0.05 + dz, 0.13, 0.024, 0.19, gi]);
        }
    }
    if (rubin) add(r, 'tray-manifolds', [0, y - h * 0.1, 1.04, 3.6, 0.05, 0.07]);
    tray++;
  }
  if (rubin) {
    // Cable-less orthogonal midplane, plus heavy dual coolant headers (cool supply, warm return).
    add(r, 'orthogonal-midplane', [0, 3.5, -0.78, 3.0, 6.2, 0.1]);
    r.pipes.push({ tone: 'supply', r: 0.11, pts: [[-1.85, 0.4, 1.0], [-1.85, 3.5, 1.0], [-1.85, 6.6, 1.0]] });
    r.pipes.push({ tone: 'return', r: 0.11, pts: [[1.85, 0.4, 1.0], [1.85, 3.5, 1.0], [1.85, 6.6, 1.0]] });
  } else {
    // GB300: copper NVLink cable cartridges down the back, bridging compute trays and switch trays.
    for (let k = 0; k < 7; k++) add(r, 'nvlink-cable-spine', [-1.2 + 0.4 * k, 3.5, -0.82, 0.09, 6.2, 0.1]);
    for (const x of [-1.8, 1.8]) r.pipes.push({ tone: 'glow', r: 0.075, pts: [[x, 0.4, 1.0], [x, 6.6, 1.0], [x, 6.6, -0.9], [x, 0.4, -0.9]] });
  }
  r.moving = ['gpu-dies', 'nv-hbi-seams', 'hbm-stacks', 'hbm-caps'];
  r.axis = 'z';
  return r;
}

/* ───────────────────────── AMD OAM trays (MI300X / MI325X / MI355X) ───────────────────────── */

function oam(v: HwVariant, n: number, hbmGB: number): Recipe {
  const r = blank(v, n);
  const cdna4 = v === 'mi355x';
  add(r, 'node-trays', [0, 0.25, 0, 5.0, 0.5, 4.2]);
  const rows = n > 1 ? 2 : 1;
  const cols = Math.ceil(n / rows);
  const sx = 4.4 / cols;
  const hh = stackH(hbmGB);
  const centre: P3[] = [];
  for (let i = 0; i < n; i++) {
    const x = -2.2 + sx * ((i % cols) + 0.5);
    const z = rows === 1 ? 0 : i < cols ? 0.95 : -0.95;
    centre.push([x, 0.545, z]);
    add(r, 'gpu-packages', [x, 0.62, z, sx * 0.84, 0.24, 1.6, i]);
    add(r, 'empty-sockets', [x, 0.52, z, sx * 0.8, 0.04, 1.5, i]);
    // I/O dies under the compute chiplets: four on CDNA 3, two larger ones on CDNA 4.
    if (cdna4) for (const dz of [-0.3, 0.3]) add(r, 'iod-dies', [x, 0.785, z + dz, 0.52, 0.09, 0.56, i]);
    else for (const dx of [-0.135, 0.135]) for (const dz of [-0.3, 0.3]) add(r, 'iod-dies', [x + dx, 0.785, z + dz, 0.25, 0.09, 0.56, i]);
    // Eight XCDs: two per IOD on CDNA 3, four per IOD on CDNA 4 (same grid, different grouping).
    for (const dx of [-0.135, 0.135]) for (const dz of [-0.44, -0.15, 0.15, 0.44]) add(r, 'gpu-dies', [x + dx, 0.87, z + dz, 0.21, 0.08, 0.24, i]);
    for (const s of [-1, 1])
      for (let k = 0; k < 4; k++) {
        const zz = z - 0.555 + 0.37 * k;
        add(r, 'hbm-stacks', [x + s * sx * 0.34, 0.74 + hh / 2, zz, 0.11, hh, 0.26, i]);
        if (v === 'mi325x') add(r, 'hbm-caps', [x + s * sx * 0.34, 0.74 + hh + 0.025, zz, 0.12, 0.05, 0.28, i]);
      }
    if (v === 'mi325x') for (const s of [-1, 1]) for (const f of [0, 1]) add(r, 'heatsink-fins', [x, 0.8, z + s * (0.71 + 0.06 * f), sx * 0.7, 0.12, 0.04, i]);
    if (cdna4) {
      const zEdge = z >= 0 ? 1.95 : -1.95;
      const sg = Math.sign(zEdge);
      r.pipes.push({ tone: 'glow', r: 0.07, pts: [[x, 0.6, zEdge], [x, 1.45, z + sg * 0.55], [x, 1.45, z - sg * 0.3]] });
    }
  }
  // Switchless: every OAM links straight to every other one (Infinity Fabric full mesh).
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) r.links.push({ a: centre[a], b: centre[b], slots: [a, b] });
  r.linkR = cdna4 ? 0.045 : 0.03;
  if (cdna4) r.pipes.push({ tone: 'glow', r: 0.075, pts: [[-2.4, 0.6, 1.95], [2.4, 0.6, 1.95], [2.4, 0.6, -1.95], [-2.4, 0.6, -1.95], [-2.4, 0.6, 1.95]] });
  r.moving = ['gpu-packages', 'iod-dies', 'gpu-dies', 'hbm-stacks', 'hbm-caps', 'heatsink-fins'];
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

function tpu(v: HwVariant, n: number, hbmGB: number): Recipe {
  const r = blank(v, n);
  const { cols, rows } = tpuGrid(n);
  const v6 = v === 'v6e';
  const v7 = v === 'v7';
  const stepX = v6 ? 1.2 : 1.9;
  const stepZ = v6 ? 1.5 : 1.9;
  const w = cols * stepX + 0.6;
  const d = rows * stepZ + 0.6;
  add(r, 'node-trays', [0, 0.2, 0, w, 0.4, d]);
  const pw = v6 ? 1.0 : v7 ? 1.55 : 1.5;
  const pd = v6 ? 1.2 : pw;
  const hh = stackH(hbmGB);
  const pos: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = ((i % cols) - (cols - 1) / 2) * stepX;
    const z = (Math.floor(i / cols) - (rows - 1) / 2) * stepZ;
    pos.push([x, z]);
    add(r, 'gpu-packages', [x, 0.5, z, pw, 0.2, pd, i]);
    add(r, 'empty-sockets', [x, 0.42, z, pw * 0.9, 0.04, pd * 0.9, i]);
    if (v7) {
      // Ironwood: two compute chiplets per package, eight HBM3e stacks.
      for (const s of [-1, 1]) add(r, 'gpu-dies', [x + s * 0.2, 0.92, z, 0.36, 0.64, 0.8, i]);
      for (const s of [-1, 1]) for (let k = 0; k < 4; k++) add(r, 'hbm-stacks', [x + s * 0.62, 0.6 + hh / 2, z - 0.48 + 0.32 * k, 0.14, hh, 0.26, i]);
    } else if (v6) {
      add(r, 'gpu-dies', [x, 0.8, z, 0.6, 0.4, 0.6, i]);
      for (const s of [-1, 1]) add(r, 'hbm-stacks', [x + s * 0.4, 0.6 + hh / 2, z, 0.12, hh, 0.45, i]);
      // Air cooled: fin ridges across the chip top.
      for (const dz of [-0.2, 0, 0.2]) add(r, 'heatsink-fins', [x, 1.06, z + dz, 0.56, 0.12, 0.06, i]);
    } else {
      add(r, 'gpu-dies', [x, 0.9, z, 0.8, 0.6, 0.8, i]);
      for (const s of [-1, 1]) for (const dz of [-0.3, 0.3]) add(r, 'hbm-stacks', [x + s * 0.6, 0.6 + hh / 2, z + dz, 0.16, hh, 0.4, i]);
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
    // 3D torus: an upright ring over the tray (two crossed on Ironwood) and OCS mirror prisms.
    if (v7) for (const ry of [Math.PI / 4, -Math.PI / 4]) r.rings.push({ at: [0, 1.35, 0], s: 0.55, ry, upright: true });
    else r.rings.push({ at: [0, 1.35, 0], s: 0.55, ry: 0, upright: true });
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) r.prisms.push([sx * (w / 2 - 0.3), 0.58, sz * (d / 2 - 0.3)]);
    const ex = w / 2 - 0.2, ez = d / 2 - 0.2;
    r.pipes.push({ tone: 'glow', r: 0.075, pts: [[-ex, 0.45, ez], [ex, 0.45, ez], [ex, 0.45, -ez], [-ex, 0.45, -ez], [-ex, 0.45, ez]] });
    if (v7) {
      // Cold-plate manifolds bridging the packages of each row.
      for (let row = 0; row < rows; row++) {
        const z = (row - (rows - 1) / 2) * stepZ;
        r.pipes.push({ tone: 'glow', r: 0.075, pts: [[-ex, 0.5, z], [-ex + 0.6, 1.36, z], [ex - 0.6, 1.36, z], [ex, 0.5, z]] });
      }
    }
  }
  r.moving = ['gpu-dies', 'heatsink-fins'];
  return r;
}

function measureTop(r: Recipe): number {
  let top = 0;
  for (const list of Object.values(r.boxes)) for (const b of list) top = Math.max(top, b[1] + b[4] / 2);
  for (const p of r.pipes) for (const q of p.pts) top = Math.max(top, q[1] + p.r);
  for (const g of r.rings) top = Math.max(top, g.at[1] + (g.upright ? g.s * 1.07 : g.s * 0.07));
  for (const p of r.prisms) top = Math.max(top, p[1] + PRISM_H / 2);
  return top;
}

/** Height of an OCS prism (a three-sided cone) in node-local units. */
export const PRISM_H = 0.36;

/** The node recipe for an accelerator, built on its physical slot count (spec.devicesPerNode). */
export function nodeRecipe(spec: RecipeSpec): Recipe {
  const v = hwVariant(spec);
  const n = Math.max(1, Math.round(spec.devicesPerNode));
  const hbm = spec.hbmGB ?? 80;
  const form = formOf(v);
  const r = form === 'rack' ? rack(v, n, hbm) : form === 'oam' ? oam(v, n, hbm) : form === 'tpu' ? tpu(v, n, hbm) : hgx(v, n, hbm);
  r.top = measureTop(r);
  return r;
}
