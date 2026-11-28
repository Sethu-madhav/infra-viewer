import {
  type BufferGeometry,
  CapsuleGeometry,
  CatmullRomCurve3,
  type Color,
  type ColorRepresentation,
  type Curve,
  ExtrudeGeometry,
  LatheGeometry,
  Mesh,
  type MeshPhysicalMaterial,
  Shape,
  SphereGeometry,
  TubeGeometry,
  Vector2,
  type Vector3,
} from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { CLAY } from '../theme';
import type { Anim, Kit } from './kit';
import { clayMat, type ClayOptions } from './materials';
import { mesh } from './meshes';
import { RoundedBoxGeometry } from './roundedBox';

/**
 * Soft 3D clay kit shared by every builder: chunky rounded primitives (pucks, washers, sectors,
 * rounded boxes, beans, balls, bevelled slabs), clay pipes, plinths / trays / dioramas, and the
 * small animation helpers they share. Every geometry goes through `kit.bag`; materials come from
 * `clayMat`, so heat FX, ghost mode and disposal work without extra bookkeeping.
 */

/* ───────────────────────── Palette & layout constants ───────────────────────── */

/** Darker unpainted clay for idle parts (off experts, dropped activations, empty slots). */
export const CLAY_IDLE = '#cfc8bd';
/** Cream for small balls / tokens riding on coloured parts. */
export const CREAM = CLAY.cream;

/** Radius of the bone plinth under every attention / kernel diorama. */
export const PLINTH_R = 3.0;
/** Top of the bone plinth under every attention diorama (local y). */
export const PLINTH_TOP = -2.25;
/** Top of the coloured tray resting on the plinth. */
export const TRAY_TOP = -2.03;

/* ───────────────────────── Geometry ───────────────────────── */

/**
 * Lathe profile of a rounded rectangle in (radius, y). Counter-clockwise, so LatheGeometry's
 * normals face out. `solid` starts and ends on the axis (a puck); otherwise it is a closed loop
 * from x0 to x1 (a washer) that starts mid-bottom so the seam sits on a flat face.
 */
function roundedProfile(x0: number, x1: number, y0: number, y1: number, b: number, steps: number, solid: boolean): Vector2[] {
  const pts: Vector2[] = [];
  const arc = (cx: number, cy: number, a0: number) => {
    for (let i = 0; i <= steps; i++) {
      const a = a0 + (i / steps) * (Math.PI / 2);
      pts.push(new Vector2(cx + Math.cos(a) * b, cy + Math.sin(a) * b));
    }
  };
  const mid = (x0 + x1) / 2;
  pts.push(new Vector2(solid ? 0 : mid, y0));
  arc(x1 - b, y0 + b, -Math.PI / 2);
  arc(x1 - b, y1 - b, 0);
  if (solid) {
    pts.push(new Vector2(0, y1));
    return pts;
  }
  arc(x0 + b, y1 - b, Math.PI / 2);
  arc(x0 + b, y0 + b, Math.PI);
  pts.push(new Vector2(mid, y0));
  return pts;
}

/**
 * Soft-edged clay puck (axis Y, centred on the origin): a lathed rounded-rectangle profile, so
 * discs read as clay rather than cylinders. `phiLength` < 2π lathes a partial puck (a wedge).
 */
export function puckGeo(kit: Kit, r: number, h: number, bevel = Math.min(h * 0.45, r * 0.3), phiLength = Math.PI * 2): LatheGeometry {
  const b = Math.max(0.002, Math.min(bevel, r * 0.49, h * 0.49));
  const partial = phiLength < Math.PI * 2;
  return kit.bag.add(new LatheGeometry(roundedProfile(0, r, -h / 2, h / 2, b, kit.low ? 3 : 5, true), kit.seg(partial ? 32 : 48, partial ? 20 : 24), 0, phiLength));
}

/** Rounded flat annulus (washer / collar), centred on the origin, axis along Y. */
export function washerGeo(kit: Kit, rIn: number, rOut: number, h: number, bevel = Math.min(0.08, (rOut - rIn) * 0.3, h * 0.4)): LatheGeometry {
  const b = Math.max(0.005, Math.min(bevel, (rOut - rIn) * 0.49, h * 0.49));
  return kit.bag.add(new LatheGeometry(roundedProfile(rIn, rOut, -h / 2, h / 2, b, kit.low ? 2 : 3, false), kit.seg(96, 48)));
}

/**
 * Bevelled disc sector lying flat (a half disc for `arc` = π), centred vertically on y = 0, with
 * the straight edge(s) through the origin. Normals are re-smoothed so the bevel reads as rounded clay.
 */
export function sectorGeo(kit: Kit, r: number, h: number, arc = Math.PI, start = 0): BufferGeometry {
  const b = Math.min(0.06, h * 0.3, r * 0.2);
  const shape = new Shape();
  shape.moveTo(0, 0);
  shape.absarc(0, 0, r, start, start + arc, false);
  shape.lineTo(0, 0);
  const ex = new ExtrudeGeometry(shape, {
    depth: Math.max(0.001, h - 2 * b),
    bevelEnabled: true,
    bevelThickness: b,
    bevelSize: b,
    bevelOffset: -b,
    bevelSegments: kit.low ? 1 : 3,
    curveSegments: kit.seg(36, 16),
  });
  ex.rotateX(-Math.PI / 2);
  ex.translate(0, -h / 2 + b, 0);
  ex.deleteAttribute('uv');
  ex.deleteAttribute('normal');
  const smooth = mergeVertices(ex, 1e-4);
  smooth.computeVertexNormals();
  ex.dispose();
  return kit.bag.add(smooth);
}

/** Rounded box centred on the origin (plinths, slabs, chips). The radius is clamped so thin slabs stay valid. */
export function roundedBoxGeo(kit: Kit, w: number, h: number, d: number, r = 0.08): RoundedBoxGeometry {
  const rr = Math.max(0.005, Math.min(r, w / 2, h / 2, d / 2) * 0.98);
  return kit.bag.add(new RoundedBoxGeometry(w, h, d, kit.low ? 2 : 3, rr));
}

/** Lighter rounded box (pillows, boards, tiles): fewer bevel segments, default radius 20% of the smallest side. */
export function roundBoxGeo(kit: Kit, w: number, h: number, d: number, radius = Math.min(w, h, d) * 0.2): RoundedBoxGeometry {
  return kit.bag.add(new RoundedBoxGeometry(w, h, d, kit.low ? 1 : 2, Math.min(radius, Math.min(w, h, d) * 0.49)));
}

/** Upright bean (capsule) standing on y = 0, total height `h`. */
export function beanGeo(kit: Kit, r: number, h: number): CapsuleGeometry {
  const g = kit.bag.add(new CapsuleGeometry(r, Math.max(0.001, h - 2 * r), kit.low ? 3 : 6, kit.seg(16, 10)));
  g.translate(0, h / 2, 0);
  return g;
}

/** Sphere of radius `r` (default 1: a unit sphere for instanced balls scaled per instance). */
export function ballGeo(kit: Kit, r = 1): SphereGeometry {
  return kit.bag.add(new SphereGeometry(r, kit.seg(24, 12), kit.seg(16, 8)));
}

/**
 * Extruded clay slab from an outline in the XY plane (bevelled so the edges are soft), centred on
 * z = 0. Stands upright facing +Z; rotate it to lay it flat.
 */
export function slabFromShape(kit: Kit, shape: Shape, depth: number, bevel = Math.min(0.06, depth * 0.35)): ExtrudeGeometry {
  const g = kit.bag.add(
    new ExtrudeGeometry(shape, {
      depth: Math.max(0.001, depth - 2 * bevel),
      bevelEnabled: true,
      bevelThickness: bevel,
      bevelSize: bevel,
      bevelSegments: kit.low ? 2 : 4,
      curveSegments: kit.seg(32, 14),
    }),
  );
  g.translate(0, 0, -depth / 2 + bevel);
  return g;
}

/** Half-disc outline (flat edge on y = 0) inset by `inset` so a bevel brings it back to radius `r`. */
export function halfDiscShape(r: number, inset = 0): Shape {
  const rr = Math.max(0.01, r - inset);
  const s = new Shape();
  s.moveTo(-rr, inset);
  s.absarc(0, inset, rr, Math.PI, 0, true);
  s.lineTo(-rr, inset);
  return s;
}

/** Rounded-rectangle outline centred on the origin, inset by `inset` (the bevel grows it back). */
export function roundedRectShape(w: number, h: number, r: number, inset = 0): Shape {
  const hw = Math.max(0.02, w / 2 - inset), hh = Math.max(0.02, h / 2 - inset);
  const rr = Math.max(0.005, Math.min(r - inset, hw, hh));
  const s = new Shape();
  s.moveTo(-hw + rr, -hh);
  s.lineTo(hw - rr, -hh);
  s.absarc(hw - rr, -hh + rr, rr, -Math.PI / 2, 0, false);
  s.lineTo(hw, hh - rr);
  s.absarc(hw - rr, hh - rr, rr, 0, Math.PI / 2, false);
  s.lineTo(-hw + rr, hh);
  s.absarc(-hw + rr, hh - rr, rr, Math.PI / 2, Math.PI, false);
  s.lineTo(-hw, -hh + rr);
  s.absarc(-hw + rr, -hh + rr, rr, Math.PI, Math.PI * 1.5, false);
  return s;
}

/** Flat sheet with soft corners in plan (w × d footprint, thickness t), lying in XZ, centred. */
export function sheetGeo(kit: Kit, w: number, d: number, t: number, r = 0.3): ExtrudeGeometry {
  const bevel = Math.min(0.045, t * 0.4);
  const g = slabFromShape(kit, roundedRectShape(w, d, r, bevel), t, bevel);
  g.rotateX(-Math.PI / 2);
  return g;
}

/** Half-annulus (arch) outline: outer radius `r`, inner radius `ri`, standing on y = 0. */
export function archShape(r: number, ri: number, inset = 0): Shape {
  const ro = Math.max(0.02, r - inset), rin = Math.min(ro - 0.02, ri + inset);
  const s = new Shape();
  s.moveTo(-ro, inset);
  s.absarc(0, inset, ro, Math.PI, 0, true);
  s.lineTo(rin, inset);
  s.absarc(0, inset, rin, 0, Math.PI, false);
  s.lineTo(-ro, inset);
  return s;
}

/* ───────────────────────── Meshes & materials ───────────────────────── */

/** A solid clay mesh (geometry already bag-tracked). */
export function clayMesh(kit: Kit, geo: BufferGeometry, color: ColorRepresentation, opts?: ClayOptions, name?: string): Mesh {
  const m = new Mesh(geo, clayMat(kit, color, opts));
  if (name) m.name = name;
  return m;
}

/**
 * White clay for InstancedMesh parts coloured per instance. The emissive base is black so the
 * heatmap / highlight tints every instance instead of washing it white.
 */
export function instanceClay(kit: Kit, opts: ClayOptions = {}): MeshPhysicalMaterial {
  return clayMat(kit, '#ffffff', { emissive: '#000000', ...opts });
}

/** A solid clay pipe along a curve. */
export function clayPipe(kit: Kit, curve: Curve<Vector3>, radius: number, color: ColorRepresentation, tubular = 48): Mesh {
  return mesh(kit, new TubeGeometry(curve, kit.seg(tubular), radius, kit.seg(10, 6), false), clayMat(kit, color, { roughness: 0.7 }));
}

/** Rounded polyline (corners eased by a centripetal spline) for pipes that turn corners. */
export function bentCurve(points: Vector3[]): CatmullRomCurve3 {
  return new CatmullRomCurve3(points, false, 'centripetal');
}

/**
 * Plinth / tray: a rounded clay block whose BOTTOM sits at `y`. Returns the mesh; its top is at
 * `y + h` (`topOf`).
 */
export function plinth(kit: Kit, w: number, h: number, d: number, y: number, color: ColorRepresentation = CLAY.bone, r = Math.min(0.22, h * 0.45), name?: string): Mesh {
  const m = clayMesh(kit, roundedBoxGeo(kit, w, h, d, r), color, { roughness: 0.85 }, name);
  m.position.y = y + h / 2;
  return m;
}

/** Round plinth (soft puck) whose bottom sits at `y`. */
export function roundPlinth(kit: Kit, r: number, h: number, y: number, color: ColorRepresentation = CLAY.bone, name?: string): Mesh {
  const m = clayMesh(kit, puckGeo(kit, r, h), color, { roughness: 0.85 }, name);
  m.position.y = y + h / 2;
  return m;
}

/** Top y of a mesh of height `h` centred on its position. */
export function topOf(m: Mesh, h: number): number {
  return m.position.y + h / 2;
}

/**
 * Bone plinth (and optionally a coloured tray on it) at the bottom of the ±blockHalfHeight
 * envelope, so the layer view keeps its spacing. Returns the y the parts should stand on.
 */
export function diorama(kit: Kit, trayColor: ColorRepresentation | null, trayR = 2.75): number {
  const base = mesh(kit, puckGeo(kit, PLINTH_R, 0.34, 0.12), clayMat(kit, CLAY.bone, { roughness: 0.85 }), 'plinth');
  base.position.y = PLINTH_TOP - 0.17;
  kit.root.add(base);
  if (!trayColor) return PLINTH_TOP;
  const tray = mesh(kit, puckGeo(kit, trayR, TRAY_TOP - PLINTH_TOP, 0.08), clayMat(kit, trayColor), 'tray');
  tray.position.y = (PLINTH_TOP + TRAY_TOP) / 2;
  kit.root.add(tray);
  return TRAY_TOP;
}

/**
 * Ball positions on a disc of radius R: one centred ball, one ring, or two rings for big groups.
 * Returns the (x, z) offsets and the largest ball radius that neither touches nor overhangs.
 */
export function ballLayout(k: number, R: number, maxR = 0.17): { pts: [number, number][]; r: number } {
  if (k <= 1) return { pts: [[0, 0]], r: Math.min(maxR, R * 0.8) };
  const outer = k <= 9 ? k : Math.ceil(k * 0.6);
  const rings: [number, number][] = k <= 9 ? [[k, R * 0.55]] : [[outer, R * 0.75], [k - outer, R * 0.38]];
  let r = Math.min(maxR, R - rings[0][1]);
  const pts: [number, number][] = [];
  rings.forEach(([n, rr], ri) => {
    if (n === 1) {
      pts.push([0, 0]);
      return;
    }
    r = Math.min(r, (0.46 * (2 * Math.PI * rr)) / n);
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2 + ri * 0.4;
      pts.push([Math.cos(a) * rr, Math.sin(a) * rr]);
    }
  });
  return { pts, r };
}

/* ───────────────────────── Animation helpers ───────────────────────── */

/** The smoothed phase colour as a plain clay paint colour (anim.phaseColor is already in 0..1). */
export function phaseClay(a: Anim, out: Color): Color {
  return out.copy(a.phaseColor);
}

/** Same as `phaseClay`, destination first. */
export function phasePaint(out: Color, a: Anim): Color {
  return out.copy(a.phaseColor);
}

/** Gaussian bump centred on 0: exp(−d²·k) (width ~ 1/√k). */
export const gaussBump = (d: number, k = 18): number => Math.exp(-d * d * k);

/** Raised-cosine bump of half-width `w` around d = 0 (exactly 0 outside ±w). */
export function cosBump(d: number, w: number): number {
  const x = Math.abs(d) / w;
  return x >= 1 ? 0 : 0.5 + 0.5 * Math.cos(Math.PI * x);
}

/** Signed shortest angle a − b in (−π, π]. */
export function angDiff(a: number, b: number): number {
  const d = (a - b) % (Math.PI * 2);
  return d > Math.PI ? d - Math.PI * 2 : d < -Math.PI ? d + Math.PI * 2 : d;
}

/** Wrap to [0, 1) (works for the negative flow of the backward pass). */
export const wrap01 = (x: number): number => ((x % 1) + 1) % 1;
/** Alias of `wrap01`. */
export const fract = wrap01;

/** Integer steps with a soft ease between them: balls "hop" rather than glide. */
export function stepEase(x: number, hold = 0.55): number {
  const i = Math.floor(x);
  const f = x - i;
  const t = Math.min(1, Math.max(0, (f - hold) / (1 - hold)));
  return i + t * t * (3 - 2 * t);
}
