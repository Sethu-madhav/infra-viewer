import {
  type BufferGeometry,
  CatmullRomCurve3,
  Color,
  type ColorRepresentation,
  type Curve,
  ExtrudeGeometry,
  LatheGeometry,
  Mesh,
  Shape,
  SphereGeometry,
  TubeGeometry,
  Vector2,
  Vector3,
} from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { CLAY } from '../theme';
import type { Anim, Kit } from '../lib/kit';
import { clayMat } from '../lib/materials';
import { mesh } from '../lib/meshes';

/**
 * Shared Soft 3D pieces for the attention, kernel and norm visuals: rounded pucks and washers
 * (lathed so they shade smoothly), bevelled half-discs, rounded boxes, cream balls, clay pipes and
 * the bone plinth / tray every diorama stands on. Every geometry goes through kit.bag.
 */

/** Must match PHASE_GAIN in lib/kit.ts: anim.phaseColor is the phase colour × this gain. */
const PHASE_GAIN = 1.8;

/** Copies the smoothed phase colour back to paint range (the anim colour is HDR-scaled). */
export function phasePaint(out: Color, a: Anim): Color {
  return out.copy(a.phaseColor).multiplyScalar(1 / PHASE_GAIN);
}

/** Smooth 0..1 bump of half-width `w` around d = 0. */
export function bump(d: number, w: number): number {
  const x = Math.abs(d) / w;
  return x >= 1 ? 0 : 0.5 + 0.5 * Math.cos(Math.PI * x);
}

/** Signed shortest angle a − b in (−π, π]. */
export function angDiff(a: number, b: number): number {
  const d = (a - b) % (Math.PI * 2);
  return d > Math.PI ? d - Math.PI * 2 : d < -Math.PI ? d + Math.PI * 2 : d;
}

/** Positive fractional part (works for the negative flow of the backward pass). */
export const fract = (x: number): number => ((x % 1) + 1) % 1;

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

/** Rounded-edge disc (a clay puck), centred on the origin, axis along Y. */
export function puckGeo(kit: Kit, r: number, h: number, bevel = Math.min(0.1, r * 0.3, h * 0.35)): LatheGeometry {
  const b = Math.max(0.005, Math.min(bevel, r * 0.49, h * 0.49));
  return kit.bag.add(new LatheGeometry(roundedProfile(0, r, -h / 2, h / 2, b, kit.low ? 2 : 4, true), kit.seg(48, 24)));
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

/** Rounded box (pillows, boards, chips). */
export function roundBoxGeo(kit: Kit, w: number, h: number, d: number, radius = Math.min(w, h, d) * 0.2): RoundedBoxGeometry {
  return kit.bag.add(new RoundedBoxGeometry(w, h, d, kit.low ? 1 : 2, Math.min(radius, Math.min(w, h, d) * 0.49)));
}

/** Unit sphere for instanced balls (scale per instance). */
export function ballGeo(kit: Kit): SphereGeometry {
  return kit.bag.add(new SphereGeometry(1, kit.seg(24, 12), kit.seg(16, 8)));
}

/** A solid clay pipe along a curve. */
export function clayPipe(kit: Kit, curve: Curve<Vector3>, radius: number, color: ColorRepresentation, tubular = 48): Mesh {
  return mesh(kit, new TubeGeometry(curve, kit.seg(tubular), radius, kit.seg(10, 6), false), clayMat(kit, color, { roughness: 0.7 }));
}

/** Rounded polyline (corners eased by a centripetal spline) for pipes that turn corners. */
export function bentCurve(points: Vector3[]): CatmullRomCurve3 {
  return new CatmullRomCurve3(points, false, 'centripetal');
}

export const PLINTH_R = 3.0;
/** Top of the bone plinth under every attention diorama (local y). */
export const PLINTH_TOP = -2.25;
/** Top of the coloured tray resting on the plinth. */
export const TRAY_TOP = -2.03;

/**
 * Bone plinth (and optionally a coloured tray on it) at the bottom of the ±blockHalfHeight
 * envelope, so the layer view keeps its spacing. Returns the y the parts should stand on.
 */
export function diorama(kit: Kit, trayColor: ColorRepresentation | null, trayR = 2.75): number {
  const plinth = mesh(kit, puckGeo(kit, PLINTH_R, 0.34, 0.12), clayMat(kit, CLAY.bone, { roughness: 0.85 }), 'plinth');
  plinth.position.y = PLINTH_TOP - 0.17;
  kit.root.add(plinth);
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

export const CREAM = CLAY.cream;
