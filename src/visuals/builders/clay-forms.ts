import {
  CapsuleGeometry,
  Color,
  ExtrudeGeometry,
  LatheGeometry,
  Mesh,
  Shape,
  SphereGeometry,
  Vector2,
  type BufferGeometry,
  type ColorRepresentation,
  type MeshPhysicalMaterial,
} from 'three';
import { RoundedBoxGeometry } from '@/visuals/lib/roundedBox';
import type { Anim, Kit } from '../lib/kit';
import { clayMat, type ClayOptions } from '../lib/materials';
import { CLAY } from '../theme';

/**
 * Soft 3D clay kit for the FFN, MoE, embedding, positional-encoding and policy-glyph builders:
 * chunky rounded primitives (boxes, pucks, beans, half discs, balls), plinths and trays, and the
 * small animation helpers they share. Every geometry goes through `kit.bag`; materials come from
 * `clayMat`, so heat FX, ghost mode and disposal work without extra bookkeeping.
 */

/** Darker unpainted clay for idle parts (off experts, dropped activations, empty slots). */
export const CLAY_IDLE = '#cfc8bd';

/** Rounded box centred on the origin. The radius is clamped so thin slabs stay valid. */
export function roundedBoxGeo(kit: Kit, w: number, h: number, d: number, r = 0.08): RoundedBoxGeometry {
  const rr = Math.max(0.005, Math.min(r, w / 2, h / 2, d / 2) * 0.98);
  return kit.bag.add(new RoundedBoxGeometry(w, h, d, kit.low ? 2 : 3, rr));
}

/** Soft-edged puck (axis Y, centred): a lathed profile with a rounded rim, so discs read as clay, not cylinders. */
export function puckGeo(kit: Kit, r: number, h: number, bevel = Math.min(h * 0.45, r * 0.3), phiLength = Math.PI * 2): LatheGeometry {
  const b = Math.max(0.002, Math.min(bevel, h / 2, r));
  const n = kit.low ? 3 : 5;
  const pts: Vector2[] = [new Vector2(0, -h / 2)];
  // Bottom rim arc, then the wall, then the top rim arc (profile runs bottom → top so faces point out).
  for (let i = 0; i <= n; i++) {
    const a = -Math.PI / 2 + (i / n) * (Math.PI / 2);
    pts.push(new Vector2(r - b + Math.cos(a) * b, -h / 2 + b + Math.sin(a) * b));
  }
  for (let i = 0; i <= n; i++) {
    const a = (i / n) * (Math.PI / 2);
    pts.push(new Vector2(r - b + Math.cos(a) * b, h / 2 - b + Math.sin(a) * b));
  }
  pts.push(new Vector2(0, h / 2));
  return kit.bag.add(new LatheGeometry(pts, kit.seg(phiLength < Math.PI * 2 ? 32 : 48, 20), 0, phiLength));
}

/** Upright bean (capsule) standing on y = 0, total height `h`. */
export function beanGeo(kit: Kit, r: number, h: number): CapsuleGeometry {
  const g = kit.bag.add(new CapsuleGeometry(r, Math.max(0.001, h - 2 * r), kit.low ? 3 : 6, kit.seg(16, 10)));
  g.translate(0, h / 2, 0);
  return g;
}

export function ballGeo(kit: Kit, r: number): SphereGeometry {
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

/** A solid clay mesh (geometry already bag-tracked). */
export function clayMesh(kit: Kit, geo: BufferGeometry, color: ColorRepresentation, opts?: ClayOptions, name?: string): Mesh {
  const m = new Mesh(geo, clayMat(kit, color, opts));
  if (name) m.name = name;
  return m;
}

/**
 * White clay for InstancedMesh parts coloured per instance. The emissive base is black so the
 * heatmap tints every instance with the heat colour instead of washing it white.
 */
export function instanceClay(kit: Kit, opts: ClayOptions = {}): MeshPhysicalMaterial {
  return clayMat(kit, '#ffffff', { emissive: '#000000', ...opts });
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

export function topOf(m: Mesh, h: number): number {
  return m.position.y + h / 2;
}

/**
 * Phase colour as a plain clay colour. The kit smooths `phaseColor` in HDR (× 1.8 so the old neon
 * look could bloom); painting clay needs it back in 0..1.
 */
export function phaseClay(a: Anim, out: Color): Color {
  return out.copy(a.phaseColor).multiplyScalar(1 / 1.8);
}

/** Gaussian bump centred on 0 (width ~ 1/sqrt(k)). */
export const bump = (d: number, k = 18): number => Math.exp(-d * d * k);

/** Integer steps with a soft ease between them: balls "hop" rather than glide. */
export function stepEase(x: number, hold = 0.55): number {
  const i = Math.floor(x);
  const f = x - i;
  const t = Math.min(1, Math.max(0, (f - hold) / (1 - hold)));
  return i + t * t * (3 - 2 * t);
}

/** Wrap to [0, 1). */
export const wrap01 = (x: number): number => ((x % 1) + 1) % 1;
