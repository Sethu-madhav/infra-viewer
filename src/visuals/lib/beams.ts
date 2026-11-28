import { BufferGeometry, Float32BufferAttribute, Mesh, TubeGeometry, type Curve, type ShaderMaterial, type Vector3 } from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Kit } from './kit';
import { beamMat, type BeamOptions } from './materials';
import { hash01 } from './rng';

export interface TubeBundleOptions {
  radius: number | ((i: number) => number);
  tubular?: number;
  radial?: number;
}

/**
 * Merge many curves into ONE tube geometry (one draw call). Adds per-vertex `aIdx` (curve
 * index) and `aRand` (stable random) attributes for the beam shader. Tracked by the bag.
 * Works with any material, so clay pipes (clayMat) can use it too.
 */
export function tubeBundle(kit: Kit, curves: Curve<Vector3>[], o: TubeBundleOptions): BufferGeometry {
  const tubular = kit.seg(o.tubular ?? 32);
  const radial = kit.seg(o.radial ?? 6, 4);
  if (curves.length === 0) return kit.bag.add(new BufferGeometry());
  const parts: BufferGeometry[] = [];
  curves.forEach((c, i) => {
    const r = typeof o.radius === 'number' ? o.radius : o.radius(i);
    const g = new TubeGeometry(c, tubular, Math.max(0.002, r), radial, false);
    const n = g.attributes.position.count;
    g.setAttribute('aIdx', new Float32BufferAttribute(new Float32Array(n).fill(i), 1));
    g.setAttribute('aRand', new Float32BufferAttribute(new Float32Array(n).fill(hash01(i, 77)), 1));
    parts.push(g);
  });
  const merged = parts.length === 1 ? parts[0] : mergeGeometries(parts, false);
  if (parts.length > 1) for (const p of parts) p.dispose();
  return kit.bag.add(merged ?? new BufferGeometry());
}

/**
 * Bundle of curves rendered as solid clay pipes with painted bands travelling along them (single
 * mesh, see shaders/beam.ts). Opaque and depth-writing, so the pipes cast shadows and sort like the
 * rest of the clay; ghost mode turns transparency back on through SlotVisual. Pipes with per-tube
 * on/off (`active`) opt out of shadows, since the shadow pass cannot see which tubes are off.
 */
export function beamBundle(kit: Kit, curves: Curve<Vector3>[], tube: TubeBundleOptions, beam: BeamOptions): Mesh {
  const geo = tubeBundle(kit, curves, tube);
  const mat: ShaderMaterial = beamMat(kit, beam);
  mat.transparent = false;
  mat.depthWrite = true;
  const mesh = new Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  if (beam.active) mesh.userData.noShadow = true;
  return mesh;
}

/** Writes on/off values into a USE_ACTIVE beam material (`uActive[64]`). */
export function setBeamActive(mesh: Mesh, i: number, v: number): void {
  const mat = mesh.material as { uniforms?: Record<string, { value: unknown }> };
  const arr = mat.uniforms?.uActive?.value as number[] | undefined;
  if (arr && i >= 0 && i < arr.length) arr[i] = v;
}
