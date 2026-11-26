import {
  type BufferGeometry,
  Color,
  type ColorRepresentation,
  Euler,
  InstancedBufferAttribute,
  InstancedMesh,
  type Material,
  Matrix4,
  Quaternion,
  Vector3,
} from 'three';
import type { Kit } from './kit';

const _m = new Matrix4();
const _p = new Vector3();
const _q = new Quaternion();
const _s = new Vector3();
const _e = new Euler();
const _c = new Color();

/** InstancedMesh tracked by the kit bag (geometry must be tracked separately). Not frustum culled. */
export function instanced(kit: Kit, geo: BufferGeometry, mat: Material, count: number, name?: string): InstancedMesh {
  const mesh = kit.bag.add(new InstancedMesh(geo, mat, Math.max(1, count)));
  mesh.count = Math.max(0, count);
  mesh.frustumCulled = false;
  if (name) mesh.name = name;
  return mesh;
}

/** Set instance transform from position / euler / scale (no allocation). */
export function setTRS(
  mesh: InstancedMesh,
  i: number,
  x: number,
  y: number,
  z: number,
  rx = 0,
  ry = 0,
  rz = 0,
  sx = 1,
  sy = sx,
  sz = sx,
): void {
  _p.set(x, y, z);
  _q.setFromEuler(_e.set(rx, ry, rz));
  _s.set(sx, sy, sz);
  _m.compose(_p, _q, _s);
  mesh.setMatrixAt(i, _m);
}

/** Set instance transform orienting local +Y along direction (dx,dy,dz). */
export function setAlong(mesh: InstancedMesh, i: number, x: number, y: number, z: number, dx: number, dy: number, dz: number, sx = 1, sy = 1, sz = sx): void {
  _p.set(dx, dy, dz).normalize();
  _q.setFromUnitVectors(_s.set(0, 1, 0), _p);
  _p.set(x, y, z);
  _s.set(sx, sy, sz);
  _m.compose(_p, _q, _s);
  mesh.setMatrixAt(i, _m);
}

/** Set instance colour with HDR intensity (no allocation). */
export function setColor(mesh: InstancedMesh, i: number, c: ColorRepresentation | Color, intensity = 1): void {
  if (c instanceof Color) _c.copy(c);
  else _c.set(c);
  mesh.setColorAt(i, _c.multiplyScalar(intensity));
}

/** Adds a per-instance float attribute (e.g. `aGlow`, `aFreq`) to the mesh geometry. */
export function instanceFloat(mesh: InstancedMesh, name: string, init: number | ((i: number) => number) = 0): InstancedBufferAttribute {
  const n = mesh.instanceMatrix.count;
  const arr = new Float32Array(n);
  for (let i = 0; i < n; i++) arr[i] = typeof init === 'number' ? init : init(i);
  const attr = new InstancedBufferAttribute(arr, 1);
  mesh.geometry.setAttribute(name, attr);
  return attr;
}

/** Mark matrix (and colour) buffers dirty after batch edits. */
export function commit(mesh: InstancedMesh, colors = false): void {
  mesh.instanceMatrix.needsUpdate = true;
  if (colors && mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
}
