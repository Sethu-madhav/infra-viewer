import { type BufferGeometry, Mesh, type Material } from 'three';
import type { Kit } from './kit';

/** Mesh with a tracked geometry; returns the mesh (material tracked by its factory). */
export function mesh(kit: Kit, geo: BufferGeometry, mat: Material, name?: string): Mesh {
  const m = new Mesh(kit.bag.add(geo), mat);
  if (name) m.name = name;
  return m;
}
