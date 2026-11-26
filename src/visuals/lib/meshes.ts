import { type BufferGeometry, Mesh, type Material } from 'three';
import type { Kit } from './kit';
import { rimMat } from './materials';

/** Mesh with a tracked geometry; returns the mesh (material tracked by its factory). */
export function mesh(kit: Kit, geo: BufferGeometry, mat: Material, name?: string): Mesh {
  const m = new Mesh(kit.bag.add(geo), mat);
  if (name) m.name = name;
  return m;
}

/** Adds an additive fresnel rim shell (shares the geometry) as a child of `target`. */
export function rimShell(kit: Kit, target: Mesh, color: string, intensity = 2, power = 2.5, scale = 1.015): Mesh {
  const shell = new Mesh(target.geometry, rimMat(kit, color, intensity, power));
  shell.scale.setScalar(scale);
  shell.renderOrder = 4;
  target.add(shell);
  return shell;
}
