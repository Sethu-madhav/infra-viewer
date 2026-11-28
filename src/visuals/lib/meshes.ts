import { type BufferGeometry, Mesh, type Material } from 'three';
import type { Kit } from './kit';
import { rimMat } from './materials';

/** Mesh with a tracked geometry; returns the mesh (material tracked by its factory). */
export function mesh(kit: Kit, geo: BufferGeometry, mat: Material, name?: string): Mesh {
  const m = new Mesh(kit.bag.add(geo), mat);
  if (name) m.name = name;
  return m;
}

/**
 * Adds a fresnel rim shell (shares the geometry) as a child of `target`. On the clay stage this is
 * a faint pale edge, so the intensity is kept low regardless of what the caller asks for.
 */
export function rimShell(kit: Kit, target: Mesh, color: string, intensity = 2, power = 2.5, scale = 1.015): Mesh {
  const shell = new Mesh(target.geometry, rimMat(kit, color, Math.min(intensity, 1.2) * 0.5, power + 0.5));
  shell.scale.setScalar(scale);
  shell.renderOrder = 4;
  target.add(shell);
  return shell;
}
