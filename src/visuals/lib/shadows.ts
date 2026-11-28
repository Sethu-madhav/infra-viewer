import type { Material, Mesh, Object3D } from 'three';

/**
 * Soft 3D shadows: every solid mesh under `root` casts and receives the key light's shadow.
 * Translucent, depth-less or unlit-overlay parts (frosted shells, beams, particles, halos) neither
 * cast nor receive, so they never stamp hard silhouettes onto the clay. Call once after building;
 * set `userData.noShadow = true` on an object to opt it (and its children) out.
 */
export function enableShadows(root: Object3D): void {
  root.traverse((o) => {
    if (o.userData.noShadow) {
      o.traverse((c) => {
        c.castShadow = false;
        c.receiveShadow = false;
      });
      return;
    }
    const mesh = o as Mesh;
    if (!mesh.isMesh) return;
    const mats = (Array.isArray(mesh.material) ? mesh.material : [mesh.material]) as Material[];
    const solid = mats.every((m) => m && !m.transparent && m.depthWrite && m.visible);
    mesh.castShadow = solid;
    mesh.receiveShadow = solid;
  });
}
