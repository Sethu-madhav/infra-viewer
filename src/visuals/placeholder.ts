import { Group, IcosahedronGeometry, Mesh, MeshStandardMaterial } from 'three';
import type { VisualHandle } from '@/core/types';

/** Temporary stand-in used by visual stubs until the procedural library implements them. */
export function placeholderVisual(color: string, radius = 1): VisualHandle {
  const group = new Group();
  const geo = new IcosahedronGeometry(radius, 1);
  const mat = new MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.6, flatShading: true, roughness: 0.3 });
  const mesh = new Mesh(geo, mat);
  group.add(mesh);
  return {
    object: group,
    update(f) {
      mesh.rotation.y = f.time * 0.4;
    },
    dispose() {
      geo.dispose();
      mat.dispose();
    },
    radius,
  };
}
