import { Box3, type BufferGeometry, type InstancedMesh, type Material, type Mesh, type Object3D } from 'three';

const tmp = new Box3();

/**
 * World-space bounds of what actually renders under `root`: hidden subtrees and meshes whose
 * materials are all invisible (selection halos, pick targets) are skipped, so a piece is measured
 * by its visible body rather than by the helpers around it.
 */
export function visibleBounds(root: Object3D, out = new Box3()): Box3 {
  out.makeEmpty();
  root.updateWorldMatrix(true, true);
  root.traverseVisible((o) => {
    const m = o as Mesh;
    const geo = m.geometry as BufferGeometry | undefined;
    if (!geo) return;
    const mats: (Material | undefined)[] = Array.isArray(m.material) ? m.material : [m.material];
    if (mats.every((x) => !x || !x.visible)) return;
    let bb: Box3 | null;
    if ((m as InstancedMesh).isInstancedMesh) {
      const im = m as InstancedMesh;
      if (im.count === 0) return;
      im.computeBoundingBox();
      bb = im.boundingBox;
    } else {
      if (!geo.boundingBox) geo.computeBoundingBox();
      bb = geo.boundingBox;
    }
    if (!bb || bb.isEmpty()) return;
    out.union(tmp.copy(bb).applyMatrix4(m.matrixWorld));
  });
  return out;
}
