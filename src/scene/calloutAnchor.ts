import { Box3, Matrix4, Raycaster, Vector3, type InstancedMesh, type Material, type Mesh, type Object3D } from 'three';

/**
 * Meshes of a slot visual that read as solid on screen: visible, not the selection halo, and not
 * a near-invisible pick plane, glass shell or shader effect (beams, particles).
 */
export function solidMeshes(root: Object3D): Mesh[] {
  const out: Mesh[] = [];
  root.traverseVisible((o) => {
    const m = o as Mesh;
    if (!m.isMesh || o.name === 'selection-halo') return;
    const mats: Material[] = Array.isArray(m.material) ? m.material : [m.material];
    const solid = mats.some((mt) => mt.visible && !(mt.transparent && mt.opacity < 0.6) && mt.type !== 'ShaderMaterial');
    if (solid) out.push(m);
  });
  return out;
}

/** World AABB of the solid meshes only (pick planes and halos excluded); empty when there are none. */
export function solidBox(root: Object3D, target = new Box3()): Box3 {
  root.updateWorldMatrix(true, true);
  target.makeEmpty();
  for (const m of solidMeshes(root)) target.expandByObject(m, true);
  return target;
}

const ray = new Raycaster();
const dir = new Vector3();
const im = new Matrix4();

/** First hit along the sight line from `eye` through `to`, or null. */
function cast(meshes: Mesh[], eye: Vector3, to: Vector3) {
  dir.copy(to).sub(eye).normalize();
  ray.set(eye, dir);
  ray.near = 0;
  ray.far = Infinity;
  return ray.intersectObjects(meshes, false)[0] ?? null;
}

/** Points on (or at the heart of) every solid part: sampled vertices, plus each instance's centre. */
function surfaceSamples(meshes: Mesh[], perMesh = 48): Vector3[] {
  const out: Vector3[] = [];
  for (const m of meshes) {
    const inst = m as InstancedMesh;
    if (inst.isInstancedMesh) {
      m.geometry.computeBoundingBox();
      const c = m.geometry.boundingBox!.getCenter(new Vector3());
      const step = Math.max(1, Math.floor(inst.count / perMesh));
      for (let i = 0; i < inst.count; i += step) {
        inst.getMatrixAt(i, im);
        out.push(c.clone().applyMatrix4(im).applyMatrix4(m.matrixWorld));
      }
      continue;
    }
    const pos = m.geometry.getAttribute('position');
    if (!pos) continue;
    const step = Math.max(1, Math.floor(pos.count / perMesh));
    for (let i = 0; i < pos.count; i += step) out.push(new Vector3().fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld));
  }
  return out;
}

/**
 * Where a callout should pin onto a visual (all in world space): the first solid surface the sight
 * line from `eye` to `aim` meets. When that line slips past the module (a ring's hole, a glyph lower
 * than expected after a swap) or another module stands in front (`occluders`), it falls back to the
 * module's visible point that lies nearest the aim as seen from the eye. The point is always on the
 * module itself, on a face the eye can see. Null only when no solid part of it is visible at all.
 */
export function surfacePoint(root: Object3D, aim: Vector3, eye: Vector3, occluders: readonly Object3D[] = []): Vector3 | null {
  root.updateWorldMatrix(true, true);
  const own = solidMeshes(root);
  if (!own.length) return null;
  const mine = new Set<Object3D>(own);
  const all = [...own];
  for (const o of occluders) {
    if (o === root) continue;
    o.updateWorldMatrix(true, true);
    all.push(...solidMeshes(o));
  }
  const seen = (to: Vector3) => {
    const hit = cast(all, eye, to);
    return hit && mine.has(hit.object) ? hit.point.clone() : null;
  };
  const direct = seen(aim);
  if (direct) return direct;
  const want = aim.clone().sub(eye).normalize();
  const ranked = surfaceSamples(own)
    .map((p) => ({ p, cos: p.clone().sub(eye).normalize().dot(want) }))
    .sort((a, b) => b.cos - a.cos);
  for (const { p } of ranked.slice(0, 48)) {
    const hit = seen(p);
    if (hit) return hit;
  }
  return null;
}
