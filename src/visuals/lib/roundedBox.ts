import { BoxGeometry, Vector3 } from 'three';

/**
 * Rounded box with the same constructor as three's examples `RoundedBoxGeometry`, but correct for
 * any proportions. The examples version derives each vertex's corner normal from its position in
 * world units against a half-segment size meant for a unit cube, so long or flat boxes (a 22-unit
 * rail, a wide thin slab) come out squashed, with normals that tilt up at one end and down at the
 * other and shade as a gradient. Here the rounding is computed on a unit box, then each vertex is
 * placed at the inner box corner plus `normal * radius`.
 */
export class RoundedBoxGeometry extends BoxGeometry {
  constructor(width = 1, height = 1, depth = 1, segments = 2, radius = 0.1) {
    // Odd segment count, so a flat strip joins the rounded edges on every face.
    const s = Math.max(1, Math.round(segments)) * 2 + 1;
    super(1, 1, 1, s, s, s);
    Object.assign(this.parameters, { width, height, depth });

    const r = Math.max(1e-4, Math.min(width / 2, height / 2, depth / 2, radius));
    const hx = width / 2 - r;
    const hy = height / 2 - r;
    const hz = depth / 2 - r;
    const pos = this.attributes.position;
    const nor = this.attributes.normal;
    const half = 0.5 / s;
    const n = new Vector3();
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const sx = Math.sign(x);
      const sy = Math.sign(y);
      const sz = Math.sign(z);
      n.set(x - sx * half, y - sy * half, z - sz * half).normalize();
      pos.setXYZ(i, hx * sx + n.x * r, hy * sy + n.y * r, hz * sz + n.z * r);
      nor.setXYZ(i, n.x, n.y, n.z);
    }
    this.computeBoundingBox();
    this.computeBoundingSphere();
  }
}
