import { Box3, Matrix4, Vector3, type BufferGeometry, type InstancedMesh, type Material, type Mesh, type Object3D } from 'three';

/**
 * Silhouette framing: place the camera so the projected points of a piece (not its bounding box
 * or bounding sphere) span a set fraction of a stage band and sit centred in it. Used by the
 * module library and the micro-kernel view, which both frame one object between HUD plates.
 *
 * Why not a box fit: fitting the eight corners of a bounding box symmetrically about the view axis
 * under-fills twice over. The corners stick out past the silhouette (a slab seen from 20° shows
 * far less height than its box diagonal), and perspective makes the near-bottom and far-top corners
 * project unevenly, so one side meets the limit and the other stops well short. Measured on the
 * library pieces this gave ≈ 50% of the limiting dimension for a 72% target.
 */

export interface StageBandTans {
  /** Half-extent tangents of the free band. */
  h: number;
  v: number;
  /** View-plane tangent of the band centre relative to the projection centre (positive = up). */
  cy: number;
}

const WORLD_UP = new Vector3(0, 1, 0);

/** Camera basis for a viewing direction (unit vector from target to eye). */
function basis(dir: Vector3): { right: Vector3; up: Vector3 } {
  const right = new Vector3().crossVectors(WORLD_UP, dir).normalize();
  if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
  const up = new Vector3().crossVectors(dir, right).normalize();
  return { right, up };
}

/** Projected extent of `points` seen from `eye` looking along −dir, in view-plane tangents. */
export function projectedTans(points: readonly Vector3[], eye: Vector3, dir: Vector3): { x0: number; x1: number; y0: number; y1: number; minDepth: number } {
  const { right, up } = basis(dir);
  const q = new Vector3();
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  let minDepth = Infinity;
  for (const p of points) {
    q.copy(p).sub(eye);
    const z = -q.dot(dir);
    minDepth = Math.min(minDepth, z);
    if (z <= 1e-6) continue;
    const x = q.dot(right) / z;
    const y = q.dot(up) / z;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  return { x0, x1, y0, y1, minDepth };
}

/**
 * Camera pose (eye, target) along `dir` at which the projection of `points` fills `fill` of the
 * band's limiting dimension and is centred in the band. Iterative (distance and lateral shift),
 * converging in a few steps.
 */
export function frameOnStage(points: readonly Vector3[], dir: Vector3, band: StageBandTans, fill: number): { pos: Vector3; target: Vector3 } | null {
  if (points.length === 0) return null;
  dir = dir.clone().normalize();
  const box = new Box3().setFromPoints(points as Vector3[]);
  const { right, up } = basis(dir);
  const target = box.getCenter(new Vector3());
  const radius = Math.max(1e-3, box.getSize(new Vector3()).length() / 2);
  const wantH = band.h * fill;
  const wantV = band.v * fill;
  const centreY = band.cy;
  let d = Math.max(radius / Math.min(wantH, wantV), radius * 1.5);
  const eye = new Vector3();
  for (let i = 0; i < 24; i++) {
    eye.copy(target).addScaledVector(dir, d);
    const t = projectedTans(points, eye, dir);
    if (t.minDepth <= 1e-3 || !Number.isFinite(t.x0)) {
      d *= 1.6;
      continue;
    }
    const k = Math.max((t.x1 - t.x0) / 2 / wantH, (t.y1 - t.y0) / 2 / wantV);
    const cx = (t.x0 + t.x1) / 2;
    const cy = (t.y0 + t.y1) / 2 - centreY;
    // Move the camera (and its target) sideways so the silhouette centre lands on the band centre;
    // the depth of the target plane converts tangents back to world units.
    target.addScaledVector(right, cx * d).addScaledVector(up, cy * d);
    // Extents scale with 1 / depth; keep every point in front of the camera.
    const nd = Math.max(d * k, d - t.minDepth + radius * 0.05);
    const done = Math.abs(k - 1) < 1e-3 && Math.abs(cx) < 1e-4 && Math.abs(cy) < 1e-4;
    d = nd;
    if (done) break;
  }
  return { pos: target.clone().addScaledVector(dir, d), target };
}

const tmpM = new Matrix4();
const tmpI = new Matrix4();
/** Instances sampled per instanced mesh (evenly strided) when collecting silhouette points. */
const MAX_INSTANCES = 1024;

/** The 26 directions of a cube's faces, edges and corners: extreme vertices along them hug a hull. */
const HULL_DIRS: Vector3[] = [];
for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) HULL_DIRS.push(new Vector3(x, y, z).normalize());

const hullCache = new WeakMap<BufferGeometry, { version: number; pts: Vector3[] }>();
const tmpV = new Vector3();

/**
 * A handful of a geometry's own vertices that hug its convex hull: the extreme vertex along each of
 * 26 directions (exact for boxes, within a few percent for spheres and cylinders). Cached per
 * geometry; falls back to the bounding-box corners when there is no position attribute.
 */
export function hullSample(geo: BufferGeometry): Vector3[] {
  const pos = geo.getAttribute('position');
  const version = pos ? (pos as { version?: number }).version ?? 0 : -1;
  const hit = hullCache.get(geo);
  if (hit && hit.version === version) return hit.pts;
  let pts: Vector3[];
  if (!pos || pos.count === 0) {
    if (!geo.boundingBox) geo.computeBoundingBox();
    const bb = geo.boundingBox;
    pts = [];
    if (bb && !bb.isEmpty()) for (let c = 0; c < 8; c++) pts.push(new Vector3(c & 1 ? bb.max.x : bb.min.x, c & 2 ? bb.max.y : bb.min.y, c & 4 ? bb.max.z : bb.min.z));
  } else {
    const best = HULL_DIRS.map(() => -Infinity);
    const idx = HULL_DIRS.map(() => 0);
    for (let i = 0; i < pos.count; i++) {
      tmpV.fromBufferAttribute(pos, i);
      for (let k = 0; k < HULL_DIRS.length; k++) {
        const d = tmpV.dot(HULL_DIRS[k]!);
        if (d > best[k]!) {
          best[k] = d;
          idx[k] = i;
        }
      }
    }
    pts = [...new Set(idx)].map((i) => new Vector3().fromBufferAttribute(pos, i));
  }
  hullCache.set(geo, { version, pts });
  return pts;
}

/**
 * Silhouette sample of what renders under `root`, in world space: a few hull vertices of every
 * visible mesh (per instance for instanced meshes). Parts are small next to the whole, so this
 * hugs the silhouette far closer than the overall bounding box. Hidden subtrees and meshes whose
 * materials are all invisible (halos, pick targets) are skipped, like visibleBounds.
 */
export function visiblePoints(root: Object3D, out: Vector3[] = []): Vector3[] {
  root.updateWorldMatrix(true, true);
  root.traverseVisible((o) => {
    const m = o as Mesh;
    const geo = m.geometry as BufferGeometry | undefined;
    if (!geo) return;
    const mats: (Material | undefined)[] = Array.isArray(m.material) ? m.material : [m.material];
    if (mats.every((x) => !x || !x.visible)) return;
    const hull = hullSample(geo);
    if (hull.length === 0) return;
    const im = m as InstancedMesh;
    const n = im.isInstancedMesh ? im.count : 1;
    const stride = Math.max(1, Math.ceil(n / MAX_INSTANCES));
    for (let j = 0; j < n; j += stride) {
      // Always include the last instance, which often ends a row or column.
      const k = j + stride >= n ? n - 1 : j;
      if (im.isInstancedMesh) {
        im.getMatrixAt(k, tmpI);
        tmpM.multiplyMatrices(m.matrixWorld, tmpI);
      } else tmpM.copy(m.matrixWorld);
      for (const p of hull) out.push(p.clone().applyMatrix4(tmpM));
    }
  });
  return out;
}

/** Copies of `points` turned about the vertical axis through `axis` at `steps` angles (what a turntable sweeps). */
export function sweptPoints(points: readonly Vector3[], axis: Vector3, steps = 8): Vector3[] {
  const out: Vector3[] = [];
  for (let s = 0; s < steps; s++) {
    const a = (s / steps) * Math.PI * 2;
    const c = Math.cos(a);
    const sn = Math.sin(a);
    for (const p of points) {
      const x = p.x - axis.x;
      const z = p.z - axis.z;
      out.push(new Vector3(axis.x + x * c + z * sn, p.y, axis.z - x * sn + z * c));
    }
  }
  return out;
}

/**
 * Vertical band (canvas px) between a top HUD plate and a bottom one, as laid out right now: the
 * lower edge of the first of `topSel` found, the upper edge of the first of `bottomSel` found
 * (falling back to the timeline, then to fixed reserves).
 */
export function measureHudBand(canvas: HTMLCanvasElement, topSel: string, bottomSel: string | null): { top: number; bottom: number } {
  const c = canvas.getBoundingClientRect();
  const rect = (sel: string | null) => {
    const r = sel ? document.querySelector(sel)?.getBoundingClientRect() : undefined;
    return r && r.height > 0 ? r : undefined;
  };
  const top = rect(topSel)?.bottom ?? c.top + 104;
  const bottom = rect(bottomSel)?.top ?? rect('.lb-timeline')?.top ?? c.bottom - 68;
  return { top: top - c.top, bottom: bottom - c.top };
}
