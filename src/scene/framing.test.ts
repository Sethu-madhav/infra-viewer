import { describe, expect, it } from 'vitest';
import { BoxGeometry, Group, InstancedMesh, Matrix4, Mesh, MeshBasicMaterial, PerspectiveCamera, Vector3 } from 'three';
import { frameOnStage, projectedTans, sweptPoints, visiblePoints } from './framing';
import { fitDistance, stageBand, stageOffset } from './CameraRig';

const W = 900;
const H = 600;
const TOP = 102;
const BOT = 464;

function corners(sx: number, sy: number, sz: number, y0 = 0): Vector3[] {
  const out: Vector3[] = [];
  for (let c = 0; c < 8; c++) out.push(new Vector3(((c & 1 ? 1 : -1) * sx) / 2, y0 + (c & 2 ? sy : 0), ((c & 4 ? 1 : -1) * sz) / 2));
  return out;
}

/** Project with a real camera (offset as CameraRig offsets it) and measure in canvas px. */
function screenExtent(points: Vector3[], pos: Vector3, target: Vector3) {
  const cam = new PerspectiveCamera(40, W / H, 0.1, 5000);
  const off = stageOffset(W, H, false, false);
  if (off) cam.setViewOffset(W, H, -off.dx, -off.dy, W, H);
  cam.position.copy(pos);
  cam.lookAt(target);
  cam.updateMatrixWorld();
  cam.updateProjectionMatrix();
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  const v = new Vector3();
  for (const p of points) {
    v.copy(p).project(cam);
    const sx = (v.x * 0.5 + 0.5) * W;
    const sy = (-v.y * 0.5 + 0.5) * H;
    x0 = Math.min(x0, sx);
    x1 = Math.max(x1, sx);
    y0 = Math.min(y0, sy);
    y1 = Math.max(y1, sy);
  }
  return { w: x1 - x0, h: y1 - y0, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
}

describe('frameOnStage', () => {
  const band = stageBand(W, H, false, false, TOP, BOT);
  const dir = new Vector3(0.42, 0.4, 1).normalize();

  it('fills the limiting dimension of the band to the requested fraction, centred in it', () => {
    for (const [sx, sy, sz] of [
      [8, 2, 4],
      [2, 6, 2],
      [12, 1, 12],
      [3, 3, 3],
    ] as const) {
      const pts = corners(sx, sy, sz);
      const f = frameOnStage(pts, dir, band, 0.7)!;
      const e = screenExtent(pts, f.pos, f.target);
      const fillW = e.w / W;
      const fillH = e.h / (BOT - TOP);
      expect(Math.max(fillW, fillH)).toBeCloseTo(0.7, 2);
      expect(fillW).toBeLessThanOrEqual(0.7 + 1e-3);
      expect(fillH).toBeLessThanOrEqual(0.7 + 1e-3);
      expect(e.cx).toBeCloseTo(W / 2, 0);
      expect(e.cy).toBeCloseTo((TOP + BOT) / 2, 0);
    }
  });

  it('fills far more than a symmetric box fit at the same target fraction', () => {
    const pts = corners(8, 2, 4);
    const box = frameOnStage(pts, dir, band, 0.7)!;
    const target = new Vector3(0, 1, 0);
    const d = fitDistance(pts, target, dir, band.h * 0.7, band.v * 0.7);
    const old = screenExtent(pts, target.clone().addScaledVector(dir, d), target);
    const now = screenExtent(pts, box.pos, box.target);
    expect(now.h / (BOT - TOP)).toBeGreaterThan(old.h / (BOT - TOP) + 0.05);
  });

  it('keeps every point in front of the camera', () => {
    const pts = corners(40, 1, 40);
    const f = frameOnStage(pts, new Vector3(0.2, 0.95, 1).normalize(), band, 0.88)!;
    expect(projectedTans(pts, f.pos, f.pos.clone().sub(f.target).normalize()).minDepth).toBeGreaterThan(0);
  });
});

describe('silhouette samples', () => {
  it('samples visible meshes and instances, skipping invisible materials', () => {
    const root = new Group();
    const geo = new BoxGeometry(1, 1, 1);
    const hidden = new MeshBasicMaterial({ visible: false });
    root.add(new Mesh(geo, new MeshBasicMaterial()));
    const halo = new Mesh(geo, hidden);
    halo.scale.setScalar(50);
    root.add(halo);
    const im = new InstancedMesh(geo, new MeshBasicMaterial(), 3);
    for (let i = 0; i < 3; i++) im.setMatrixAt(i, new Matrix4().makeTranslation(10 * i, 0, 0));
    root.add(im);
    const pts = visiblePoints(root);
    expect(pts.length).toBe(8 * 4);
    expect(Math.max(...pts.map((p) => p.x))).toBeCloseTo(20.5);
    expect(Math.max(...pts.map((p) => Math.abs(p.z)))).toBeCloseTo(0.5);
  });

  it('sweeps points round the vertical axis', () => {
    const s = sweptPoints([new Vector3(2, 1, 0)], new Vector3(0, 0, 0), 4);
    expect(s).toHaveLength(4);
    for (const p of s) {
      expect(Math.hypot(p.x, p.z)).toBeCloseTo(2);
      expect(p.y).toBe(1);
    }
  });
});
