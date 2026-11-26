import { Curve, Vector3 } from 'three';

/** Curve defined by a function t∈[0,1] → point (build-time only). */
export class FnCurve extends Curve<Vector3> {
  private fn: (t: number, out: Vector3) => Vector3;
  constructor(fn: (t: number, out: Vector3) => Vector3) {
    super();
    this.fn = fn;
  }
  override getPoint(t: number, optionalTarget = new Vector3()): Vector3 {
    return this.fn(t, optionalTarget);
  }
}

/** Helix around Y from y0..y1 with `turns`, radius r(t), phase offset. */
export function helixCurve(r: number | ((t: number) => number), y0: number, y1: number, turns: number, phase = 0): FnCurve {
  return new FnCurve((t, out) => {
    const rr = typeof r === 'number' ? r : r(t);
    const a = phase + t * turns * Math.PI * 2;
    return out.set(Math.cos(a) * rr, y0 + (y1 - y0) * t, Math.sin(a) * rr);
  });
}

/** Smooth arc from a to b lifted along +Y (or along `up`) by `lift`. Cubic Bézier. */
export function arcCurve(a: Vector3, b: Vector3, lift: number, up: Vector3 = new Vector3(0, 1, 0)): FnCurve {
  const c1 = a.clone().lerp(b, 0.25).addScaledVector(up, lift);
  const c2 = a.clone().lerp(b, 0.75).addScaledVector(up, lift);
  const p0 = a.clone();
  const p3 = b.clone();
  return new FnCurve((t, out) => {
    const it = 1 - t;
    const w0 = it * it * it, w1 = 3 * it * it * t, w2 = 3 * it * t * t, w3 = t * t * t;
    return out.set(
      p0.x * w0 + c1.x * w1 + c2.x * w2 + p3.x * w3,
      p0.y * w0 + c1.y * w1 + c2.y * w2 + p3.y * w3,
      p0.z * w0 + c1.z * w1 + c2.z * w2 + p3.z * w3,
    );
  });
}

/** Straight segment. */
export function lineCurve(a: Vector3, b: Vector3): FnCurve {
  const p = a.clone(), q = b.clone();
  return new FnCurve((t, out) => out.copy(p).lerp(q, t));
}

/** Polyline through points (piecewise linear, uniform in segment index). */
export function polyCurve(points: Vector3[]): FnCurve {
  const pts = points.map((p) => p.clone());
  const n = pts.length - 1;
  return new FnCurve((t, out) => {
    const x = Math.min(n - 1e-6, Math.max(0, t * n));
    const i = Math.floor(x);
    return out.copy(pts[i]).lerp(pts[i + 1], x - i);
  });
}
