import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, InstancedMesh, LineSegments, Material, Matrix4, Mesh, MeshPhysicalMaterial, Object3D, Points, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from './theme';
import { createMicroVisual as rmsMicro, createVisual as rmsLayer } from '@/modules/norm/rmsnorm.visual';
import { createMicroVisual as lnMicro, createVisual as lnLayer } from '@/modules/norm/layernorm.visual';
import { createMicroVisual as dytMicro, createVisual as dytLayer } from '@/modules/norm/dyt.visual';
import { NORM_MICRO_GAIN, NORM_MICRO_STEPS } from './builders/norm';

const motion = vi.hoisted(() => ({ reduced: false }));
vi.mock('@/ui/motion', () => ({ reducedMotion: () => motion.reduced, useReducedMotion: () => motion.reduced }));

type Factory = (params: Params, theme: typeof THEME, ctx: VisualBuildContext) => VisualHandle;

const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];
function config(): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: {} }])) as ArchConfig['slots'];
  return {
    version: 1,
    name: 'test',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 },
    slots,
  };
}
const ctxFor = (view: ZoomLevel, quality: 'high' | 'low' = 'high', standalone = false): VisualBuildContext =>
  ({ theme: THEME, view, slot: 'norm', config: config(), sim: null, anchors: LAYER_ANCHORS, quality, standalone }) as VisualBuildContext;

const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];
function frame(): FrameState {
  return {
    time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false,
    severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false,
  };
}
/** Runs `n` frames of `dt` in one phase (step index fixed), so the visual clock reaches n·dt. */
function run(h: VisualHandle, n: number, phase: TrainingPhase = 'forward', dt = 0.1): VisualHandle {
  const f = frame();
  f.dt = dt;
  for (let i = 0; i < n; i++) {
    f.time += dt;
    f.phase = phase;
    f.phaseT = (i + 1) / n;
    h.update?.(f);
  }
  return h;
}
function drive(h: VisualHandle): void {
  const f = frame();
  let n = 0;
  for (const playing of [true, false])
    for (const phase of PHASES)
      for (let k = 0; k < 8; k++) {
        n++;
        f.time += f.dt;
        f.phase = phase;
        f.phaseT = k / 7;
        f.stepIndex = Math.floor(n / 16);
        f.playing = playing;
        f.heatmap = k % 3 === 0;
        h.update?.(f);
      }
}

let disposedGeos: Set<BufferGeometry>;
let disposedMats: Set<Material>;
beforeEach(() => {
  motion.reduced = false;
  disposedGeos = new Set();
  disposedMats = new Set();
  const g = BufferGeometry.prototype.dispose;
  const m = Material.prototype.dispose;
  vi.spyOn(BufferGeometry.prototype, 'dispose').mockImplementation(function (this: BufferGeometry) {
    disposedGeos.add(this);
    g.call(this);
  });
  vi.spyOn(Material.prototype, 'dispose').mockImplementation(function (this: Material) {
    disposedMats.add(this);
    m.call(this);
  });
});
afterEach(() => vi.restoreAllMocks());

/** Drives every phase, checks finiteness and that every geometry / material is disposed. */
function check(h: VisualHandle, label: string): void {
  const geos = new Set<BufferGeometry>(), mats = new Set<Material>();
  drive(h);
  h.object.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh || (o as Points).isPoints || (o as LineSegments).isLineSegments) {
      geos.add(m.geometry);
      for (const mm of Array.isArray(m.material) ? m.material : [m.material]) mats.add(mm);
    }
    if ((o as InstancedMesh).isInstancedMesh) {
      const arr = (o as InstancedMesh).instanceMatrix.array;
      for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) throw new Error(`${label}: NaN in ${o.name}`);
    }
  });
  if (h.object.children.length && (h.object as Object3D).name.includes('micro')) {
    h.object.updateMatrixWorld(true);
    expect(new Box3().setFromObject(h.object).min.y, `${label}: micro floor`).toBeGreaterThanOrEqual(-5.0 - 1e-3);
  }
  h.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material disposed`).toBe(true);
  expect(h.object.children.length, `${label}: cleared`).toBe(0);
}

const im = (h: VisualHandle, name: string) => h.object.getObjectByName(name) as InstancedMesh;
const matrices = (h: VisualHandle, name: string) => Array.from(im(h, name).instanceMatrix.array);
const colors = (h: VisualHandle, name: string) => Array.from(im(h, name).instanceColor!.array);
const posAt = (h: VisualHandle, name: string, i: number) => {
  const m = new Matrix4();
  im(h, name).getMatrixAt(i, m);
  return new Vector3().setFromMatrixPosition(m);
};
/** Signed tops of the x̂ bars relative to the output board (world units). */
const barEnds = (h: VisualHandle) => {
  const shelfY = h.object.getObjectByName('norm-y-shelf')!.position.y;
  const mesh = im(h, 'norm-y');
  const m = new Matrix4(), p = new Vector3(), q = new Vector3();
  const out: number[] = [];
  for (let i = 0; i < mesh.count; i++) {
    mesh.getMatrixAt(i, m);
    p.setFromMatrixPosition(m);
    const hgt = q.setFromMatrixColumn(m, 1).length();
    out.push(p.y >= shelfY ? p.y + hgt / 2 - shelfY : p.y - hgt / 2 - shelfY);
  }
  return out;
};
/** Builds a micro, plays it up to visual time n·0.1 s and reads it. */
function at<T>(f: Factory, p: Params, n: number, read: (h: VisualHandle) => T, phase: TrainingPhase = 'forward'): T {
  const h = run(f(p, THEME, ctxFor('micro')), n, phase);
  const out = read(h);
  h.dispose();
  return out;
}
const LOW = 1; // t = 0.1: gain ≈ lo
const HIGH = Math.round(NORM_MICRO_GAIN.period / 2 / 0.1); // t = period / 2: gain = hi

describe('norm micro: what normalisation does', () => {
  it('builds the spread gauge (one level at 1) or DyT plates (±1), mean tick, γ caps and β shims (only where the norm has β)', () => {
    const cases: [string, Factory, boolean][] = [
      ['rms', rmsMicro, false],
      ['layer', lnMicro, true],
      ['dyt', dytMicro, true],
    ];
    for (const [label, f, beta] of cases) {
      const h = f({}, THEME, ctxFor('micro'));
      expect(h.object.getObjectByName('unit-rails'), `${label}: no ±1 rails`).toBeUndefined();
      expect(h.object.getObjectByName('out-mean'), `${label} out-mean`).toBeDefined();
      expect(im(h, 'gamma-caps').count, `${label} caps`).toBe(16);
      expect(!!h.object.getObjectByName('beta-shims'), `${label} shims`).toBe(beta);
      expect(!!h.object.getObjectByName('tanh-beads'), `${label} beads`).toBe(label === 'dyt');
      expect(!!h.object.getObjectByName('work-x'), `${label} work row`).toBe(label !== 'dyt');
      const shelfY = h.object.getObjectByName('norm-y-shelf')!.position.y;
      if (label === 'dyt') {
        // DyT's plates are true bounds: two walls at ±1, symmetric about the output board.
        expect(im(h, 'tanh-plates').count).toBe(2);
        expect(posAt(h, 'tanh-plates', 0).y - shelfY).toBeCloseTo(shelfY - posAt(h, 'tanh-plates', 1).y, 5);
        expect(h.object.getObjectByName('spread-gauge')).toBeUndefined();
      } else {
        // RMSNorm / LayerNorm: a single level notch at spread 1 above the board, nothing at −1.
        expect(h.object.getObjectByName('tanh-plates')).toBeUndefined();
        expect(im(h, 'spread-gauge').count).toBe(3);
        expect(posAt(h, 'spread-gauge', 1).y).toBeGreaterThan(shelfY);
      }
      check(h, `${label} micro`);
    }
  });

  it('the input gain breathes the raw bars; RMSNorm and LayerNorm outputs hold still, DyT outputs follow it', () => {
    for (const [label, f] of [['rms', rmsMicro], ['layer', lnMicro], ['dyt', dytMicro]] as const) {
      const rawLo = at(f, {}, LOW, (h) => matrices(h, 'raw-x')), rawHi = at(f, {}, HIGH, (h) => matrices(h, 'raw-x'));
      expect(rawHi, `${label} raw breathes`).not.toEqual(rawLo);
      const lo = at(f, {}, LOW, barEnds), hi = at(f, {}, HIGH, barEnds);
      const maxDiff = Math.max(...lo.map((v, i) => Math.abs(v - hi[i])));
      if (label === 'dyt') expect(maxDiff, `${label} outputs follow the gain`).toBeGreaterThan(0.1);
      else expect(maxDiff, `${label} outputs invariant to the gain`).toBeLessThan(1e-3);
    }
  });

  it('RMSNorm keeps the input offset (mean tick above zero), LayerNorm centres it on zero', () => {
    const mean = (f: Factory) =>
      at(f, {}, HIGH, (h) => h.object.getObjectByName('out-mean')!.position.y - (h.object.getObjectByName('norm-y-shelf')!.position.y + 0.05));
    expect(mean(rmsMicro)).toBeGreaterThan(0.05);
    expect(Math.abs(mean(lnMicro))).toBeLessThan(1e-6);
    // The LayerNorm bars straddle the board; RMSNorm's mostly stand up.
    const ln = at(lnMicro, {}, HIGH, barEnds), rms = at(rmsMicro, {}, HIGH, barEnds);
    expect(ln.filter((v) => v < 0).length).toBeGreaterThan(rms.filter((v) => v < 0).length);
  });

  /** World units per value on a shelf, read off its gauge's notch (it sits at value 1). */
  const unitOf = (h: VisualHandle, gauge: string, shelf: string) => posAt(h, gauge, 1).y - h.object.getObjectByName(`${shelf}-shelf`)!.position.y - 0.05;
  /** Signed bar values on a shelf (bars leave the board ±0.05 and are drawn `unit` world units per value). */
  const values = (h: VisualHandle, shelf: string, unit: number) => {
    const shelfY = h.object.getObjectByName(`${shelf}-shelf`)!.position.y;
    const mesh = im(h, shelf);
    const m = new Matrix4(), p = new Vector3(), q = new Vector3();
    return Array.from({ length: mesh.count }, (_, i) => {
      mesh.getMatrixAt(i, m);
      p.setFromMatrixPosition(m);
      const hgt = q.setFromMatrixColumn(m, 1).length();
      return p.y >= shelfY ? (p.y + hgt / 2 - shelfY - 0.05) / unit : (p.y - hgt / 2 - shelfY + 0.05) / unit;
    });
  };
  const meanOf = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  const stdOf = (v: number[]) => Math.sqrt(meanOf(v.map((x) => x * x)) - meanOf(v) ** 2);
  const rmsOf = (v: number[]) => Math.sqrt(meanOf(v.map((x) => x * x)));
  /** Value of the ice mean tick / bar on the work row, and the gauge slider's span (the row's measured spread). */
  const workRead = (h: VisualHandle, tick: string, gauge: string, unit: number) => {
    const shelfY = h.object.getObjectByName('work-x-shelf')!.position.y;
    const ty = h.object.getObjectByName(tick)!.position.y - shelfY;
    const m = new Matrix4();
    im(h, gauge).getMatrixAt(2, m);
    return { mean: ty >= 0 ? (ty - 0.05) / unit : (ty + 0.05) / unit, spread: new Vector3().setFromMatrixColumn(m, 1).length() / unit };
  };

  it('for the same biased input LayerNorm output is centred and RMSNorm output keeps the offset', () => {
    const read = (f: Factory) =>
      at(f, {}, HIGH, (h) => {
        const raw = values(h, 'raw-x', unitOf(h, f === rmsMicro ? 'rms-caliper' : 'var-caliper', 'work-x'));
        return { raw: matrices(h, 'raw-x'), rawMean: meanOf(raw), out: values(h, 'norm-y', unitOf(h, 'spread-gauge', 'norm-y')) };
      });
    const rms = read(rmsMicro), ln = read(lnMicro);
    expect(rms.raw, 'same input').toEqual(ln.raw);
    expect(rms.rawMean, 'input carries a clear positive mean').toBeGreaterThan(0.6);
    expect(Math.abs(meanOf(ln.out)), 'LayerNorm mean(x̂) ≈ 0').toBeLessThan(0.05);
    expect(meanOf(rms.out), 'RMSNorm mean(x̂) stays well above 0').toBeGreaterThan(0.4);
    // The statistic each norm fixes: σ(x̂) = 1 for LayerNorm, RMS(x̂) = 1 for RMSNorm.
    expect(stdOf(ln.out)).toBeCloseTo(1, 1);
    expect(rmsOf(rms.out)).toBeCloseTo(1, 1);
  });

  it('LayerNorm slides by −μ first, then squeezes to unit σ; RMSNorm only squeezes about zero', () => {
    const P = NORM_MICRO_STEPS;
    const n = (c: number) => Math.round((c * P.period) / 0.1);
    const midSlide = n((P.slide[0] + P.slide[1]) / 2), slid = n((P.slide[1] + P.squeeze[0]) / 2), done = n((P.squeeze[1] + 1) / 2);
    const lnAt = (k: number) =>
      at(lnMicro, {}, k, (h) => {
        const u = unitOf(h, 'var-caliper', 'work-x');
        const raw = values(h, 'raw-x', u);
        return { ...workRead(h, 'mean-bar', 'var-caliper', u), mu: meanOf(raw), sigma: stdOf(raw) };
      });
    const a = lnAt(midSlide), b = lnAt(slid), c = lnAt(done);
    // Mid-slide: the μ bar is on its way down, the spread untouched (the squeeze has not started).
    expect(a.mean).toBeGreaterThan(0.1 * a.mu);
    expect(a.mean).toBeLessThan(0.9 * a.mu);
    expect(a.spread / a.sigma).toBeCloseTo(1, 2);
    // Slide done, squeeze not begun: centred on zero at the input's own spread.
    expect(Math.abs(b.mean)).toBeLessThan(1e-3);
    expect(b.spread / b.sigma).toBeCloseTo(1, 2);
    expect(Math.abs(b.sigma - 1)).toBeGreaterThan(0.2); // so the squeeze still has work to do
    // Squeeze done: still centred, unit σ.
    expect(Math.abs(c.mean)).toBeLessThan(1e-3);
    expect(c.spread).toBeCloseTo(1, 2);
    const rmsAt = (k: number) =>
      at(rmsMicro, {}, k, (h) => {
        const u = unitOf(h, 'rms-caliper', 'work-x');
        const raw = values(h, 'raw-x', u);
        return { ...workRead(h, 'kept-mean', 'rms-caliper', u), mu: meanOf(raw), rms: rmsOf(raw) };
      });
    const r1 = rmsAt(slid), r2 = rmsAt(done);
    // RMSNorm holds through the slide window (no −μ), then squeezes: the offset shrinks but survives.
    expect(r1.mean / r1.mu).toBeCloseTo(1, 2);
    expect(r1.spread / r1.rms).toBeCloseTo(1, 2);
    expect(r2.spread).toBeCloseTo(1, 2);
    expect(r2.mean).toBeGreaterThan(0.4);
  });

  it('RMSNorm and LayerNorm do not clamp at ±1: outliers cross the unit level', () => {
    for (const [label, f] of [['rms', rmsMicro], ['layer', lnMicro]] as const) {
      const peak = at(f, {}, HIGH, (h) => Math.max(...values(h, 'norm-y', unitOf(h, 'spread-gauge', 'norm-y')).map(Math.abs)));
      expect(peak, `${label} outliers cross 1`).toBeGreaterThan(1.5);
    }
  });

  it('DyT saturates toward the ±1 plates as the gain or α grows and never crosses them', () => {
    const peak = (alpha: number, n: number) =>
      at(dytMicro, { alpha }, n, (h) => {
        const rail = posAt(h, 'tanh-plates', 0).y - h.object.getObjectByName('norm-y-shelf')!.position.y;
        const ends = barEnds(h);
        for (const e of ends) expect(Math.abs(e)).toBeLessThanOrEqual(rail + 1e-6);
        return Math.max(...ends.map(Math.abs)) / rail;
      });
    expect(peak(0.5, HIGH)).toBeGreaterThan(peak(0.5, LOW));
    expect(peak(4, LOW)).toBeGreaterThan(peak(0.1, LOW) * 3);
    expect(peak(4, HIGH)).toBeGreaterThan(0.95);
    // Beads sit on the plotted curve's range: higher α spreads them further up the plot.
    const beadSpan = (alpha: number) => at(dytMicro, { alpha }, LOW, (h) => {
      const ys = Array.from({ length: im(h, 'tanh-beads').count }, (_, i) => posAt(h, 'tanh-beads', i).y);
      return Math.max(...ys) - Math.min(...ys);
    });
    expect(beadSpan(4)).toBeGreaterThan(beadSpan(0.1));
  });

  it('backward: γ caps, β shims and the DyT curve (α) light up with gradients', () => {
    for (const [label, f, beta] of [['rms', rmsMicro, false], ['layer', lnMicro, true], ['dyt', dytMicro, true]] as const) {
      const fw = at(f, {}, 20, (h) => colors(h, 'gamma-caps'), 'forward');
      const bw = at(f, {}, 20, (h) => colors(h, 'gamma-caps'), 'backward');
      expect(bw, `${label} caps glow`).not.toEqual(fw);
      if (beta) expect(at(f, {}, 20, (h) => colors(h, 'beta-shims'), 'backward'), `${label} shims glow`).not.toEqual(at(f, {}, 20, (h) => colors(h, 'beta-shims'), 'forward'));
    }
    const curve = (phase: TrainingPhase) => at(dytMicro, {}, 20, (h) => ((h.object.getObjectByName('tanh-curve') as Mesh).material as MeshPhysicalMaterial).color.getHex(), phase);
    expect(curve('backward')).not.toBe(curve('forward'));
  });

  it('reduced motion holds the gain at its peak (a static pose)', () => {
    motion.reduced = true;
    for (const f of [rmsMicro, dytMicro]) expect(at(f, {}, HIGH, (h) => matrices(h, 'raw-x'))).toEqual(at(f, {}, LOW, (h) => matrices(h, 'raw-x')));
    expect(at(dytMicro, {}, LOW, barEnds)).toEqual(at(dytMicro, {}, HIGH, barEnds));
  });

  it('every micro builds, animates through all phases and disposes at both qualities and param variants', () => {
    for (const f of [rmsMicro, lnMicro, dytMicro])
      for (const quality of ['high', 'low'] as const)
        for (const p of [{}, { alpha: 4 }, { alpha: 0.1, placement: 'post', qkNorm: true }, { alpha: Number.NaN }] as Params[]) check(f(p, THEME, ctxFor('micro', quality)), `micro ${quality}`);
  });
});

describe('norm layer sculptures', () => {
  it('collars lean toward the backward colour (γ / β / α get gradients) and not in forward', () => {
    const tint = (f: Factory, name: string, phase: TrainingPhase) => {
      const h = run(f({ placement: 'pre' }, THEME, ctxFor('layer')), 20, phase);
      const c = ((h.object.getObjectByName(name) as Mesh).material as MeshPhysicalMaterial).color.getHex();
      h.dispose();
      return c;
    };
    const base = (f: Factory, name: string) => {
      const h = f({ placement: 'pre' }, THEME, ctxFor('layer'));
      const c = ((h.object.getObjectByName(name) as Mesh).material as MeshPhysicalMaterial).color.getHex();
      h.dispose();
      return c;
    };
    for (const [f, name] of [[rmsLayer, 'norm-rings'], [lnLayer, 'norm-rings'], [dytLayer, 'dyt-collar']] as const) {
      expect(tint(f, name, 'forward')).toBe(base(f, name));
      expect(tint(f, name, 'backward')).not.toBe(base(f, name));
    }
  });

  /** Widest radius at the collar's input (bottom) and output (top) edges of the first (attention) collar. */
  const rims = (h: VisualHandle, names: string[]) => {
    h.object.updateMatrixWorld(true);
    const pts: Vector3[] = [];
    const m = new Matrix4(), w = new Matrix4();
    for (const n of names) {
      const o = h.object.getObjectByName(n) as Mesh;
      const pos = o.geometry.getAttribute('position');
      if ((o as InstancedMesh).isInstancedMesh) (o as InstancedMesh).getMatrixAt(0, m);
      else m.identity();
      w.multiplyMatrices(o.matrixWorld, m);
      for (let i = 0; i < pos.count; i++) pts.push(new Vector3().fromBufferAttribute(pos, i).applyMatrix4(w));
    }
    const lo = Math.min(...pts.map((p) => p.y)), hi = Math.max(...pts.map((p) => p.y));
    const r = (p: Vector3) => Math.hypot(p.x, p.z);
    return {
      input: Math.max(...pts.filter((p) => p.y < lo + 0.03).map(r)),
      output: Math.max(...pts.filter((p) => p.y > hi - 0.03).map(r)),
      inner: Math.min(...pts.map(r)),
    };
  };

  it('every collar is a funnel: wider on the input side (below) than on the output side (above)', () => {
    const p = { placement: 'pre' };
    for (const [label, f, names] of [
      ['rms', rmsLayer, ['norm-rings']],
      ['layer', lnLayer, ['norm-rings', 'norm-rings-centre']],
      ['dyt', dytLayer, ['dyt-lip', 'dyt-collar']],
    ] as const) {
      const h = f(p, THEME, ctxFor('layer'));
      const rr = rims(h, [...names]);
      expect(rr.output, `${label} output narrower`).toBeLessThan(rr.input - 0.3);
      h.dispose();
    }
    // LayerNorm's centring plate reaches in toward the axis past its taper; DyT carries no ball.
    const ln = lnLayer(p, THEME, ctxFor('layer'));
    expect(rims(ln, ['norm-rings-centre']).inner).toBeLessThan(rims(ln, ['norm-rings']).inner - 0.3);
    ln.dispose();
    const d = dytLayer(p, THEME, ctxFor('layer'));
    expect(d.object.getObjectByName('norm-balls')).toBeUndefined();
    d.dispose();
  });

  const SA = () => ctxFor('layer', 'high', true);
  const COLLAR_PARTS: Record<string, string[]> = { rms: ['norm-rings'], layer: ['norm-rings', 'norm-rings-centre'], dyt: ['dyt-lip', 'dyt-collar'] };
  const HEROES: [string, Factory][] = [['rms', rmsLayer], ['layer', lnLayer], ['dyt', dytLayer]];
  /** World-space vertices of the named collar parts (instance 0 of instanced parts). */
  const collarPts = (h: VisualHandle, names: string[]) => {
    h.object.updateMatrixWorld(true);
    const pts: Vector3[] = [];
    const m = new Matrix4(), w = new Matrix4();
    for (const n of names) {
      const o = h.object.getObjectByName(n) as Mesh;
      const pos = o.geometry.getAttribute('position');
      if ((o as InstancedMesh).isInstancedMesh) (o as InstancedMesh).getMatrixAt(0, m);
      else m.identity();
      w.multiplyMatrices(o.matrixWorld, m);
      for (let i = 0; i < pos.count; i++) pts.push(new Vector3().fromBufferAttribute(pos, i).applyMatrix4(w));
    }
    return pts;
  };

  it('standalone shows one large hero collar that fills most of the piece', () => {
    for (const [label, f] of HEROES) {
      const h = f({ placement: 'sandwich', qkNorm: true }, THEME, SA());
      const all = new Box3();
      h.object.updateMatrixWorld(true);
      h.object.traverse((o) => {
        if ((o as Mesh).isMesh && o.name !== 'selection-halo') all.expandByObject(o, true);
      });
      const collar = new Box3().setFromPoints(collarPts(h, COLLAR_PARTS[label]));
      const A = all.getSize(new Vector3()), B = collar.getSize(new Vector3());
      expect(B.x / A.x, `${label} collar width share`).toBeGreaterThan(0.8);
      expect(B.y / A.y, `${label} collar height share`).toBeGreaterThan(0.25);
      expect(A.y, `${label} standalone is compact`).toBeLessThan(6);
      expect(h.object.getObjectByName('qk-norm'), `${label}: no QK rings standalone`).toBeUndefined();
      h.dispose();
    }
  });

  it('standalone silhouettes differ in profile, not only colour', () => {
    const BINS = 8, Y0 = -1.0, Y1 = 0.6;
    const profile = (label: string, f: Factory) => {
      const h = f({}, THEME, SA());
      const pts = collarPts(h, COLLAR_PARTS[label]);
      h.dispose();
      return Array.from({ length: BINS }, (_, b) => {
        const lo = Y0 + ((Y1 - Y0) * b) / BINS, hi = Y0 + ((Y1 - Y0) * (b + 1)) / BINS;
        const rs = pts.filter((p) => p.y >= lo && p.y < hi).map((p) => Math.hypot(p.x, p.z));
        return rs.length ? Math.max(...rs) : 0;
      });
    };
    const P = Object.fromEntries(HEROES.map(([l, f]) => [l, profile(l, f)]));
    for (const [a, b] of [['rms', 'layer'], ['rms', 'dyt'], ['layer', 'dyt']])
      expect(Math.max(...P[a].map((v, i) => Math.abs(v - P[b][i]))), `${a} vs ${b}`).toBeGreaterThan(0.3);
    // Each is wider at the input than the output.
    for (const l of ['rms', 'layer', 'dyt']) expect(P[l][0], l).toBeGreaterThan(P[l][BINS - 1] + 0.3);
  });

  it('standalone flow cue: beads uneven and breathing below the collar, rescaled above it', () => {
    /** First position of every bead seen above (y > 0.75) and below (y < −1.2) the collar, from frame `from` on. */
    const sample = (h: VisualHandle, f: FrameState, from: number) => {
      const n = im(h, 'norm-flow').count;
      const up: (Vector3 | null)[] = Array(n).fill(null), down: (Vector3 | null)[] = Array(n).fill(null);
      for (let k = 0; k < 120 && (up.includes(null) || down.includes(null)); k++) {
        f.time += f.dt;
        h.update?.(f);
        for (let i = 0; i < n; i++) {
          const p = posAt(h, 'norm-flow', i);
          if (!up[i] && p.y > 0.75 && k >= from) up[i] = p;
          if (!down[i] && p.y < -1.2 && k >= from) down[i] = p;
        }
      }
      return { up: up as Vector3[], down: down as Vector3[] };
    };
    const read = (f: Factory) => {
      const h = f({}, THEME, SA());
      const fr = frame();
      fr.dt = 0.1;
      const a = sample(h, fr, 0);
      for (let k = 0; k < 23; k++) {
        fr.time += fr.dt;
        h.update?.(fr);
      }
      const b = sample(h, fr, 0);
      h.dispose();
      return { a, b };
    };
    const r = (p: Vector3) => Math.hypot(p.x, p.z);
    const meanX = (ps: Vector3[]) => ps.reduce((s, p) => s + p.x, 0) / ps.length;
    const rms = read(rmsLayer), ln = read(lnLayer), dyt = read(dytLayer);
    for (const [label, x] of [['rms', rms], ['layer', ln], ['dyt', dyt]] as const) {
      const below = x.a.down.map(r);
      expect(Math.max(...below) - Math.min(...below), `${label} uneven input`).toBeGreaterThan(0.2);
      const moved = Math.max(...x.a.down.map((p, i) => p.distanceTo(x.b.down[i])));
      expect(moved, `${label} input breathes`).toBeGreaterThan(0.02);
      const outMoved = Math.max(...x.a.up.map((p, i) => Math.hypot(p.x - x.b.up[i].x, p.z - x.b.up[i].z)));
      if (label === 'dyt') expect(outMoved, 'DyT output follows the gain (per bead, no stats)').toBeGreaterThan(0.01);
      else expect(outMoved, `${label} output holds still`).toBeLessThan(1e-3);
    }
    // Same input offset (+x): LayerNorm re-centres it on the axis, RMSNorm keeps it.
    expect(meanX(rms.a.down)).toBeGreaterThan(0.15);
    expect(Math.abs(meanX(ln.a.up))).toBeLessThan(0.02);
    expect(meanX(rms.a.up)).toBeGreaterThan(0.15);
  });

  it('standalone flow cue holds one pose under reduced motion', () => {
    motion.reduced = true;
    for (const [label, f] of HEROES) {
      const h = f({}, THEME, SA());
      const a = matrices(run(h, 5), 'norm-flow');
      const b = matrices(run(h, 40, 'backward'), 'norm-flow');
      expect(b, label).toEqual(a);
      h.dispose();
    }
  });

  it('every sculpture builds, animates through all phases and disposes (standalone and in the layer)', () => {
    for (const f of [rmsLayer, lnLayer, dytLayer])
      for (const standalone of [false, true])
        for (const p of [{ placement: 'pre' }, { placement: 'post', qkNorm: true }, { placement: 'sandwich', qkNorm: true, alpha: 4 }] as Params[])
          check(f(p, THEME, ctxFor('layer', standalone ? 'low' : 'high', standalone)), `layer ${standalone}`);
  });
});
