import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, InstancedMesh, LineSegments, Material, Matrix4, Mesh, MeshPhysicalMaterial, Object3D, Points, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from './theme';
import { createMicroVisual as rmsMicro, createVisual as rmsLayer } from '@/modules/norm/rmsnorm.visual';
import { createMicroVisual as lnMicro, createVisual as lnLayer } from '@/modules/norm/layernorm.visual';
import { createMicroVisual as dytMicro, createVisual as dytLayer } from '@/modules/norm/dyt.visual';
import { NORM_MICRO_GAIN } from './builders/norm';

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
  it('builds rails, mean tick, γ caps and β shims (only where the norm has β); DyT beads ride the tanh plot', () => {
    const cases: [string, Factory, string, boolean][] = [
      ['rms', rmsMicro, 'unit-rails', false],
      ['layer', lnMicro, 'unit-rails', true],
      ['dyt', dytMicro, 'tanh-plates', true],
    ];
    for (const [label, f, rails, beta] of cases) {
      const h = f({}, THEME, ctxFor('micro'));
      expect(im(h, rails).count, `${label} rails`).toBe(2);
      expect(h.object.getObjectByName('out-mean'), `${label} out-mean`).toBeDefined();
      expect(im(h, 'gamma-caps').count, `${label} caps`).toBe(16);
      expect(!!h.object.getObjectByName('beta-shims'), `${label} shims`).toBe(beta);
      expect(!!h.object.getObjectByName('tanh-beads'), `${label} beads`).toBe(label === 'dyt');
      // The rails sit at x̂ = ±1, symmetric about the output board (bars leave the board ±0.05).
      const shelfY = h.object.getObjectByName('norm-y-shelf')!.position.y;
      expect(posAt(h, rails, 0).y - shelfY).toBeCloseTo(shelfY - posAt(h, rails, 1).y, 5);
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

  it('every sculpture builds, animates through all phases and disposes (standalone and in the layer)', () => {
    for (const f of [rmsLayer, lnLayer, dytLayer])
      for (const standalone of [false, true])
        for (const p of [{ placement: 'pre' }, { placement: 'post', qkNorm: true }, { placement: 'sandwich', qkNorm: true, alpha: 4 }] as Params[])
          check(f(p, THEME, ctxFor('layer', standalone ? 'low' : 'high', standalone)), `layer ${standalone}`);
  });
});
