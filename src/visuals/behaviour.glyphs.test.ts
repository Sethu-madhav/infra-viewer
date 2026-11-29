import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, Group, InstancedMesh, LineSegments, Material, Matrix4, Mesh, MeshPhysicalMaterial, Object3D, Points, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SimulationResult, SlotId, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from './theme';
import { BETA1, BETA2, E2M1, E4M3, E5M2, adafactorBeta, adamMoments, pipeSlots, pipeWork, quantizeCode, railAmax, stageBusy, stageStart } from './builders/glyphs';

const motion = vi.hoisted(() => ({ reduced: false }));
vi.mock('@/ui/motion', () => ({ reducedMotion: () => motion.reduced, useReducedMotion: () => motion.reduced }));

type Factory = (params: Params, theme: typeof THEME, ctx: VisualBuildContext) => VisualHandle;
const modules = import.meta.glob<Record<string, unknown>>('../modules/{precision,optimizer,recompute,parallelism}/*.visual.ts', { eager: true });
const glyph = (slot: string, id: string): Factory => {
  const hit = Object.entries(modules).find(([p]) => p.includes(`/${slot}/${id}.visual`));
  if (!hit) throw new Error(`no visual ${slot}/${id}`);
  return hit[1].createVisual as Factory;
};
const POLICY: Record<string, string[]> = {
  precision: ['fp32', 'bf16', 'fp8', 'nvfp4'],
  optimizer: ['adamw', 'adam8bit', 'muon', 'adafactor'],
  recompute: ['recompute-none', 'recompute-selective', 'recompute-full'],
  parallelism: ['ddp', 'zero1', 'zero2', 'zero3'],
};

const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];
function config(): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: s === 'hardware' ? { gpuCount: 256 } : {} }])) as ArchConfig['slots'];
  return {
    version: 1,
    name: 'test',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 },
    slots,
  };
}
/** Minimal sim: the parts of SimulationResult the glyphs read. */
function fakeSim(dp: number, microBatches?: number): SimulationResult {
  return {
    context: {
      cluster: { gpuCount: 64, pricePerHour: 2 },
      parallel: { tp: 1, pp: 1, cp: 1, ep: 1, dp, zeroStage: 1, virtualStages: 1 },
      ...(microBatches ? { derived: { tokensPerStep: 1, microBatchesPerStep: microBatches, totalSteps: 1, nodeCount: 1 } } : {}),
    },
  } as unknown as SimulationResult;
}
function ctxWith(slot: SlotId, swap: Partial<Record<SlotId, string>> = {}, sim: SimulationResult | null = null, standalone = false): VisualBuildContext {
  const ctx = { theme: THEME, view: 'layer', slot, config: config(), sim, anchors: LAYER_ANCHORS, quality: 'high', standalone } as VisualBuildContext;
  for (const [k, id] of Object.entries(swap)) ctx.config.slots[k as SlotId] = { moduleId: id!, params: {} };
  return ctx;
}

const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];
function frame(): FrameState {
  return {
    time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false,
    severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false,
  };
}
/** Runs `frames` frames of one phase at a fixed phaseT and step (playing, so activity settles near 1). */
function run(h: VisualHandle, phase: TrainingPhase, phaseT = 0.5, stepIndex = 0, frames = 60, f = frame()): FrameState {
  for (let i = 0; i < frames; i++) {
    f.time += f.dt;
    f.phase = phase;
    f.phaseT = phaseT;
    f.stepIndex = stepIndex;
    h.update?.(f);
  }
  return f;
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
        h.update?.(f);
      }
}

function collect(root: Object3D) {
  const geos = new Set<BufferGeometry>();
  const mats = new Set<Material>();
  const instanced = new Set<InstancedMesh>();
  root.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh || (o as Points).isPoints || (o as LineSegments).isLineSegments) {
      geos.add(m.geometry);
      for (const mm of Array.isArray(m.material) ? m.material : [m.material]) mats.add(mm);
    }
    if ((o as InstancedMesh).isInstancedMesh) {
      const im = o as InstancedMesh;
      instanced.add(im);
      const arr = im.instanceMatrix.array;
      for (let i = 0; i < im.count * 16; i++) if (!Number.isFinite(arr[i])) throw new Error(`NaN instance matrix in ${im.name}`);
    }
  });
  return { geos, mats, instanced };
}
let disposedGeos: Set<BufferGeometry>;
let disposedMats: Set<Material>;
let disposedInstanced: Set<InstancedMesh>;
beforeEach(() => {
  motion.reduced = false;
  disposedGeos = new Set();
  disposedMats = new Set();
  disposedInstanced = new Set();
  const g = BufferGeometry.prototype.dispose;
  const m = Material.prototype.dispose;
  const im = InstancedMesh.prototype.dispose;
  vi.spyOn(InstancedMesh.prototype, 'dispose').mockImplementation(function (this: InstancedMesh) {
    disposedInstanced.add(this);
    return im.call(this);
  });
  vi.spyOn(BufferGeometry.prototype, 'dispose').mockImplementation(function (this: BufferGeometry) {
    disposedGeos.add(this);
    g.call(this);
  });
  vi.spyOn(Material.prototype, 'dispose').mockImplementation(function (this: Material) {
    disposedMats.add(this);
    m.call(this);
  });
});
afterEach(() => {
  motion.reduced = false;
  vi.restoreAllMocks();
});
/** Drives all four phases (playing and paused), then checks finiteness and full disposal. */
function check(h: VisualHandle, label: string): void {
  const { geos, mats, instanced } = collect(h.object);
  expect(geos.size, label).toBeGreaterThan(0);
  drive(h);
  collect(h.object);
  h.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material ${m.type} disposed`).toBe(true);
  for (const im of instanced) expect(disposedInstanced.has(im), `${label}: InstancedMesh ${im.name} disposed`).toBe(true);
  expect(h.object.children.length, `${label}: cleared`).toBe(0);
}
function build<T>(slot: SlotId, id: string, p: Params, read: (h: VisualHandle) => T, ctx = ctxWith(slot)): T {
  const h = glyph(slot, id)(p, THEME, ctx);
  const out = read(h);
  check(h, `${id} ${JSON.stringify(p)}`);
  return out;
}
const obj = <T extends Object3D = Mesh>(h: VisualHandle, name: string) => h.object.getObjectByName(name) as T;
const im = (h: VisualHandle, name: string) => obj<InstancedMesh>(h, name);
const has = (h: VisualHandle, name: string) => !!h.object.getObjectByName(name);
const m4 = new Matrix4(), v3 = new Vector3();
const scaleAxis = (mesh: InstancedMesh, i: number, axis: 0 | 1 | 2) => {
  mesh.getMatrixAt(i, m4);
  return v3.setFromMatrixColumn(m4, axis).length();
};
const colorAt = (mesh: InstancedMesh, i: number) => {
  const c = new Color();
  mesh.getColorAt(i, c);
  return c;
};
const dist = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b);
const spread = (xs: number[]) => Math.max(...xs) - Math.min(...xs);
/** Local box of one named part (in glyph space). */
function partBox(h: VisualHandle, name: string): Box3 {
  h.object.updateMatrixWorld(true);
  return new Box3().setFromObject(obj(h, name));
}
const inEnvelope = (b: Box3, label: string) => {
  if (b.isEmpty()) return;
  expect(b.min.y, label).toBeGreaterThanOrEqual(-1.2);
  expect(b.max.y, label).toBeLessThanOrEqual(2.38);
  for (const v of [b.min.x, b.max.x, b.min.z, b.max.z]) expect(Math.abs(v), label).toBeLessThanOrEqual(1.38);
};

/* ───────────────────────────── Envelope & lifecycle ───────────────────────────── */

describe('policy glyph envelope, phases and disposal', () => {
  const NEW_PARTS: Record<string, string[]> = {
    precision: ['quant-rail'],
    optimizer: ['param-orb'],
    recompute: ['memory-gauge'],
    parallelism: ['rank-lattice'],
  };
  const variants: Params[] = [
    {},
    { recipe: 'tensorwise', checkpointedPct: 100, tp: 4, pp: 4, virtualStages: 1, nsSteps: 10, factored: false, momentum: true },
    { recipe: 'mxfp8', checkpointedPct: 30, tp: 64, pp: 16, cp: 8, ep: 64, virtualStages: 16, schedule: 'interleaved', blockSize: 64, nsSteps: 1 },
    { recipe: 'blockwise', checkpointedPct: 0, tp: 2, pp: 8, schedule: 'dualpipe', stateDtype: 'bf16', blockSize: 8192 },
  ];
  const sims: (SimulationResult | null)[] = [null, fakeSim(4, 2), fakeSim(1, 64)];
  it('every glyph and every new part stays inside the glyph envelope in all phases, with and without reduced motion', () => {
    for (const [slot, ids] of Object.entries(POLICY))
      for (const id of ids)
        for (const p of variants)
          for (const sim of sims)
            for (const reduced of [false, true]) {
              motion.reduced = reduced;
              const h = glyph(slot, id)(p, THEME, ctxWith(slot as SlotId, { kernel: 'eager-attention' }, sim));
              const f = frame();
              const whole = new Box3();
              const parts = NEW_PARTS[slot].map(() => new Box3());
              for (const phase of PHASES)
                for (let k = 0; k <= 8; k++) {
                  f.time += 0.41;
                  f.phase = phase;
                  f.phaseT = k / 8;
                  f.stepIndex = k * 3;
                  h.update?.(f);
                  h.object.updateMatrixWorld(true);
                  whole.union(new Box3().setFromObject(h.object));
                  NEW_PARTS[slot].forEach((n, i) => parts[i].union(partBox(h, n)));
                }
              const label = `${id} ${JSON.stringify(p).slice(0, 50)} sim=${!!sim} rm=${reduced}`;
              inEnvelope(whole, label);
              parts.forEach((b, i) => inEnvelope(b, `${label} ${NEW_PARTS[slot][i]}`));
              h.dispose();
            }
  });

  it('every glyph runs all four phases and disposes everything (incl. standalone, no sim)', () => {
    for (const [slot, ids] of Object.entries(POLICY))
      for (const id of ids)
        for (const p of [{}, { pp: 4, tp: 2 }, { recipe: 'mxfp8', checkpointedPct: 50 }] as Params[]) {
          check(glyph(slot, id)(p, THEME, ctxWith(slot as SlotId, {}, null, true)), `${id} standalone`);
          check(glyph(slot, id)(p, THEME, ctxWith(slot as SlotId, {}, fakeSim(4, 8))), `${id} sim`);
        }
  });
});

/* ───────────────────────────── Precision ───────────────────────────── */

describe('precision quantiser rail', () => {
  it('quantizeCode rounds to the format grid and saturates', () => {
    expect(quantizeCode(5.3, E4M3)).toBe(5.5); // 8 codes per binade → step 0.5 in [4, 8)
    expect(quantizeCode(5.3, E5M2)).toBe(5); // 4 codes per binade → step 1
    expect(quantizeCode(4.7, E2M1)).toBe(4); // E2M1 codes 0, .5, 1, 1.5, 2, 3, 4, 6
    expect(quantizeCode(5.2, E2M1)).toBe(6);
    expect(quantizeCode(99, E4M3)).toBe(7);
    expect(quantizeCode(-1, E4M3)).toBe(0);
  });

  it('FP8 draws finer E4M3 codes in forward than E5M2 in backward; NVFP4 its 8 E2M1 codes; FP32 only a comb', () => {
    const ticks = build('precision', 'fp8', {}, (h) => {
      const f = run(h, 'forward', 0.5, 3);
      const fwd = im(h, 'quant-ticks').count;
      run(h, 'backward', 0.5, 3, 60, f);
      return { fwd, bwd: im(h, 'quant-ticks').count };
    });
    expect(ticks.fwd).toBeGreaterThan(ticks.bwd);
    expect(ticks).toEqual({ fwd: 23, bwd: 16 });
    expect(build('precision', 'nvfp4', {}, (h) => (run(h, 'forward', 0.5, 2), im(h, 'quant-ticks').count))).toBe(8);
    const fp32 = build('precision', 'fp32', {}, (h) => ({ ticks: has(h, 'quant-ticks'), comb: obj(h, 'quant-comb').visible, w: obj(h, 'quant-comb').scale.x }));
    expect(fp32).toEqual({ ticks: false, comb: true, w: expect.closeTo(1.8, 5) });
    for (const id of POLICY.precision) expect(build('precision', id, {}, (h) => has(h, 'rail-stem') && has(h, 'rail-bar') && has(h, 'quant-rail'))).toBe(true);
  });

  it('tensorwise delayed scaling clips spikes past the amax-history stop; current scaling never clips; MXFP8 stops at a power of two', () => {
    const scan = (recipe: string) =>
      build('precision', 'fp8', { recipe }, (h) => {
        const rail = obj<Group>(h, 'quant-rail');
        let clips = 0, maxOver = 0;
        const stops = new Set<number>();
        const f = frame();
        for (let k = 3; k < 60; k++) {
          run(h, 'forward', 0.5, k, 40, f);
          for (let j = 0; j < 12; j++) {
            run(h, 'forward', 0.5, k, 3, f);
            if (rail.userData.clipped) clips++;
            maxOver = Math.max(maxOver, rail.userData.snapped - rail.userData.stop);
          }
          stops.add(Number(rail.userData.stop.toFixed(4)));
        }
        return { clips, maxOver, stops: [...stops] };
      });
    const tw = scan('tensorwise');
    expect(tw.clips).toBeGreaterThan(0);
    expect(tw.maxOver).toBeLessThanOrEqual(1e-6); // a clipped value saturates at the stop
    expect(scan('blockwise').clips).toBe(0);
    const mx = scan('mxfp8');
    expect(mx.clips).toBe(0);
    for (const s of mx.stops) expect(Number.isInteger(Math.log2(s))).toBe(true);
    // Tensorwise stop = max of the last three amaxes (delayed), not the current one.
    expect(railAmax(10)).not.toBe(Math.max(railAmax(9), railAmax(8), railAmax(7)));
  });

  it('BF16: the FP32 master accumulates sub-ULP updates and the BF16 weight ticks; without a master it never moves', () => {
    const r = build('precision', 'bf16', {}, (h) => {
      const rail = obj<Group>(h, 'quant-rail');
      const weights: number[] = [], masters: number[] = [], none: number[] = [];
      const f = frame();
      for (let k = 0; k < 16; k++) {
        run(h, 'sync', 1, k, 20, f);
        weights.push(rail.userData.weight);
        masters.push(rail.userData.master);
        none.push(rail.userData.noMaster);
        expect(rail.userData.weight).toBe(Math.round(rail.userData.master));
      }
      return { weights, masters, none, parts: has(h, 'master-bead') && has(h, 'bf16-weight') && has(h, 'no-master') };
    });
    expect(r.parts).toBe(true);
    expect(new Set(r.none)).toEqual(new Set([1]));
    expect(new Set(r.weights).size).toBeGreaterThanOrEqual(4);
    for (let k = 1; k < 16; k++) expect(r.masters[k] - r.masters[k - 1]).toBeCloseTo(0.3, 5);
  });
});

/* ───────────────────────────── Optimizer ───────────────────────────── */

describe('optimizer state choreography', () => {
  const K = 6;
  it('Adam moments: m (β₁ = 0.9) tracks faster than v (β₂ = 0.95) from zero init', () => {
    expect(BETA1).toBe(0.9);
    expect(BETA2).toBe(0.95);
    const s = { mx: 0, my: 0, v: 0 };
    adamMoments(0, s);
    const m0 = Math.hypot(s.mx, s.my), v0 = s.v;
    adamMoments(200, s);
    // After one step m holds 10% of a gradient, v 5% of its square: m is further along.
    expect(m0 / Math.hypot(s.mx, s.my)).toBeGreaterThan(v0 / s.v);
  });

  it('AdamW: gradient bead only in backward → early sync; m reaches its new value before v; the orb steps', () => {
    const r = build('optimizer', 'adamw', {}, (h) => {
      const bead = obj(h, 'grad-bead'), m = obj(h, 'moment-m'), v = obj(h, 'moment-v'), orb = obj(h, 'param-orb');
      const f = run(h, 'forward', 0.5, K);
      const beadFwd = bead.visible, stepFwd = orb.userData.step;
      run(h, 'backward', 0.5, K, 30, f);
      const beadBwd = bead.visible;
      run(h, 'sync', 0, K, 5, f);
      const m0 = m.userData.ema, v0 = v.userData.ema;
      run(h, 'sync', 1, K, 5, f);
      const m1 = m.userData.ema, v1 = v.userData.ema;
      run(h, 'sync', 0.4, K, 5, f);
      return { beadFwd, beadBwd, stepFwd, step: orb.userData.step, mP: (m.userData.ema - m0) / (m1 - m0), vP: (v.userData.ema - v0) / (v1 - v0), beadLate: (run(h, 'sync', 0.8, K, 5, f), bead.visible) };
    });
    expect(r.beadFwd).toBe(false);
    expect(r.beadBwd).toBe(true);
    expect(r.beadLate).toBe(false);
    expect(r.stepFwd).toBe(0);
    expect(r.step).toBeGreaterThan(0.01);
    expect(r.mP).toBeGreaterThan(0.95);
    expect(r.vP).toBeLessThan(0.5);
  });

  it('8-bit Adam: moments snap onto the code grid at requantisation and the block studs flash', () => {
    const r = build('optimizer', 'adam8bit', {}, (h) => {
      const m = obj(h, 'moment-m');
      const studMat = im(h, 'quant-blocks').material as MeshPhysicalMaterial;
      const f = run(h, 'sync', 0.5, K);
      const mid = { ang: m.userData.angle, c: studMat.color.clone() };
      run(h, 'sync', 0.92, K, 5, f);
      return { mid, snapAng: m.userData.angle, snapEma: m.userData.ema, c: studMat.color.clone() };
    });
    const q = (2 * Math.PI) / 32;
    expect(Math.abs(r.snapAng / q - Math.round(r.snapAng / q))).toBeLessThan(1e-6);
    expect(Math.abs(r.snapEma * 8 - Math.round(r.snapEma * 8))).toBeLessThan(1e-6);
    expect(Math.abs(r.mid.ang / q - Math.round(r.mid.ang / q))).toBeGreaterThan(1e-4); // mid-glide: off the grid
    expect(dist(r.c, new Color(THEME.accent.amber))).toBeGreaterThan(0.05);
    expect(dist(r.mid.c, new Color(THEME.accent.amber))).toBeLessThan(1e-4);
  });

  it('Muon: momentum columns start unequal and skewed, Newton–Schulz rounds them to equal orthogonal circles', () => {
    const r = build('optimizer', 'muon', { nsSteps: 8 }, (h) => {
      const rings = [0, 1, 2].map((i) => obj(h, `ns-ring-${i}`));
      const normals = () => rings.map((g) => new Vector3(0, 0, 1).applyQuaternion(g.quaternion));
      const maxDot = () => {
        const n = normals();
        return Math.max(Math.abs(n[0].dot(n[1])), Math.abs(n[0].dot(n[2])), Math.abs(n[1].dot(n[2])));
      };
      const f = run(h, 'forward', 0.5, K);
      const fwd = { scales: rings.map((g) => g.scale.x), dot: maxDot() };
      run(h, 'sync', 0.999, K, 5, f);
      return { fwd, end: { scales: rings.map((g) => g.scale.x), dot: maxDot() }, axes: [0, 1, 2].every((i) => has(h, `ns-axis-${i}`)) };
    });
    expect(r.axes).toBe(true);
    expect(spread(r.fwd.scales)).toBeGreaterThan(0.1);
    expect(r.fwd.dot).toBeGreaterThan(0.05);
    expect(spread(r.end.scales)).toBeLessThan(0.01);
    for (const s of r.end.scales) expect(s).toBeCloseTo(1, 2);
    expect(r.end.dot).toBeLessThan(0.01);
  });

  it('Adafactor: β̂₂ = 1 − t^−0.8 and the factor bars ease to the new EMA during sync', () => {
    expect(adafactorBeta(1)).toBe(0);
    expect(adafactorBeta(10)).toBeCloseTo(1 - Math.pow(10, -0.8), 10);
    expect(adafactorBeta(100)).toBeGreaterThan(adafactorBeta(10));
    const r = build('optimizer', 'adafactor', {}, (h) => {
      const bars = im(h, 'factor-bars');
      const f = run(h, 'forward', 0.5, K);
      const a = [0, 1, 2, 3].map((i) => scaleAxis(bars, i, 1));
      run(h, 'sync', 0.05, K, 3, f);
      const b = [0, 1, 2, 3].map((i) => scaleAxis(bars, i, 1));
      run(h, 'sync', 0.9, K, 3, f);
      const c = [0, 1, 2, 3].map((i) => scaleAxis(bars, i, 1));
      return { a, b, c };
    });
    r.a.forEach((x, i) => expect(x).toBeCloseTo(r.b[i], 6)); // held until the update
    expect(r.a.some((x, i) => Math.abs(x - r.c[i]) > 1e-3)).toBe(true);
  });
});

/* ───────────────────────────── Recompute ───────────────────────────── */

describe('recompute memory gauge', () => {
  const peakOf = (id: string, p: Params = {}, swap: Partial<Record<SlotId, string>> = {}) => build('recompute', id, p, (h) => obj(h, 'memory-gauge').userData.peak as number, ctxWith('recompute', swap));
  it('peak memory: none > selective (eager core) > full; full falls with checkpointedPct', () => {
    const eager = { kernel: 'eager-attention' };
    const none = peakOf('recompute-none', {}, eager);
    const sel = peakOf('recompute-selective', {}, eager);
    const full = peakOf('recompute-full', { checkpointedPct: 100 }, eager);
    expect(none).toBeCloseTo(1, 6);
    expect(sel).toBeLessThan(0.7); // 5as/h = 320 ≫ 34: the attention core dominates (Korthikanti 2022)
    expect(full).toBeLessThan(sel);
    const pcts = [0, 40, 80, 100].map((pct) => peakOf('recompute-full', { checkpointedPct: pct }, eager));
    expect(pcts[0]).toBeCloseTo(1, 6);
    for (let i = 1; i < pcts.length; i++) expect(pcts[i]).toBeLessThanOrEqual(pcts[i - 1] + 1e-9);
    // FlashAttention never stores the core, so selective saves almost nothing over none.
    expect(peakOf('recompute-selective', {}, { kernel: 'flash-attention' })).toBeGreaterThan(0.95);
  });

  it('fills in forward, peaks at the loss, drains in backward and is empty in sync', () => {
    for (const [id, p] of [['recompute-none', {}], ['recompute-full', { checkpointedPct: 60 }], ['recompute-selective', {}]] as const) {
      const r = build('recompute', id, p, (h) => {
        const g = obj(h, 'memory-gauge'), fill = obj(h, 'memory-fill');
        const f = run(h, 'forward', 0.02, 0, 2);
        const early = g.userData.level;
        run(h, 'loss', 0.5, 0, 2, f);
        const loss = g.userData.level, fillLoss = fill.scale.y;
        run(h, 'backward', 0.99, 0, 2, f);
        const late = g.userData.level;
        run(h, 'sync', 0.5, 0, 2, f);
        return { early, loss, late, sync: g.userData.level, fillLoss, fillSync: fill.scale.y, peak: g.userData.peak };
      }, ctxWith('recompute', { kernel: 'eager-attention' }));
      expect(r.early, id).toBeLessThan(r.loss);
      expect(r.late, id).toBeLessThan(r.loss * 0.3);
      expect(r.sync, id).toBe(0);
      expect(r.loss, id).toBeLessThanOrEqual(r.peak + 1e-9);
      expect(r.fillLoss, id).toBeGreaterThan(r.fillSync);
    }
  });

  it('a dropped slab adds a transient recompute bump in backward', () => {
    const r = build('recompute', 'recompute-full', { checkpointedPct: 100 }, (h) => {
      const g = obj(h, 'memory-gauge');
      const f = frame();
      let max = 0;
      for (let k = 0; k <= 40; k++) {
        run(h, 'backward', k / 40, 0, 1, f);
        max = Math.max(max, g.userData.level);
      }
      run(h, 'loss', 0.5, 0, 1, f);
      return { max, loss: g.userData.level };
    });
    expect(r.max).toBeGreaterThan(r.loss + 0.05);
  });
});

/* ───────────────────────────── Parallelism ───────────────────────────── */

describe('parallelism comm and pipeline behaviour', () => {
  it('pipeline schedule maths: S = m + p − 1, interleaved v·m, DualPipe from both ends', () => {
    expect(pipeSlots(4, 8, '1f1b', 1)).toBe(11);
    expect(pipeSlots(4, 8, 'interleaved', 2)).toBe(19);
    expect(pipeSlots(4, 8, 'dualpipe', 1)).toBe(9);
    expect(1 - pipeWork(8, 'interleaved', 2) / pipeSlots(4, 8, 'interleaved', 2)).toBeLessThan(1 - pipeWork(8, '1f1b', 1) / pipeSlots(4, 8, '1f1b', 1));
    expect(stageStart(3, 4, '1f1b', false)).toBe(3);
    expect(stageStart(3, 4, '1f1b', true)).toBe(0);
    expect(stageStart(3, 4, 'dualpipe', false)).toBe(0);
    expect(stageBusy(0.5, 3, 8)).toBeLessThan(1e-6);
    expect(stageBusy(5, 3, 8)).toBe(1);
  });

  it('PP > 1: stages wait in the bubble (dimmed, no bead) and a micro-batch bead rides each busy stage', () => {
    // 256 GPUs / pp 4 → dp 64; 512 seqs / 64 = 8 micro-batches → S = 11 slots.
    const r = build('parallelism', 'zero1', { pp: 4 }, (h) => {
      const beads = im(h, 'microbatch-beads');
      const slabs = im(h, 'zero-slabs');
      const f = run(h, 'forward', 0.03, 0, 30);
      const early = [0, 1, 2, 3].map((i) => scaleAxis(beads, i, 0));
      // Slab layout: ((x·ny + y)·nz + z)·3 + k, nx = 1 → row y of DP rank 0 is slab (y·nz)·3.
      const nz = 4;
      const row0 = colorAt(slabs, 0), row3 = colorAt(slabs, 3 * nz * 3);
      run(h, 'forward', 0.5, 0, 30, f);
      const mid = [0, 1, 2, 3].map((i) => scaleAxis(beads, i, 0));
      const row3Mid = colorAt(slabs, 3 * nz * 3);
      return { early, mid, dimDelta: dist(row3, row3Mid), row0, row3, pipe: obj(h, 'rank-lattice').userData.pipe };
    });
    expect(r.pipe).toMatchObject({ p: 4, m: 8, slots: 11 });
    expect(r.pipe.bubble).toBeCloseTo(3 / 11, 6);
    expect(r.early[0]).toBeGreaterThan(0.5);
    expect(r.early[3]).toBeLessThan(0.01);
    for (const s of r.mid) expect(s).toBeGreaterThan(0.99);
    expect(r.dimDelta).toBeGreaterThan(0.05); // the last stage brightens once it starts work
    expect(build('parallelism', 'zero1', { pp: 1 }, (h) => has(h, 'microbatch-beads'))).toBe(false);
  });

  it('uses the sim micro-batch count when there is one', () => {
    const pipe = build('parallelism', 'ddp', { pp: 2 }, (h) => obj(h, 'rank-lattice').userData.pipe, ctxWith('parallelism', {}, fakeSim(4, 3)));
    expect(pipe).toMatchObject({ p: 2, m: 3, slots: 4 });
  });

  const gradHeights = (id: string, phase: TrainingPhase, pt: number, pre?: [TrainingPhase, number]) =>
    build('parallelism', id, {}, (h) => {
      const slabs = im(h, 'zero-slabs');
      const f = frame();
      if (pre) run(h, pre[0], pre[1], 0, 30, f);
      run(h, phase, pt, 0, 30, f);
      return [0, 1, 2, 3].map((z) => scaleAxis(slabs, z * 3 + 1, 1)); // nx = ny = 1, tier 1 = grads
    }, ctxWith('parallelism', {}, fakeSim(4)));
  it('DDP / ZeRO-1: local gradients differ across DP ranks in backward and are equal after the sync all-reduce', () => {
    for (const id of ['ddp', 'zero1']) {
      expect(spread(gradHeights(id, 'backward', 0.95)), id).toBeGreaterThan(0.05);
      expect(spread(gradHeights(id, 'sync', 0.99, ['backward', 0.95])), id).toBeLessThan(1e-6);
    }
  });
  it('ZeRO-2/3: gradients differ only while inflated and are equal once reduce-scattered', () => {
    for (const id of ['zero2', 'zero3']) {
      expect(spread(gradHeights(id, 'backward', 0.5)), id).toBeGreaterThan(0.05);
      expect(spread(gradHeights(id, 'sync', 0.5)), id).toBeLessThan(1e-6);
    }
  });

  it('comm rods: DP rods carry the sync all-reduce for DDP but not for ZeRO-3; TP rods pulse in the passes', () => {
    const dpGlow = (id: string) =>
      build('parallelism', id, {}, (h) => {
        const rods = im(h, 'axis-links');
        run(h, 'sync', 0.25, 0, 30);
        return dist(colorAt(rods, 0), new Color(THEME.accent.gold));
      }, ctxWith('parallelism', {}, fakeSim(4)));
    expect(dpGlow('ddp')).toBeGreaterThan(0.1);
    expect(dpGlow('zero3')).toBeLessThan(1e-4);
    const tp = build('parallelism', 'ddp', { tp: 2 }, (h) => {
      const rods = im(h, 'axis-links');
      const f = frame();
      const cols: number[] = [];
      for (let k = 0; k < 30; k++) {
        run(h, 'forward', k / 30, 0, 1, f);
        cols.push(dist(colorAt(rods, 0), new Color(THEME.accent.cyan)));
      }
      run(h, 'loss', 0.5, 0, 30, f);
      return { range: spread(cols), loss: dist(colorAt(rods, 0), new Color(THEME.accent.cyan)) };
    }, ctxWith('parallelism', {}, fakeSim(1, 2)));
    expect(tp.range).toBeGreaterThan(0.1);
    expect(tp.loss).toBeLessThan(1e-4);
  });
});

/* ───────────────────────────── Reduced motion ───────────────────────────── */

describe('reduced motion holds every new part still', () => {
  /** Snapshot of the named parts' transforms (and instance matrices), for frame-to-frame equality. */
  const snap = (h: VisualHandle, names: string[]) => {
    const out: number[] = [];
    h.object.updateMatrixWorld(true);
    for (const n of names) {
      const o = h.object.getObjectByName(n);
      if (!o) continue;
      out.push(...o.matrixWorld.elements, o.visible ? 1 : 0);
      if ((o as InstancedMesh).isInstancedMesh) out.push(...Array.from((o as InstancedMesh).instanceMatrix.array.slice(0, (o as InstancedMesh).count * 16)));
    }
    return out;
  };
  const CASES: [SlotId, string, Params, string[]][] = [
    ['precision', 'bf16', {}, ['bf16-weight', 'master-bead', 'no-master']],
    ['precision', 'nvfp4', {}, ['quant-bead', 'true-value', 'round-error', 'scale-stop', 'quant-ticks']],
    ['precision', 'fp32', {}, ['quant-bead']],
    ['optimizer', 'adamw', {}, ['moment-m', 'grad-bead', 'param-orb']],
    ['optimizer', 'adam8bit', {}, ['moment-m', 'grad-bead', 'param-orb']],
    ['optimizer', 'muon', {}, ['ns-ring-0', 'ns-ring-1', 'ns-ring-2', 'ns-axis-0', 'ns-pucks']],
    ['optimizer', 'adafactor', {}, ['factor-bars', 'outer-product']],
    ['recompute', 'recompute-full', {}, ['memory-fill', 'activations', 'hourglass-bulbs']],
    ['parallelism', 'zero3', { pp: 4, tp: 2 }, ['zero-slabs', 'microbatch-beads', 'rank-lattice', 'axis-links']],
    ['parallelism', 'ddp', { pp: 2 }, ['zero-slabs', 'microbatch-beads', 'axis-links']],
  ];
  it('static across phases and time within a step', () => {
    for (const [slot, id, p, names] of CASES) {
      motion.reduced = true;
      const r = build(slot, id, p, (h) => {
        const f = run(h, 'forward', 0.1, 4, 5);
        const a = snap(h, names);
        f.time += 7.3;
        run(h, 'backward', 0.8, 4, 5, f);
        const b = snap(h, names);
        run(h, 'sync', 0.4, 4, 5, f);
        return { a, b, c: snap(h, names) };
      });
      expect(r.a.length, id).toBeGreaterThan(0);
      r.a.forEach((x, i) => expect(Math.abs(x - r.b[i]), `${id} [${i}]`).toBeLessThan(1e-6));
      r.a.forEach((x, i) => expect(Math.abs(x - r.c[i]), `${id} [${i}]`).toBeLessThan(1e-6));
    }
  });
  it('poses show the story: Muon orthonormal, recompute at its kept level, ZeRO-3 weights gathered', () => {
    motion.reduced = true;
    const muon = build('optimizer', 'muon', {}, (h) => (run(h, 'forward', 0.2, 1, 3), [0, 1, 2].map((i) => obj(h, `ns-ring-${i}`).scale.x)));
    for (const s of muon) expect(s).toBeCloseTo(1, 1);
    const rec = build('recompute', 'recompute-none', {}, (h) => (run(h, 'sync', 0.5, 0, 3), obj(h, 'memory-gauge').userData.level));
    expect(rec).toBeCloseTo(1, 6);
    const z3 = build('parallelism', 'zero3', {}, (h) => {
      const slabs = im(h, 'zero-slabs');
      run(h, 'sync', 0.9, 0, 30);
      return { w: scaleAxis(slabs, 0, 0), full: slabs.userData.fullWidth * 0.92 };
    }, ctxWith('parallelism', {}, fakeSim(4)));
    expect(z3.w).toBeGreaterThan(z3.full * 0.9);
  });
});

describe('exports the keys read', () => {
  it('activationWeights matches the glyph peak and pipeBubble the glyph bubble', async () => {
    const { activationWeights, pipeBubble } = await import('./builders/glyphs');
    const peak = build('recompute', 'recompute-selective', {}, (h) => obj(h, 'memory-gauge').userData.peak, ctxWith('recompute', { kernel: 'eager-attention' }));
    expect(activationWeights('selective', 0, false, 32, 8192, 4096)).toBeCloseTo(peak, 9);
    expect(activationWeights('selective', 0, false, 32, 8192, 4096)).toBeCloseTo((68 + 320) / (68 + 640), 9);
    expect(activationWeights('none', 0, true, 32, 8192, 4096)).toBe(1);
    expect(pipeBubble(1, 8, '1f1b', 1)).toBe(0);
    expect(pipeBubble(4, 8, '1f1b', 1)).toBeCloseTo(3 / 11, 9);
    expect(pipeBubble(4, 8, 'interleaved', 4)).toBeCloseTo(3 / 35, 9);
    expect(pipeBubble(4, 8, 'dualpipe', 1)).toBeCloseTo(1 / 9, 9);
  });
});
