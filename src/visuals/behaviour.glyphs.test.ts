import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, Group, InstancedMesh, LineSegments, Material, Matrix4, Mesh, MeshPhysicalMaterial, Object3D, Points, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SimulationResult, SlotId, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from './theme';
import { CLAY_IDLE } from './lib/clay';
import { BETA1, BETA2, DESCENT_STEPS, E2M1, E4M3, E5M2, Q_ANG, Q_SIZE, adafactorBeta, adamMoments, adamStepLen, ballRestY, bowlSurfaceY, haloRadius, SLICE_MIN, sliceWidth, tierHeights, pipeSlots, pipeWork, quantizeCode, railAmax, stageBusy, stageStart } from './builders/glyphs';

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
    expect(ticks).toEqual({ fwd: 15, bwd: 12 }); // fat ticks ≥ 0.05 apart; finer codes merge into the comb
    // Blockwise (DeepSeek-V3) and MXFP8 stay E4M3 in backward: the grid does not coarsen.
    for (const recipe of ['blockwise', 'mxfp8'])
      expect(build('precision', 'fp8', { recipe }, (h) => {
        const f = run(h, 'forward', 0.5, 3);
        const fwd = im(h, 'quant-ticks').count;
        run(h, 'backward', 0.5, 3, 60, f);
        return im(h, 'quant-ticks').count - fwd;
      }), recipe).toBe(0);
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

describe('precision word wall', () => {
  const read = (id: string, p: Params = {}, phase: TrainingPhase = 'forward') =>
    build('precision', id, p, (h) => {
      run(h, phase, 0.5, 0, 3);
      const cells = im(h, 'bit-cells');
      const count = (hex: string) => {
        const want = new Color(hex).getHex();
        let n = 0;
        for (let i = 0; i < cells.count; i++) if (colorAt(cells, i).getHex() === want) n++;
        return n;
      };
      const w = obj<Group>(h, 'word-wall');
      return { n: cells.count, rows: w.userData.rows, cols: w.userData.cols, sign: count(THEME.accent.magenta), exp: count(THEME.accent.gold), man: count(THEME.accent.cyan), idle: count(CLAY_IDLE) };
    });

  it('tile count is the bit count: FP32 4×8, BF16 2×8, FP8 1×8, NVFP4 half a row, fields in IEEE proportions', () => {
    expect(read('fp32', { tf32: false })).toEqual({ n: 32, rows: 4, cols: 8, sign: 1, exp: 8, man: 23, idle: 0 });
    expect(read('bf16')).toEqual({ n: 16, rows: 2, cols: 8, sign: 1, exp: 8, man: 7, idle: 0 });
    expect(read('fp8')).toEqual({ n: 8, rows: 1, cols: 8, sign: 1, exp: 4, man: 3, idle: 0 });
    expect(read('nvfp4')).toEqual({ n: 4, rows: 1, cols: 4, sign: 1, exp: 2, man: 1, idle: 0 });
    // TF32: 13 trailing mantissa tiles truncated (unpainted), 19 of 32 active.
    expect(read('fp32', { tf32: true })).toEqual({ n: 32, rows: 4, cols: 8, sign: 1, exp: 8, man: 10, idle: 13 });
  });

  it('BF16 keeps FP32\'s exponent tiles and cuts only the mantissa', () => {
    const fp32 = read('fp32', { tf32: false }), bf16 = read('bf16');
    expect(bf16.exp).toBe(fp32.exp);
    expect(bf16.man).toBeLessThan(fp32.man / 3);
  });

  it('reads in order: sign top-left, then left to right and down; the wall faces the viewer and never spins', () => {
    build('precision', 'fp32', { tf32: false }, (h) => {
      const cells = im(h, 'bit-cells');
      run(h, 'forward', 0.5, 0, 40);
      const p = (i: number) => (cells.getMatrixAt(i, m4), new Vector3().setFromMatrixPosition(m4));
      for (let i = 1; i < 8; i++) expect(p(i).x).toBeGreaterThan(p(i - 1).x);
      expect(p(8).y).toBeLessThan(p(0).y - 0.15);
      expect(p(8).x).toBeCloseTo(p(0).x, 3);
      expect(scaleAxis(cells, 0, 2)).toBeGreaterThan(0.1); // thick clay tiles: a readable side profile
      expect(obj(h, 'word-wall').rotation.y).toBe(0);
      inEnvelope(partBox(h, 'word-wall'), 'fp32 wall');
      expect(partBox(h, 'word-wall').getSize(new Vector3()).x).toBeLessThan(1.9);
    });
  });

  it('only the hybrid FP8 recipe flips E4M3 → E5M2 in backward; blockwise and MXFP8 stay E4M3', () => {
    expect(read('fp8', { recipe: 'tensorwise' }, 'backward')).toMatchObject({ exp: 5, man: 2 });
    expect(read('fp8', { recipe: 'blockwise' }, 'backward')).toMatchObject({ exp: 4, man: 3 });
    expect(read('fp8', { recipe: 'mxfp8' }, 'backward')).toMatchObject({ exp: 4, man: 3 });
  });

  it('TF32 pulse runs faster than plain FP32; NVFP4 keeps a block-scale tile, the tensor-scale apex and the Hadamard frame', () => {
    const rate = (tf32: boolean) => build('precision', 'fp32', { tf32 }, (h) => obj(h, 'word-wall').userData.waveRate as number);
    expect(rate(true)).toBeGreaterThan(rate(false) * 2);
    expect(build('precision', 'nvfp4', {}, (h) => [has(h, 'block-scale'), has(h, 'tensor-scale'), has(h, 'hadamard-frame'), has(h, 'bf16-cap'), has(h, 'sr-pips')])).toEqual([true, true, true, false, false]);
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

  it('AdamW: gradient arrow only in backward → early sync; m reaches its new value before v; then the ball steps', () => {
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
      const at4 = { step: orb.userData.step, mP: (m.userData.ema - m0) / (m1 - m0), vP: (v.userData.ema - v0) / (v1 - v0) };
      run(h, 'sync', 0.7, K, 5, f);
      return { beadFwd, beadBwd, stepFwd, at4, step: orb.userData.step, beadLate: bead.visible };
    });
    expect(r.beadFwd).toBe(false);
    expect(r.beadBwd).toBe(true);
    expect(r.beadLate).toBe(false);
    expect(r.stepFwd).toBe(0);
    expect(r.at4.step).toBe(0); // the ball waits for m and v
    expect(r.at4.mP).toBeGreaterThan(0.95);
    expect(r.at4.vP).toBeLessThan(0.5);
    expect(r.step).toBeGreaterThan(0.03);
  });

  it('every optimizer walks the ball down the loss dish: distance to the centre falls each step, then re-seeds outward', () => {
    for (const id of POLICY.optimizer) {
      const r = build('optimizer', id, {}, (h) => {
        const orb = obj(h, 'param-orb');
        const f = frame();
        const d: number[] = [];
        for (let k = 8; k <= 12; k++) {
          run(h, 'forward', 0.9, k, 3, f);
          run(h, 'sync', 1, k, 3, f);
          d.push(orb.userData.dist);
        }
        return { d, dish: has(h, 'loss-dish'), trail: im(h, 'step-trail').count };
      });
      expect(r.dish, id).toBe(true);
      expect(r.trail, id).toBe(DESCENT_STEPS);
      for (let i = 1; i < DESCENT_STEPS; i++) expect(r.d[i], `${id} step ${i}`).toBeLessThan(r.d[i - 1] - 1e-3);
      expect(r.d[DESCENT_STEPS], `${id} re-seed`).toBeGreaterThan(r.d[DESCENT_STEPS - 1]); // step 12 starts a new descent on the rim
    }
  });

  it('the loss bowl is concave (depth ≈ 0.4 of its radius) and the ball rests on its slope; trail discs stay visible', () => {
    for (const id of POLICY.optimizer) {
      const r = build('optimizer', id, {}, (h) => {
        const dish = obj<Group>(h, 'loss-dish').userData as { R: number; D: number; y0: number };
        const orb = obj(h, 'param-orb'), trail = im(h, 'step-trail');
        const f = frame();
        const rest: number[] = [];
        let minDisc = Infinity, discs = 0;
        for (let k = 8; k <= 11; k++) {
          run(h, 'sync', 1, k, 3, f);
          const p = orb.position;
          const rr = Math.hypot(p.x, p.z);
          const surf = dish.y0 + dish.D * (rr / dish.R) ** 2;
          // Centre over the surface: the ball radius stretched by the slope (tangent contact).
          const s = (2 * dish.D * rr) / (dish.R * dish.R);
          rest.push((p.y - surf) / Math.sqrt(1 + s * s));
          for (let i = 0; i < trail.userData.shown; i++) {
            discs++;
            minDisc = Math.min(minDisc, trail.userData.discRadius * scaleAxis(trail, i, 0));
          }
        }
        return { ratio: dish.D / dish.R, R: dish.R, rest, minDisc, discs, ballR: (orb.geometry as unknown as { parameters: { radius: number } }).parameters.radius };
      });
      expect(r.ratio, id).toBeGreaterThanOrEqual(0.35);
      expect(r.ratio, id).toBeLessThanOrEqual(0.45);
      if (id !== 'muon') for (const x of r.rest) expect(x, `${id}: ball on the slope`).toBeCloseTo(r.ballR, 3);
      expect(r.R / r.ballR, id).toBeGreaterThanOrEqual(4);
      expect(r.R / r.ballR, id).toBeLessThanOrEqual(5);
      expect(r.discs, id).toBeGreaterThan(0);
      expect(r.minDisc, `${id}: trail disc radius`).toBeGreaterThan(0.05);
    }
    expect(ballRestY(0)).toBeCloseTo(bowlSurfaceY(0) + 0.2, 9);
  });

  it('Muon: the gimbal rings travel with the ball, centred just above it', () => {
    const r = build('optimizer', 'muon', {}, (h) => {
      const g = obj<Group>(h, 'ns-gimbal'), orb = obj(h, 'param-orb');
      const f = frame();
      const d: number[] = [];
      for (const [ph, pt] of [['forward', 0.5], ['sync', 0.5], ['sync', 1]] as const) {
        run(h, ph, pt, 9, 3, f);
        d.push(g.position.distanceTo(orb.position));
      }
      return d;
    });
    for (const x of r) expect(x).toBeLessThan(0.25);
  });

  it('v halo: radius grows with the second moment, and a bigger v shortens the step', () => {
    expect(haloRadius(0.25)).toBeLessThan(haloRadius(0.5));
    expect(haloRadius(0.5)).toBeLessThan(haloRadius(1));
    expect(adamStepLen(0.5, 0.25)).toBeGreaterThan(adamStepLen(0.5, 0.5));
    expect(adamStepLen(0.5, 0.5)).toBeGreaterThan(adamStepLen(0.5, 1));
    // Drawn halo = haloRadius(v̂) of the value it shows.
    const r = build('optimizer', 'adamw', {}, (h) => {
      const v = obj(h, 'moment-v');
      run(h, 'sync', 1, K, 5);
      return { radius: v.userData.radius, vs: v.userData.ema, drawn: v.scale.x * 0.4 };
    });
    expect(r.radius).toBeCloseTo(haloRadius(r.vs * r.vs), 6);
    expect(r.drawn).toBeCloseTo(r.radius, 6);
  });

  it('8-bit Adam: state at a quarter of AdamW\'s volume; m and v snap onto the code grid at requantisation and the block studs flash', () => {
    const vol = (id: string) => build('optimizer', id, {}, (h) => h.object.userData.stateVolume as number);
    expect(vol('adam8bit') / vol('adamw')).toBeCloseTo(0.25, 2);
    const r = build('optimizer', 'adam8bit', {}, (h) => {
      const m = obj(h, 'moment-m'), v = obj(h, 'moment-v');
      const studMat = im(h, 'quant-blocks').material as MeshPhysicalMaterial;
      const f = run(h, 'sync', 0.5, K);
      const mid = { ang: m.userData.angle, c: studMat.color.clone() };
      run(h, 'sync', 0.94, K, 5, f);
      return { mid, snapAng: m.userData.angle, snapEma: m.userData.ema, snapV: v.userData.ema, c: studMat.color.clone(), notches: im(h, 'code-notches').count };
    });
    const q = (2 * Math.PI) / Q_ANG;
    expect(r.notches).toBe(Q_ANG);
    expect(Math.abs(r.snapAng / q - Math.round(r.snapAng / q))).toBeLessThan(1e-6);
    expect(Math.abs(r.snapEma * Q_SIZE - Math.round(r.snapEma * Q_SIZE))).toBeLessThan(1e-6);
    expect(Math.abs(r.snapV * Q_SIZE - Math.round(r.snapV * Q_SIZE))).toBeLessThan(1e-6);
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
    // Stored factors are solid clay; the reconstructed outer product is glass.
    const mats = build('optimizer', 'adafactor', {}, (h) => ({ bars: im(h, 'factor-bars').material as Material, op: im(h, 'outer-product').material as Material }));
    expect(mats.bars.transparent).toBe(false);
    expect(mats.op.transparent).toBe(true);
    expect(mats.op.opacity).toBeLessThan(0.5);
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
    // FlashAttention never stores the core, so selective only drops the norm / activation outputs: clearly
    // below none, still well above full.
    const flash = { kernel: 'flash-attention' };
    const selF = peakOf('recompute-selective', {}, flash);
    expect(selF).toBeLessThan(0.8);
    expect(selF).toBeGreaterThan(peakOf('recompute-full', { checkpointedPct: 100 }, flash) + 0.3);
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

  it('a recomputed layer adds a transient working-buffer bump in backward (one real layer of nLayers)', () => {
    const r = build('recompute', 'recompute-full', { checkpointedPct: 100 }, (h) => {
      const g = obj(h, 'memory-gauge');
      const f = frame();
      let max = 0, bump = 0;
      for (let k = 0; k <= 40; k++) {
        run(h, 'backward', k / 40, 0, 1, f);
        max = Math.max(max, g.userData.level);
        bump = Math.max(bump, g.userData.recompute);
      }
      run(h, 'loss', 0.5, 0, 1, f);
      return { max, bump, loss: g.userData.level, peak: g.userData.peak };
    });
    expect(r.bump).toBeCloseTo(1 / 32, 3); // one whole layer of 32 being re-run
    expect(r.max).toBeGreaterThan(r.loss + 0.02);
    expect(r.max).toBeLessThanOrEqual(r.peak + 1e-9);
  });
});

describe('recompute layer slabs', () => {
  const FLASH = { kernel: 'flash-attention' }, EAGER = { kernel: 'eager-attention' };
  const read = (id: string, p: Params = {}, swap: Partial<Record<SlotId, string>> = FLASH, phase: TrainingPhase = 'loss', phaseT = 0.5) =>
    build('recompute', id, p, (h) => {
      run(h, phase, phaseT, 0, 2);
      const s = im(h, 'activations');
      const plugs = has(h, 'recompute-plugs') ? im(h, 'recompute-plugs') : null;
      return {
        sy: [0, 1, 2, 3, 4, 5].map((i) => scaleAxis(s, i, 1)),
        notch: s.userData.notch as { width: number } | null,
        extruded: s.geometry.type === 'ExtrudeGeometry',
        flat: (s.userData.flat as boolean[]).filter(Boolean).length,
        plug2: plugs ? scaleAxis(plugs, 2, 0) : -1,
        level: obj(h, 'memory-gauge').userData.level as number,
        peak: obj(h, 'memory-gauge').userData.peak as number,
      };
    }, ctxWith('recompute', swap));
  // Layer 2 (centre 2.5/6) is recomputed when the descending gradient front is just above it.
  const REC2 = 1 - (2.5 / 6 + 0.1);

  it('none keeps every layer whole: full slabs, no notch, no slivers', () => {
    for (const swap of [FLASH, EAGER]) {
      const r = read('recompute-none', {}, swap);
      expect(r).toMatchObject({ notch: null, extruded: false, flat: 0, plug2: -1 });
      for (const v of r.sy) expect(v).toBeCloseTo(1, 6);
    }
  });

  it('selective carves a notch out of every layer (with FlashAttention too) and refills it ahead of the gradient', () => {
    for (const swap of [FLASH, EAGER]) {
      const rest = read('recompute-selective', {}, swap);
      expect(rest.extruded, swap.kernel).toBe(true);
      expect(rest.notch!.width, swap.kernel).toBeGreaterThan(0.15);
      expect(rest.flat).toBe(0);
      for (const v of rest.sy) expect(v).toBeCloseTo(1, 6); // the body stays full height
      expect(rest.plug2).toBeLessThan(0.01);
      expect(read('recompute-selective', {}, swap, 'backward', REC2).plug2, swap.kernel).toBeGreaterThan(0.6);
    }
    // The eager core (5as/h) is a bigger bite than the norm / activation outputs alone.
    expect(read('recompute-selective', {}, EAGER).notch!.width).toBeGreaterThan(read('recompute-selective', {}, FLASH).notch!.width);
  });

  it('full flattens checkpointed layers to an input sliver that re-inflates ahead of the gradient', () => {
    const rest = read('recompute-full', { checkpointedPct: 100 });
    expect(rest).toMatchObject({ notch: null, flat: 6 });
    for (const v of rest.sy) expect(v).toBeCloseTo(0.25, 3);
    expect(read('recompute-full', { checkpointedPct: 100 }, FLASH, 'backward', REC2).sy[2]).toBeGreaterThan(0.85);
    expect(read('recompute-full', { checkpointedPct: 50 }).flat).toBe(3);
    expect(read('recompute-full', { checkpointedPct: 0 }).flat).toBe(0);
  });

  it('gauge ordering none > selective > full, both kernels, at the peak and at the loss', () => {
    for (const swap of [FLASH, EAGER]) {
      const none = read('recompute-none', {}, swap), sel = read('recompute-selective', {}, swap), full = read('recompute-full', { checkpointedPct: 100 }, swap);
      expect(none.peak, swap.kernel).toBeGreaterThan(sel.peak);
      expect(sel.peak, swap.kernel).toBeGreaterThan(full.peak);
      expect(none.level, swap.kernel).toBeGreaterThan(sel.level);
      expect(sel.level, swap.kernel).toBeGreaterThan(full.level);
    }
  });

  it('the gauge is a fat column as tall as the layer stack', () => {
    build('recompute', 'recompute-none', {}, (h) => {
      const tube = partBox(h, 'memory-tube').getSize(new Vector3());
      const stack = partBox(h, 'activations').getSize(new Vector3());
      expect(tube.x).toBeGreaterThan(0.3);
      expect(tube.y).toBeGreaterThan(stack.y - 0.05);
    });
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
      const pips = im(h, 'pp-pips');
      const f = run(h, 'forward', 0.03, 0, 30);
      const early = [0, 1, 2, 3].map((i) => scaleAxis(beads, i, 0));
      const pip3 = colorAt(pips, 3);
      run(h, 'forward', 0.5, 0, 30, f);
      const mid = [0, 1, 2, 3].map((i) => scaleAxis(beads, i, 0));
      return { early, mid, dimDelta: dist(pip3, colorAt(pips, 3)), pips: pips.count, pipe: obj(h, 'rank-lattice').userData.pipe };
    });
    expect(r.pipe).toMatchObject({ p: 4, m: 8, slots: 11 });
    expect(r.pipe.bubble).toBeCloseTo(3 / 11, 6);
    expect(r.pips).toBe(4);
    expect(r.early[0]).toBeGreaterThan(0.5);
    expect(r.early[3]).toBeLessThan(0.01);
    for (const s of r.mid) expect(s).toBeGreaterThan(0.99);
    expect(r.dimDelta).toBeGreaterThan(0.05); // the last stage's pip brightens once it starts work
    expect(build('parallelism', 'zero1', { pp: 1 }, (h) => has(h, 'microbatch-beads') || has(h, 'pp-pips'))).toBe(false);
    // Standalone: the full lattice, its stage rows dim instead. Slab layout ((t·ny + p)·nD + d)·3 + k.
    const dim = build('parallelism', 'zero1', { pp: 4 }, (h) => {
      const slabs = im(h, 'zero-slabs');
      const f = run(h, 'forward', 0.03, 0, 30);
      const row3 = colorAt(slabs, 3 * 4 * 3);
      run(h, 'forward', 0.5, 0, 30, f);
      return { d: dist(row3, colorAt(slabs, 3 * 4 * 3)), pips: has(h, 'pp-pips') };
    }, ctxWith('parallelism', {}, null, true));
    expect(dim.d).toBeGreaterThan(0.05);
    expect(dim.pips).toBe(false);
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
    // TP pulses: the cyan TP pips in the layer view, the TP rods of the standalone lattice.
    for (const [part, standalone] of [['tp-pips', false], ['axis-links', true]] as const) {
      const tp = build('parallelism', 'ddp', { tp: 2 }, (h) => {
        const rods = im(h, part);
        const f = frame();
        const cols: number[] = [];
        for (let k = 0; k < 30; k++) {
          run(h, 'forward', k / 30, 0, 1, f);
          cols.push(dist(colorAt(rods, 0), new Color(THEME.accent.cyan)));
        }
        run(h, 'loss', 0.5, 0, 30, f);
        return { n: rods.count, range: spread(cols), loss: dist(colorAt(rods, 0), new Color(THEME.accent.cyan)) };
      }, ctxWith('parallelism', {}, fakeSim(1, 2), standalone));
      if (!standalone) expect(tp.n, part).toBe(2);
      expect(tp.range, part).toBeGreaterThan(0.1);
      expect(tp.loss, part).toBeLessThan(1e-4);
    }
  });

  it('tiers stack weights : grads : optimizer in bytes 2 : 2 : 12, each at least a sliver', () => {
    const [w, g, o] = tierHeights(1.6);
    expect(w / g).toBeCloseTo(1, 6);
    expect(o / w).toBeCloseTo(6, 6);
    expect(w + g + o).toBeCloseTo(1.6, 6);
    const small = tierHeights(0.3);
    expect(Math.min(...small)).toBeGreaterThanOrEqual(0.05 - 1e-9);
    const tiers = build('parallelism', 'ddp', {}, (h) => {
      const slabs = im(h, 'zero-slabs');
      return [0, 1, 2].map((k) => scaleAxis(slabs, k, 1));
    }, ctxWith('parallelism', {}, fakeSim(4)));
    // Drawn heights are the tier heights less a constant gap.
    expect((tiers[2] + 0.03) / (tiers[0] + 0.03)).toBeCloseTo(6, 3);
  });

  it('per-rank stack: DDP > ZeRO-1 (≈ ¼ + ¾/dp) > ZeRO-2 > ZeRO-3; a sharded slice is 1/dp of the brick, with a visible minimum', () => {
    const vol = (id: string, dp: number) => build('parallelism', id, {}, (h) => im(h, 'zero-slabs').userData.rankStackVolume as number, ctxWith('parallelism', {}, fakeSim(dp)));
    for (const dp of [4, 64]) {
      const [v0, v1, v2, v3] = ['ddp', 'zero1', 'zero2', 'zero3'].map((id) => vol(id, dp));
      expect(v1, `dp ${dp}`).toBeLessThan(v0);
      expect(v2, `dp ${dp}`).toBeLessThan(v1);
      expect(v3, `dp ${dp}`).toBeLessThan(v2);
      if (dp === 64) {
        expect(v1 / v0).toBeGreaterThan(0.22);
        expect(v1 / v0).toBeLessThan(0.36); // ZeRO-1 drops ~75% of the stack (the slice minimum keeps a sliver)
        expect(v3 / v0).toBeLessThan(0.15);
      }
    }
    const width = (dp: number) => build('parallelism', 'zero3', {}, (h) => {
      const s = im(h, 'zero-slabs');
      return { shard: s.userData.shardWidth as number, full: s.userData.fullWidth as number, drawn: scaleAxis(s, 2, 0) / 0.92 };
    }, ctxWith('parallelism', {}, fakeSim(dp)));
    for (const dp of [1, 2, 4]) {
      const w = width(dp);
      expect(w.shard, `dp ${dp}`).toBeCloseTo(w.full / dp, 6);
      expect(w.drawn, `dp ${dp}`).toBeCloseTo(w.shard, 6);
    }
    expect(width(1024).shard).toBeCloseTo(SLICE_MIN, 6);
    expect(sliceWidth(1, 8)).toBeCloseTo(1 / 8, 9);
    expect(sliceWidth(1, 1000)).toBe(SLICE_MIN);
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
    ['parallelism', 'zero3', { pp: 4, tp: 2 }, ['zero-slabs', 'microbatch-beads', 'rank-lattice', 'axis-links', 'pp-pips', 'tp-pips']],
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
    expect(activationWeights('selective', 0, false, 32, 8192, 4096, 32)).toBeCloseTo(peak, 9);
    // 34 + 5as/h = 354 per layer; selective keeps 34 − 12 in all 32 layers plus one layer's 12 + 320 working buffer.
    expect(activationWeights('selective', 0, false, 32, 8192, 4096, 32)).toBeCloseTo((32 * 22 + 332) / (32 * 354), 6);
    expect(activationWeights('none', 0, true, 32, 8192, 4096, 32)).toBe(1);
    expect(activationWeights('full', 100, true, 32, 8192, 4096, 32)).toBeCloseTo((32 * 2 + 34) / (32 * 34), 6);
    expect(pipeBubble(1, 8, '1f1b', 1)).toBe(0);
    expect(pipeBubble(4, 8, '1f1b', 1)).toBeCloseTo(3 / 11, 9);
    expect(pipeBubble(4, 8, 'interleaved', 4)).toBeCloseTo(3 / 35, 9);
    expect(pipeBubble(4, 8, 'dualpipe', 1)).toBeCloseTo(1 / 9, 9);
  });
});
