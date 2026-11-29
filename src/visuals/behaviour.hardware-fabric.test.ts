import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { BufferGeometry, InstancedMesh, LineSegments, Material, Mesh, Object3D, Points, ShaderMaterial } from 'three';
import type { ArchConfig, FrameState, SimulationResult, TrainingPhase, VisualBuildContext, VisualHandle } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { cloneConfig, DEFAULT_PRESET_ID, presetById } from '@/data/presets';
import { simulate } from '@/engine/simulate';
import { acceleratorById } from '@/data/registries/accelerators';
import { fabricById } from '@/data/registries/fabrics';
import { THEME } from './theme';
import { createVisual as accelVisual } from '@/modules/hardware/accelerator.visual';
import { createVisual as fabricVisual } from '@/modules/fabric/fabric.visual';
import { coolantSpeed, type HbmFillUniforms } from './builders/cluster';
import { congestion, fabricLoad, loadGain, stepWire, type WireState } from './builders/fabric';
import {
  clusterSimKey,
  commDrive,
  commPhaseSeconds,
  deviceDrive,
  dpLaneActivity,
  hbmFillAt,
  laneBalls,
  linkPhaseLoad,
  trafficRates,
} from './lib/hardware';

const motion = vi.hoisted(() => ({ reduced: false }));
vi.mock('@/ui/motion', () => ({ reducedMotion: () => motion.reduced, useReducedMotion: () => motion.reduced }));

const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];

/* ───────────── Real simulations ───────────── */

const BASE = cloneConfig(presetById(DEFAULT_PRESET_ID)!.config); // Llama-3 70B, 4096 H100, TP8 PP4, ZeRO-1, IB NDR
/** 70B on one HGX box: TP8, no DP / PP, so nothing leaves NVLink, and the weights alone overflow HBM. */
function inRack(): ArchConfig {
  const c = cloneConfig(BASE);
  c.slots.hardware.params.gpuCount = 8;
  c.slots.parallelism.params = { ...c.slots.parallelism.params, tp: 8, pp: 1, virtualStages: 1 };
  return c;
}
const SIM = simulate(BASE);
const RACK = simulate(inRack());
/** Copy of a sim with a few fields overridden (the visuals only read them). */
function patched(s: SimulationResult, over: { hfu?: number; powerMW?: number }): SimulationResult {
  return {
    ...s,
    throughput: { ...s.throughput, hfu: over.hfu ?? s.throughput.hfu },
    run: { ...s.run, powerMW: over.powerMW ?? s.run.powerMW },
  };
}

/* ───────────── Helpers (from visuals.test.ts) ───────────── */

function ctxFor(slot: 'hardware' | 'fabric', sim: SimulationResult | null, config: ArchConfig = BASE, quality: 'high' | 'low' = 'high'): VisualBuildContext {
  return { theme: THEME, view: 'cluster', slot, config, sim, anchors: LAYER_ANCHORS, quality };
}

function frame(): FrameState {
  return {
    time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false,
    severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false,
  };
}

/** Steps `n` frames of one phase, phaseT running 0 → 1; calls `each` after every frame. */
function play(h: VisualHandle, f: FrameState, phase: TrainingPhase, n: number, each?: () => void): void {
  for (let i = 0; i < n; i++) {
    f.time += f.dt;
    f.phase = phase;
    f.phaseT = n > 1 ? i / (n - 1) : 0;
    h.update?.(f);
    each?.();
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

/** Runs every phase (playing and paused), checks the scene stays finite, then that disposal frees everything. */
function check(h: VisualHandle, label: string): void {
  const { geos, mats, instanced } = collect(h.object);
  expect(geos.size, label).toBeGreaterThan(0);
  const f = frame();
  for (const playing of [true, false]) {
    f.playing = playing;
    for (const p of PHASES) play(h, f, p, 6);
  }
  collect(h.object);
  h.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material ${m.type} disposed`).toBe(true);
  for (const im of instanced) expect(disposedInstanced.has(im), `${label}: ${im.name} disposed`).toBe(true);
  expect(h.object.children.length, label).toBe(0);
  h.dispose();
}

const accel = (id: string) => acceleratorById(id)!;
const cluster = (id: string, sim: SimulationResult | null, gpuCount = 64, quality: 'high' | 'low' = 'high') =>
  accelVisual({ gpuCount }, THEME, ctxFor('hardware', sim, BASE, quality), accel(id));
const fabric = (id: string, sim: SimulationResult | null, p: Record<string, number> = {}, config: ArchConfig = BASE) =>
  fabricVisual(p, THEME, ctxFor('fabric', sim, config), fabricById(id)!);
const named = (h: VisualHandle, name: string) => {
  const out: Object3D[] = [];
  h.object.traverse((o) => o.name === name && out.push(o));
  return out;
};

/* ───────────── sim → drive signals ───────────── */

describe('hardware drive signals from the simulation', () => {
  it('commPhaseSeconds conserves wire time and puts exposed DP in sync, overlapped DP in backward', () => {
    for (const k of ['tp', 'pp', 'dp'] as const) {
      const s = commPhaseSeconds(SIM, k)!;
      expect(s.forward + s.loss + s.backward + s.sync, k).toBeCloseTo(SIM.comm[k].timeS, 9);
    }
    const dp = commPhaseSeconds(SIM, 'dp')!;
    expect(dp.sync).toBeCloseTo(SIM.comm.dp.exposedS, 9);
    expect(dp.backward).toBeCloseTo(SIM.comm.dp.timeS - SIM.comm.dp.exposedS, 9);
    expect(dp.forward).toBe(0); // ZeRO-1: no forward all-gathers
    expect(commPhaseSeconds(SIM, 'tp')!.sync).toBe(0); // TP lives inside forward / backward
    expect(commPhaseSeconds(null, 'dp')).toBeNull();
    // ZeRO-3 weight all-gathers also run in forward.
    const z3 = { ...SIM, context: { ...SIM.context, parallel: { ...SIM.context.parallel, zeroStage: 3 } } } as SimulationResult;
    expect(commPhaseSeconds(z3, 'dp')!.forward).toBeGreaterThan(0);
  });

  it('link loads: the scale-out fabric surges in sync; an in-rack TP job keeps it silent', () => {
    const out = linkPhaseLoad(commDrive(SIM)!, 'scale-out');
    expect(out.sync).toBeGreaterThan(0.5);
    expect(out.sync).toBeGreaterThan(out.forward * 5);
    const rack = commDrive(RACK)!;
    expect(linkPhaseLoad(rack, 'scale-out')).toEqual({ forward: 0, loss: 0, backward: 0, sync: 0 });
    expect(linkPhaseLoad(rack, 'scale-up').forward).toBeGreaterThan(0.1);
    for (const p of PHASES) for (const v of Object.values(commDrive(SIM)!.busy)) expect(v[p]).toBeGreaterThanOrEqual(0), expect(v[p]).toBeLessThanOrEqual(1);
    expect(fabricLoad({ sim: null }, 'scale-out').sync).toBe(1); // library fallback: sync surge
  });

  it('deviceDrive reads HFU, HBM and power from the sim, with a fallback without one', () => {
    const d = deviceDrive(SIM, 700, 8);
    expect(d.fromSim).toBe(true);
    expect(d.memStatic + d.memAct).toBeCloseTo(SIM.memory.total / SIM.memory.capacity, 6);
    expect(d.oom).toBe(false);
    expect(d.watts).toBeGreaterThan(300);
    expect(d.watts).toBeLessThan(700); // average draw below TDP
    expect(deviceDrive(patched(SIM, { hfu: 0.1 }), 700).dutyCompute).toBeLessThan(d.dutyCompute);
    expect(deviceDrive(patched(SIM, { powerMW: SIM.run.powerMW * 2 }), 700).watts).toBeCloseTo(d.watts * 2, 6);
    expect(d.scaleUp.forward).toBeGreaterThan(0);
    expect(d.scaleUp.sync).toBe(0);
    const r = deviceDrive(RACK, 700, 8);
    expect(r.oom).toBe(true);
    expect(r.memStatic + r.memAct).toBeGreaterThan(1);
    const fb = deviceDrive(null, 1000, 8);
    expect(fb.fromSim).toBe(false);
    expect(fb.watts).toBe(800);
    expect(fb.scaleUp.forward).toBeGreaterThan(deviceDrive(null, 1000, 1).scaleUp.forward);
  });

  it('hbmFillAt: activations fill through forward, peak at the loss, drain through backward', () => {
    const d = deviceDrive(SIM, 700, 8);
    expect(hbmFillAt(d, 'forward', 0)).toBeCloseTo(d.memStatic, 9);
    expect(hbmFillAt(d, 'forward', 0.5)).toBeGreaterThan(hbmFillAt(d, 'forward', 0));
    expect(hbmFillAt(d, 'loss', 0.5)).toBeCloseTo(d.memStatic + d.memAct, 9);
    expect(hbmFillAt(d, 'backward', 0.5)).toBeLessThan(hbmFillAt(d, 'loss', 0));
    expect(hbmFillAt(d, 'sync', 0.5)).toBeCloseTo(d.memStatic, 9);
  });

  it('clusterSimKey changes with the numbers the cluster bakes in, and is stable otherwise', () => {
    expect(clusterSimKey(null)).toBe('nosim');
    expect(clusterSimKey(SIM)).toBe(clusterSimKey(simulate(BASE)));
    expect(clusterSimKey(SIM)).not.toBe(clusterSimKey(RACK));
    expect(clusterSimKey(patched(SIM, { hfu: 0.1 }))).not.toBe(clusterSimKey(SIM));
  });
});

/* ───────────── ClusterTraffic rates ───────────── */

describe('cluster traffic rates', () => {
  it('ball speed ∝ achieved bandwidth: NVLink TP lanes outrun the IB DP lane', () => {
    const r = trafficRates(SIM)!;
    expect(r.speed.tp).toBeGreaterThan(r.speed.dp);
    for (const k of ['tp', 'pp', 'dp', 'ep', 'cp'] as const) expect(r.speed[k]).toBeGreaterThanOrEqual(0.35), expect(r.speed[k]).toBeLessThanOrEqual(2.5);
    expect(r.speed.ep).toBe(1); // not running: neutral
    expect(trafficRates(null)).toBeNull();
  });

  it('laneBalls: none when idle, at least one while running, all when saturated', () => {
    expect(laneBalls(0, 6)).toBe(0);
    expect(laneBalls(0.01, 6)).toBe(1);
    expect(laneBalls(0.25, 6)).toBe(3);
    expect(laneBalls(1, 6)).toBe(6);
    expect(laneBalls(5, 6)).toBe(6);
  });

  it('DP lanes: overlapped with backward and exposed in sync (ZeRO-1); ZeRO-3 also gathers in forward', () => {
    const r = trafficRates(SIM)!;
    expect(dpLaneActivity('forward', 1, r)).toBe(0);
    expect(dpLaneActivity('backward', 1, r)).toBe(1);
    expect(dpLaneActivity('sync', 1, r)).toBe(1);
    expect(dpLaneActivity('forward', 0, null)).toBe(0);
    expect(dpLaneActivity('backward', 0, null)).toBe(1);
    expect(dpLaneActivity('sync', 0, null)).toBe(1);
    expect(dpLaneActivity('forward', 3, null)).toBe(1);
    // No DP at all (in-rack job): the lane never runs.
    const rack = trafficRates(RACK)!;
    for (const p of PHASES) expect(dpLaneActivity(p, 1, rack)).toBe(0);
  });
});

/* ───────────── Accelerator sculpture ───────────── */

describe('accelerator cluster behaviour', () => {
  const hbmOf = (h: VisualHandle) => {
    const m = named(h, 'hbm-stacks')[0] as InstancedMesh;
    return { mesh: m, u: (m.material as Material).userData.hbmFill as HbmFillUniforms };
  };

  it('HBM stacks are fill gauges: aLevel attribute, fill rises through forward and drains in backward', () => {
    for (const id of ['h100', 'gb300-nvl72', 'mi300x', 'tpu-v5p']) {
      const h = cluster(id, SIM);
      const { mesh, u } = hbmOf(h);
      expect(mesh.geometry.getAttribute('aLevel'), id).toBeDefined();
      expect(u, id).toBeDefined();
      const f = frame();
      play(h, f, 'forward', 1);
      const start = u.uLbFill.value;
      play(h, f, 'loss', 4);
      const peak = u.uLbFill.value;
      play(h, f, 'backward', 30);
      const end = u.uLbFill.value;
      expect(peak, id).toBeGreaterThan(start + 0.1);
      expect(end, id).toBeLessThan(peak - 0.1);
      expect(peak, id).toBeCloseTo(SIM.memory.total / SIM.memory.capacity, 2);
      expect(u.uLbOver.value, id).toBe(0);
      check(h, id);
    }
  });

  it('HBM turns coral past capacity (OOM) and holds the peak under reduced motion', () => {
    const h = cluster('h100', RACK, 8);
    const { u } = hbmOf(h);
    const f = frame();
    play(h, f, 'loss', 3);
    expect(u.uLbFill.value).toBe(1);
    expect(u.uLbOver.value).toBeGreaterThan(0.4);
    check(h, 'oom');

    motion.reduced = true;
    const s = cluster('h100', SIM);
    const su = hbmOf(s).u;
    const g = frame();
    play(s, g, 'forward', 3);
    expect(su.uLbFill.value).toBeCloseTo(SIM.memory.total / SIM.memory.capacity, 2);
    check(s, 'reduced');
  });

  it('die lift duty follows HFU', () => {
    const liftedShare = (sim: SimulationResult) => {
      const h = cluster('h100', sim, 8);
      const dies = named(h, 'gpu-dies')[0] as InstancedMesh;
      const base = Float32Array.from({ length: dies.count }, (_, i) => dies.instanceMatrix.array[i * 16 + 13]);
      let up = 0, n = 0;
      const f = frame();
      play(h, f, 'forward', 30); // settle activity
      play(h, f, 'forward', 240, () => {
        for (let i = 0; i < dies.count; i++, n++) if (dies.instanceMatrix.array[i * 16 + 13] > base[i] + 1e-4) up++;
      });
      check(h, 'duty');
      return up / n;
    };
    const busy = liftedShare(patched(SIM, { hfu: 0.9 }));
    const idle = liftedShare(patched(SIM, { hfu: 0.08 }));
    expect(busy).toBeGreaterThan(idle * 2);
    expect(idle).toBeGreaterThan(0);
  });

  it('coolant bands run at a speed ∝ power draw; the return header runs backwards', () => {
    expect(coolantSpeed(1400)).toBeGreaterThan(coolantSpeed(700));
    const speeds = (sim: SimulationResult | null, id: string) => {
      const h = cluster(id, sim, 72);
      const out: Record<string, number> = {};
      for (const n of ['cooling-loops', 'coolant-supply', 'coolant-return']) {
        const m = named(h, n)[0] as Mesh | undefined;
        if (m) {
          expect((m.material as ShaderMaterial).uniforms.uSpeed.value, n).toBeCloseTo(m.userData.flowSpeed as number, 9);
          out[n] = m.userData.flowSpeed as number;
        }
      }
      check(h, id);
      return out;
    };
    const lo = speeds(SIM, 'gb300-nvl72');
    const hi = speeds(patched(SIM, { powerMW: SIM.run.powerMW * 2 }), 'gb300-nvl72');
    const keys = Object.keys(lo);
    expect(keys.length).toBeGreaterThan(0);
    for (const k of keys) expect(Math.abs(hi[k])).toBeGreaterThan(Math.abs(lo[k]));
    if ('coolant-return' in lo) expect(lo['coolant-return']).toBeLessThan(0);
    if ('coolant-supply' in lo) expect(lo['coolant-supply']).toBeGreaterThan(0);
  });

  it('builds, animates and disposes for every family, with and without a sim, both qualities', () => {
    for (const id of ['h100', 'b200', 'gb300-nvl72', 'mi300x', 'tpu-v5p', 'tpu-v6e'])
      for (const sim of [SIM, RACK, null])
        for (const q of ['high', 'low'] as const) check(cluster(id, sim, 64, q), `${id}/${q}`);
    motion.reduced = true;
    check(cluster('gb300-nvl72', SIM, 72), 'reduced');
  });
});

/* ───────────── Fabrics ───────────── */

describe('fabric behaviour', () => {
  const cables = (h: VisualHandle) => (named(h, 'fabric-cables')[0] as Mesh).material as ShaderMaterial;
  const peak = (h: VisualHandle, phase: TrainingPhase, f = frame()) => {
    let v = 0;
    const mat = cables(h);
    play(h, f, phase, 90, () => (v = Math.max(v, mat.uniforms.uIntensity.value as number)));
    return v;
  };

  it('band boldness follows the scale-out load: busy in sync, quiet for an in-rack job', () => {
    expect(loadGain(0)).toBeLessThan(loadGain(1));
    const h = fabric('ib-ndr', SIM);
    const f = frame();
    const fwd = peak(h, 'forward', f);
    const sync = peak(h, 'sync', f);
    expect(sync).toBeGreaterThan(fwd * 2);
    check(h, 'ndr');
    const r = fabric('ib-ndr', RACK, {}, inRack());
    const g = frame();
    peak(r, 'forward', g);
    expect(peak(r, 'sync', g)).toBeLessThan(sync * 0.4);
    check(r, 'rack');
  });

  it('spine queue beads only on a tapered spine, growing while the uplinks are oversubscribed', () => {
    expect(congestion(1, 1)).toBe(0);
    expect(congestion(1, 4)).toBeCloseTo(0.75, 9);
    for (const id of ['ib-ndr', 'roce-400', 'roce-800']) {
      const flat = fabric(id, SIM, { oversubscription: 1 });
      expect(named(flat, 'spine-queue'), id).toHaveLength(0);
      check(flat, `${id} 1:1`);
      const h = fabric(id, SIM, { oversubscription: 4 });
      const q = named(h, 'spine-queue')[0] as InstancedMesh;
      expect(q, id).toBeDefined();
      const size = () => {
        let s = 0;
        for (let i = 0; i < q.count; i++) s += q.instanceMatrix.array[i * 16];
        return s;
      };
      const f = frame();
      play(h, f, 'forward', 60);
      const fwd = size();
      play(h, f, 'sync', 90);
      const sync = size();
      expect(sync, id).toBeGreaterThan(fwd + 0.05);
      play(h, f, 'forward', 240);
      expect(size(), id).toBeLessThan(sync);
      check(h, `${id} 4:1`);
    }
    expect(named(fabric('tpu-ici', SIM, { oversubscription: 4 }), 'spine-queue')).toHaveLength(0);
  });

  it('wire clock: RoCE PFC halts and restarts; InfiniBand slows under taper but never stops', () => {
    const run = (pfc: boolean, load: number, over: number) => {
      const w: WireState = { t: 0, paused: false };
      let paused = 0;
      for (let i = 0; i < 600; i++) {
        stepWire(w, 1 / 60, load, over, pfc, i / 60);
        if (w.paused) paused++;
      }
      return { t: w.t, paused };
    };
    const ib = run(false, 1, 1), ibTaper = run(false, 1, 4), roce = run(true, 1, 1);
    expect(ib.paused).toBe(0);
    expect(ibTaper.paused).toBe(0);
    expect(ibTaper.t).toBeLessThan(ib.t);
    expect(ibTaper.t).toBeGreaterThan(0);
    expect(roce.paused).toBeGreaterThan(0);
    expect(roce.paused).toBeLessThan(600);
    expect(run(true, 1, 4).paused).toBeGreaterThan(roce.paused);
    expect(run(true, 0, 1).paused).toBe(0); // no traffic, no PAUSE frames
  });

  it('builds, animates and disposes for every fabric with and without a sim; reduced motion freezes the wire', () => {
    for (const id of ['ib-ndr', 'ib-xdr', 'roce-400', 'roce-800', 'tpu-ici'])
      for (const sim of [SIM, RACK, null])
        for (const over of [1, 2]) check(fabric(id, sim, { oversubscription: over }), `${id}/${over}`);
    motion.reduced = true;
    const h = fabric('roce-400', SIM, { oversubscription: 4 });
    const mat = cables(h);
    const f = frame();
    play(h, f, 'sync', 30);
    expect(mat.uniforms.uTime.value).toBe(0);
    const q = named(h, 'spine-queue')[0] as InstancedMesh;
    let s = 0;
    for (let i = 0; i < q.count; i++) s += q.instanceMatrix.array[i * 16];
    expect(s).toBeGreaterThan(0); // held at the sync backlog
    check(h, 'reduced');
  });
});
