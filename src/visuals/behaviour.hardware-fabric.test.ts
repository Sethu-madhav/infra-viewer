import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { BufferGeometry, Color, InstancedMesh, LineSegments, Material, Matrix4, Mesh, Object3D, Points, ShaderMaterial, Vector3 } from 'three';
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
import { nodeRecipe, towerH } from './lib/nodeRecipes';
import { congestion, drawnRails, ecnMark, fabricLoad, iciWrapAround, loadGain, pfcPause, railCount, sharpRoot, stepWire, type WireState } from './builders/fabric';
import { clusterLayout } from '@/core/layout';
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
/** The base preset on `gpus` H100s (TP8 PP1, the rest DP), for node-count-dependent fabric checks. */
function sized(gpus: number): ArchConfig {
  const c = cloneConfig(BASE);
  c.slots.hardware.params.gpuCount = gpus;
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

  /** Instances drawn for a part (summed over its InstancedMeshes). */
  const count = (h: VisualHandle, name: string) => named(h, name).reduce((s, o) => s + ((o as InstancedMesh).count ?? 1), 0);
  const AIR = ['h100', 'h800', 'h200', 'b200', 'mi300x', 'mi325x', 'tpu-v6e'];
  const LIQUID = ['b300', 'mi355x', 'tpu-v5p', 'tpu-v7'];

  it('cooling class: air-cooled parts carry fin-stack towers, liquid parts flat cold plates on manifold rails', () => {
    for (const id of AIR) {
      const h = cluster(id, null, accel(id).devicesPerNode);
      expect(nodeRecipe(accel(id)).cooling, id).toBe('air');
      expect(count(h, 'heatsink-towers'), id).toBe(4 * accel(id).devicesPerNode);
      expect(count(h, 'heatsink-bases'), id).toBe(accel(id).devicesPerNode);
      expect(count(h, 'cold-plates'), id).toBe(0);
      check(h, id);
    }
    for (const id of LIQUID) {
      const h = cluster(id, null, accel(id).devicesPerNode);
      expect(nodeRecipe(accel(id)).cooling, id).toBe('liquid');
      expect(count(h, 'cold-plates'), id).toBe(accel(id).devicesPerNode);
      expect(count(h, 'heatsink-towers'), id).toBe(0);
      expect(named(h, 'cooling-loops').length, id).toBe(1); // the manifold rails
      // Low profile: plates stand well below the shortest air tower.
      const plateTop = Math.max(...nodeRecipe(accel(id)).boxes['cold-plates']!.map((b) => b[1] + b[4] / 2));
      expect(plateTop, id).toBeLessThan(1.4);
      check(h, id);
    }
  });

  it('heatsink towers grow with TDP and lift in the duty wave (held under reduced motion)', () => {
    const finH = (spec: Parameters<typeof nodeRecipe>[0]) => nodeRecipe(spec).boxes['heatsink-towers']![0][4];
    expect(finH(accel('tpu-v6e'))).toBeLessThan(finH(accel('h100')));
    expect(finH(accel('h100'))).toBeLessThan(finH(accel('mi300x')));
    expect(finH(accel('mi300x'))).toBeLessThan(finH(accel('b200')));
    expect(finH({ ...accel('h100'), tdpWatts: 1000 })).toBeGreaterThan(finH(accel('h100')));
    expect(finH(accel('b200'))).toBeCloseTo(towerH(1000), 9);
    const lift = (reduced: boolean) => {
      motion.reduced = reduced;
      const h = cluster('h100', SIM, 8);
      const m = named(h, 'heatsink-towers')[0] as InstancedMesh;
      const base = m.instanceMatrix.array[13];
      const f = frame();
      let lo = Infinity, hi = -Infinity;
      play(h, f, 'forward', 30);
      play(h, f, 'forward', 120, () => {
        const y = m.instanceMatrix.array[13] - base;
        lo = Math.min(lo, y);
        hi = Math.max(hi, y);
      });
      check(h, `lift ${reduced}`);
      return { lo, hi };
    };
    const moving = lift(false);
    expect(moving.hi).toBeGreaterThan(0.05);
    expect(moving.hi - moving.lo).toBeGreaterThan(0.05);
    const held = lift(true);
    expect(held.hi - held.lo).toBeLessThan(1e-3);
  });

  it('Infinity Fabric arcs ride the lift of the two OAM towers they join', () => {
    motion.reduced = false;
    const h = cluster('mi300x', SIM, 8);
    const arcs = named(h, 'if-mesh')[0] as Mesh;
    const pos = arcs.geometry.attributes.position;
    const per = pos.count / 28; // 8 OAMs: 28 arcs, the first one joins devices 0 and 1
    const pk = named(h, 'gpu-packages')[0] as InstancedMesh;
    const y0 = [pos.getY(0), pos.getY(per - 1)];
    const p0 = [pk.instanceMatrix.array[13], pk.instanceMatrix.array[16 + 13]];
    const f = frame();
    let lifted = 0;
    play(h, f, 'forward', 150, () => {
      const la = pk.instanceMatrix.array[13] - p0[0], lb = pk.instanceMatrix.array[16 + 13] - p0[1];
      lifted = Math.max(lifted, la, lb);
      expect(pos.getY(0) - y0[0]).toBeCloseTo(la, 6);
      expect(pos.getY(per - 1) - y0[1]).toBeCloseTo(lb, 6);
    });
    expect(lifted).toBeGreaterThan(0.05);
    check(h, 'if lift');
  });

  it('H800 is the H100 board: 4 NVSwitch chips, with fewer and thinner NVLink traces', () => {
    const h100 = cluster('h100', null, 8), h800 = cluster('h800', null, 8);
    expect(count(h800, 'scale-up-bus')).toBe(4);
    expect(count(h800, 'scale-up-bus')).toBe(count(h100, 'scale-up-bus'));
    expect(count(h800, 'nvlink-traces')).toBeLessThan(count(h100, 'nvlink-traces'));
    const ribW = (id: string) => Math.max(...nodeRecipe(accel(id)).boxes['nvlink-traces']!.map((b) => b[3]));
    expect(ribW('h800')).toBeLessThan(ribW('h100'));
    check(h100, 'h100');
    check(h800, 'h800');
  });

  it('GB300 NVL72 draws Blackwell Ultra as twin dies with an NV-HBI seam per GPU', () => {
    const h = cluster('gb300-nvl72', null, 72);
    expect(count(h, 'gpu-dies')).toBe(144);
    expect(count(h, 'nv-hbi-seams')).toBe(72);
    check(h, 'gb300');
  });

  it('TPU trays carry no OCS parts (optical circuit switches live in the ICI fabric)', () => {
    for (const id of ['tpu-v5p', 'tpu-v6e', 'tpu-v7']) {
      const h = cluster(id, null, 64);
      expect(named(h, 'ocs-prisms'), id).toHaveLength(0);
      expect('prisms' in nodeRecipe(accel(id)), id).toBe(false);
      check(h, id);
    }
    // Chips per host unchanged; the tray is smaller than the 5 × 4.2 HGX board.
    for (const [id, n] of [['tpu-v5p', 4], ['tpu-v6e', 8], ['tpu-v7', 4]] as const) {
      const r = nodeRecipe(accel(id));
      expect(r.boxes['gpu-packages'], id).toHaveLength(n);
      const tray = r.boxes['node-trays']![0];
      expect(tray[3] * tray[5], id).toBeLessThan(5 * 4.2 * 0.7);
    }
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

  it('wire clock: InfiniBand slows under taper but never stops; RoCE 400 marks ECN first, PFC-pauses only under taper', () => {
    const run = (ecn: boolean, load: number, over: number) => {
      const w: WireState = { t: 0, paused: false, mark: 0 };
      let paused = 0;
      for (let i = 0; i < 600; i++) {
        stepWire(w, 1 / 60, load, over, ecn, i / 60);
        if (w.paused) paused++;
      }
      return { t: w.t, paused, mark: w.mark };
    };
    const ib = run(false, 1, 1);
    expect(ib.paused).toBe(0);
    expect(ib.mark).toBe(0);
    // InfiniBand never fully stalls, at any taper: credits slow it smoothly.
    let prev = ib.t;
    for (const over of [1.5, 2, 3, 4]) {
      const r = run(false, 1, over);
      expect(r.paused, `ib ${over}:1`).toBe(0);
      expect(r.t, `ib ${over}:1`).toBeLessThan(prev);
      expect(r.t, `ib ${over}:1`).toBeGreaterThan(0);
      prev = r.t;
    }
    // RoCE 400 at 1:1: ECN marks slow it a little, but no PAUSE frames.
    const roce = run(true, 1, 1);
    expect(roce.paused).toBe(0);
    expect(roce.mark).toBeGreaterThan(0.1);
    expect(roce.t).toBeLessThan(ib.t);
    expect(roce.t).toBeGreaterThan(ib.t * 0.8);
    expect(pfcPause(1, 1)).toBe(0);
    // Under taper: marks saturate, then PFC stop-and-go as the last resort, more as the taper grows.
    const r2 = run(true, 1, 2), r4 = run(true, 1, 4);
    expect(r2.mark).toBeGreaterThan(roce.mark);
    expect(r2.paused).toBeGreaterThan(0);
    expect(r4.paused).toBeGreaterThan(r2.paused);
    expect(r4.paused).toBeLessThan(600);
    expect(ecnMark(0.3, 1)).toBeLessThan(ecnMark(1, 1));
    expect(run(true, 0, 4).paused).toBe(0); // no traffic, no PAUSE frames
    expect(run(true, 0, 4).mark).toBe(0);
  });

  it('rail-optimised leaves: one per rail (not per node), and every node cables to every rail\'s leaf', () => {
    const leafCount = (gpus: number, p: Record<string, number> = {}, id = 'ib-ndr') => {
      const h = fabric(id, simulate(sized(gpus)), p, sized(gpus));
      const n = (named(h, 'leaf-switches')[0] as InstancedMesh).count;
      check(h, `${id}/${gpus}`);
      return n;
    };
    expect(railCount(8, 1)).toBe(8);
    expect(railCount(8, 2)).toBe(16);
    expect(drawnRails(16)).toBe(8);
    expect(drawnRails(4)).toBe(4);
    // 4 HGX nodes and 32 HGX nodes both have 8 rails, so 8 leaves: the count follows the rails.
    expect(leafCount(32)).toBe(8);
    expect(leafCount(256)).toBe(8);
    expect(leafCount(32)).not.toBe(4);
    for (const id of ['ib-xdr', 'roce-400', 'roce-800']) expect(leafCount(32, {}, id), id).toBe(8);

    // Library sculpture (standalone, 4 nodes): every (node, rail) pair has its own cable from that
    // node up to that rail's leaf.
    const gpus = 32;
    const h = fabricVisual({}, THEME, { ...ctxFor('fabric', simulate(sized(gpus)), sized(gpus)), standalone: true }, fabricById('roce-400')!);
    const leaves = named(h, 'leaf-switches')[0] as InstancedMesh;
    const leafPos = Array.from({ length: leaves.count }, (_, i) => new Vector3().setFromMatrixPosition(new Matrix4().fromArray(leaves.instanceMatrix.array, i * 16)));
    const nodes = clusterLayout(gpus, 8, 32).nodePositions;
    const cablesMesh = named(h, 'fabric-cables')[0] as Mesh;
    const pos = cablesMesh.geometry.getAttribute('position');
    const idx = cablesMesh.geometry.getAttribute('aIdx');
    const lo = new Map<number, Vector3>(), hi = new Map<number, Vector3>();
    for (let i = 0; i < pos.count; i++) {
      const t = idx.getX(i);
      const v = new Vector3(pos.getX(i), pos.getY(i), pos.getZ(i));
      if (!lo.has(t) || v.y < lo.get(t)!.y) lo.set(t, v);
      if (!hi.has(t) || v.y > hi.get(t)!.y) hi.set(t, v);
    }
    const nearest = (v: Vector3, pts: { x: number; z: number }[]) => pts.reduce((b, p, i) => (Math.hypot(p.x - v.x, p.z - v.z) < Math.hypot(pts[b].x - v.x, pts[b].z - v.z) ? i : b), 0);
    const pairs = new Set<string>();
    for (const [t, a] of lo) {
      const node = nearest(a, nodes.map(([x, , z]) => ({ x, z })));
      const leaf = nearest(hi.get(t)!, leafPos);
      expect(hi.get(t)!.distanceTo(leafPos[leaf]), `cable ${t} ends at a leaf`).toBeLessThan(1);
      pairs.add(`${node}:${leaf}`);
    }
    expect(lo.size).toBe(nodes.length * leaves.count);
    expect(pairs.size).toBe(nodes.length * leaves.count);
    // And every leaf uplinks to every spine.
    const spines = (named(h, 'spine-switches')[0] as InstancedMesh).count;
    const up = named(h, 'fabric-uplinks')[0] as Mesh;
    expect(new Set(up.geometry.getAttribute('aIdx').array).size).toBe(leaves.count * spines);
    check(h, 'rails');
  });

  it('cluster view bundles each node into one trunk, trays carry them back, and every tray fans out to every leaf', () => {
    const gpus = 256; // 32 HGX nodes
    const L = clusterLayout(gpus, 8, 32);
    const cols = L.cols;
    for (const id of ['ib-ndr', 'roce-400', 'roce-800']) {
      const h = fabric(id, simulate(sized(gpus)), {}, sized(gpus));
      const leaves = named(h, 'leaf-switches')[0] as InstancedMesh;
      expect(leaves.count, id).toBe(8); // still one leaf per rail
      expect((named(h, 'fabric-nics')[0] as InstancedMesh).count, id).toBe(32 * 8); // NIC rows stay on the nodes
      const leafPos = Array.from({ length: leaves.count }, (_, i) => new Vector3().setFromMatrixPosition(new Matrix4().fromArray(leaves.instanceMatrix.array, i * 16)));
      const mesh = named(h, 'fabric-cables')[0] as Mesh;
      const pos = mesh.geometry.getAttribute('position');
      const aIdx = mesh.geometry.getAttribute('aIdx');
      // Tube centre line from its vertex rings (TubeGeometry: tubular + 1 rings of radial + 1 = 7 vertices).
      const verts = new Map<number, Vector3[]>();
      for (let i = 0; i < pos.count; i++) {
        const t = aIdx.getX(i);
        if (!verts.has(t)) verts.set(t, []);
        verts.get(t)!.push(new Vector3(pos.getX(i), pos.getY(i), pos.getZ(i)));
      }
      const lines = [...verts.values()].map((vs) => {
        const out: Vector3[] = [];
        for (let k = 0; k + 7 <= vs.length; k += 7) out.push(vs.slice(k, k + 7).reduce((s, v) => s.add(v), new Vector3()).multiplyScalar(1 / 7));
        return out;
      });
      const lanes = Math.ceil(cols / 2);
      expect(lines.length, id).toBe(32 + lanes + lanes * 8); // trunks + trays + fans, not 32 × 8
      const onLine = (p: Vector3, line: Vector3[]) => {
        for (let k = 0; k + 1 < line.length; k++) {
          const a = line[k], b = line[k + 1];
          const ab = b.clone().sub(a);
          const t = Math.min(1, Math.max(0, p.clone().sub(a).dot(ab) / Math.max(1e-9, ab.lengthSq())));
          if (a.clone().addScaledVector(ab, t).distanceTo(p) < 0.08) return true;
        }
        return false;
      };
      // Every node's trunk starts at that node; BFS along end → (point on) next tube reaches every leaf.
      for (const [x, , z] of L.nodePositions) {
        const trunk = lines.findIndex((l) => Math.hypot(l[0].x - x, l[0].z - z) < 2.5 && l[0].y < 3);
        expect(trunk, `${id}: node ${x},${z} has a trunk`).toBeGreaterThanOrEqual(0);
        const seen = new Set([trunk]);
        const queue = [trunk];
        while (queue.length) {
          const cur = lines[queue.shift()!];
          const end = cur[cur.length - 1];
          lines.forEach((l, j) => {
            if (!seen.has(j) && onLine(end, l) && end.distanceTo(l[l.length - 1]) > 0.08) (seen.add(j), queue.push(j));
          });
        }
        const reached = new Set<number>();
        for (const j of seen) {
          const end = lines[j][lines[j].length - 1];
          leafPos.forEach((lp, k) => end.distanceTo(lp) < 1 && reached.add(k));
        }
        expect(reached.size, `${id}: node ${x},${z} reaches every leaf`).toBe(8);
        // Trunks run low: well under the leaf row.
        expect(Math.max(...lines[trunk].map((v) => v.y)), id).toBeLessThan(leafPos[0].y - 2);
      }
      // Lighter than one cable per (node, rail): fewer tubes and vertices.
      expect(pos.count, id).toBeLessThan(32 * 8 * 21 * 7 * 0.5);
      check(h, id);
    }
  });

  it('InfiniBand sync: SHARP merges the uplinks at the root spine and one reduced band returns down', () => {
    for (const id of ['ib-ndr', 'ib-xdr']) {
      const h = fabric(id, SIM);
      const ret = named(h, 'sharp-return')[0] as Mesh;
      expect(ret, id).toBeDefined();
      const up = named(h, 'fabric-uplinks')[0] as Mesh;
      const upMat = up.material as ShaderMaterial;
      const retMat = ret.material as ShaderMaterial;
      const leaves = (named(h, 'leaf-switches')[0] as InstancedMesh).count;
      const S = (named(h, 'spine-switches')[0] as InstancedMesh).count;
      expect(new Set(ret.geometry.getAttribute('aIdx').array).size, id).toBe(leaves); // one return per leaf
      expect(retMat.uniforms.uDash.value, id).toBe(1); // ONE reduced band
      expect(upMat.uniforms.uDash.value as number, id).toBeGreaterThan(1); // several bands go up
      const f = frame();
      play(h, f, 'forward', 20);
      expect(ret.visible, `${id} forward`).toBe(false);
      const active = upMat.uniforms.uActive.value as number[];
      for (let i = 0; i < leaves * S; i++) expect(active[i], `${id} forward ${i}`).toBe(1);
      play(h, f, 'sync', 20);
      expect(ret.visible, `${id} sync`).toBe(true);
      const root = sharpRoot(S);
      for (let r = 0; r < leaves; r++)
        for (let s = 0; s < S; s++) {
          const v = active[r * S + s];
          if (s === root) expect(v, `${id} root uplink`).toBe(1);
          else expect(v, `${id} side uplink`).toBeLessThan(0.5);
        }
      check(h, id);
    }
    for (const id of ['roce-400', 'roce-800', 'tpu-ici']) {
      const h = fabric(id, SIM);
      expect(named(h, 'sharp-return'), id).toHaveLength(0);
      check(h, id);
    }
    // XDR draws one (thicker) link per port, not twin cores.
    const tubes = (h: VisualHandle) => new Set((named(h, 'fabric-cables')[0] as Mesh).geometry.getAttribute('aIdx').array).size;
    const ndr = fabric('ib-ndr', SIM), xdr = fabric('ib-xdr', SIM);
    expect(tubes(xdr)).toBe(tubes(ndr));
    check(ndr, 'ndr');
    check(xdr, 'xdr');
  });

  it('RoCE 400 bands tint toward the ECN mark colour under load; InfiniBand keeps its colour', () => {
    const tint = (id: string, over: number) => {
      const h = fabric(id, SIM, { oversubscription: over });
      const mat = cables(h);
      const base = (mat.uniforms.uColor.value as Color).clone();
      const f = frame();
      play(h, f, 'sync', 90);
      const d = (mat.uniforms.uColor.value as Color).clone().sub(base);
      check(h, id);
      return Math.abs(d.r) + Math.abs(d.g) + Math.abs(d.b);
    };
    expect(tint('roce-400', 1)).toBeGreaterThan(0.01);
    expect(tint('ib-ndr', 4)).toBe(0);
    expect(tint('roce-800', 4)).toBe(0);
  });

  it('TPU ICI: wrap-around arcs (and OCS prisms) only when the slice is a full cube / pod', () => {
    const tpu = (accId: string, gpus: number) => {
      const c = cloneConfig(BASE);
      c.slots.hardware = { moduleId: accId, params: { ...c.slots.hardware.params, gpuCount: gpus } };
      c.slots.fabric = { moduleId: 'tpu-ici', params: {} };
      c.slots.parallelism.params = { ...c.slots.parallelism.params, tp: 4, pp: 1, virtualStages: 1 };
      const h = fabric('tpu-ici', simulate(c), {}, c);
      const out = { wrap: named(h, 'ici-wraparound').length > 0, ocs: named(h, 'fabric-ocs').length > 0, grid: named(h, 'fabric-cables').length > 0 };
      check(h, `${accId}/${gpus}`);
      return out;
    };
    expect(iciWrapAround(accel('tpu-v5p'), 32)).toBe(false);
    expect(iciWrapAround(accel('tpu-v5p'), 64)).toBe(true);
    expect(iciWrapAround(accel('tpu-v6e'), 128)).toBe(false);
    expect(iciWrapAround(accel('tpu-v6e'), 256)).toBe(true);
    expect(tpu('tpu-v5p', 32)).toEqual({ wrap: false, ocs: false, grid: true }); // 2×4×4: an open mesh
    expect(tpu('tpu-v5p', 128)).toEqual({ wrap: true, ocs: true, grid: true }); // two full cubes
    expect(tpu('tpu-v6e', 64)).toEqual({ wrap: false, ocs: false, grid: true }); // 8×8 slice of a 16×16 pod
    expect(tpu('tpu-v6e', 256)).toEqual({ wrap: true, ocs: false, grid: true }); // full pod, 2D: no OCS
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
