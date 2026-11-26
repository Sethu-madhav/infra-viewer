import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { BufferGeometry, InstancedMesh, Material, Mesh, Object3D, Points, ShaderMaterial, LineSegments } from 'three';
import type {
  AcceleratorSpec,
  ArchConfig,
  FabricSpec,
  FrameState,
  Params,
  SimulationResult,
  SlotId,
  Theme,
  TrainingPhase,
  VisualBuildContext,
  VisualHandle,
  ZoomLevel,
} from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { registry } from '@/core/registry';
import { THEME } from './theme';

type Factory = (params: Params, theme: Theme, ctx: VisualBuildContext, spec?: unknown) => VisualHandle;
type VisualModule = Record<string, unknown>;

const modules = import.meta.glob<VisualModule>('../modules/**/*.visual.ts', { eager: true });

const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];

function config(over: Partial<ArchConfig['model']> = {}): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: s === 'hardware' ? { gpuCount: 256 } : {} }])) as ArchConfig['slots'];
  return {
    version: 1,
    name: 'test',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128, ...over },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 },
    slots,
  };
}

const H100: AcceleratorSpec = {
  id: 'h100', name: 'H100', vendor: 'NVIDIA', family: 'hopper', hbmGB: 80, hbmBandwidthTBs: 3.35, peakTflops: { bf16: 989 },
  scaleUpBandwidthGBs: 900, scaleUpDomain: 8, devicesPerNode: 8, tdpWatts: 700, sramMB: 50, defaultPricePerHour: 2.5,
  defaultFabricId: 'ib-ndr', releaseYear: 2022, sources: [],
};
const ACCELS: AcceleratorSpec[] = [
  H100,
  { ...H100, id: 'b200', family: 'blackwell', hbmGB: 192, tdpWatts: 1000 },
  { ...H100, id: 'b300', family: 'blackwell-ultra', hbmGB: 288, tdpWatts: 1400 },
  { ...H100, id: 'gb300-nvl72', family: 'blackwell-ultra', devicesPerNode: 72, scaleUpDomain: 72, hbmGB: 288, tdpWatts: 1400 },
  { ...H100, id: 'mi300x', vendor: 'AMD', family: 'cdna3', hbmGB: 192, tdpWatts: 750 },
  { ...H100, id: 'tpu-v5p', vendor: 'Google', family: 'tpu-v5', devicesPerNode: 4, hbmGB: 95, tdpWatts: 450 },
  { ...H100, id: 'tpu-v6e', vendor: 'Google', family: 'tpu-v6', devicesPerNode: 4, hbmGB: 32, tdpWatts: 350 },
  { ...H100, id: 'rubin-nvl72', family: 'rubin', devicesPerNode: 72, scaleUpDomain: 72, hbmGB: 288, tdpWatts: 1800 },
  { ...H100, id: 'mi355x', vendor: 'AMD', family: 'cdna4', hbmGB: 288, tdpWatts: 1400 },
  { ...H100, id: 'tpu-v7', vendor: 'Google', family: 'tpu-v7', devicesPerNode: 4, hbmGB: 192, tdpWatts: 600 },
];
const FABRICS: FabricSpec[] = [
  { id: 'ib-ndr', name: 'NDR', kind: 'infiniband', perDeviceBandwidthGBs: 50, latencyUs: 1, sources: [] },
  { id: 'ib-xdr', name: 'XDR', kind: 'infiniband', perDeviceBandwidthGBs: 100, latencyUs: 1, sources: [] },
  { id: 'roce-400', name: 'RoCE', kind: 'ethernet', perDeviceBandwidthGBs: 50, latencyUs: 2, sources: [] },
  { id: 'tpu-ici', name: 'ICI', kind: 'ici', perDeviceBandwidthGBs: 150, latencyUs: 1, sources: [] },
];

function fakeSim(acc: AcceleratorSpec, gpuCount: number): SimulationResult {
  return { context: { cluster: { accelerator: acc, gpuCount, pricePerHour: 2 }, parallel: { tp: 8, pp: 2, cp: 1, ep: 1, dp: 4, zeroStage: 1, virtualStages: 1 } } } as unknown as SimulationResult;
}

function ctxFor(slot: SlotId, view: ZoomLevel, quality: 'high' | 'low', sim: SimulationResult | null = null, model?: Partial<ArchConfig['model']>): VisualBuildContext {
  return { theme: THEME, view, slot, config: config(model), sim, anchors: LAYER_ANCHORS, quality };
}

const PARAM_VARIANTS: Params[] = [
  {},
  { numKvHeads: 4, kvLoraRank: 512, numExperts: 256, topK: 8, numShared: 1, theta: 500000, factor: 16, window: 1024, placement: 'sandwich', qkNorm: true, tied: true, vocabSize: 256000, tp: 8, pp: 4, ffnDim: 14336, gpuCount: 1024 },
  { numKvHeads: 1, kvLoraRank: 64, numExperts: 8, topK: 2, numShared: 0, theta: 10000, window: 100000, placement: 'post', qkNorm: false, tied: false, tp: 1, pp: 1, format: 'e5m2', gpuCount: 3 },
  { numKvHeads: Number.NaN, numExperts: 'bogus' as unknown as number, placement: 'weird', topK: 999 },
];

const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];

function frame(): FrameState {
  return {
    time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false,
    severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false,
  };
}

function drive(handle: VisualHandle): void {
  const f = frame();
  let n = 0;
  for (const heatmap of [false, true, false])
    for (const playing of [true, false])
      for (const phase of PHASES)
        for (let k = 0; k < 6; k++) {
          n++;
          f.time += f.dt;
          f.phase = phase;
          f.phaseT = k / 5;
          f.stepT = (PHASES.indexOf(phase) + k / 5) / 4;
          f.stepIndex = Math.floor(n / 24);
          f.playing = playing;
          f.heatmap = heatmap;
          f.severity.score = (k % 3) / 2;
          f.severity.kind = k % 2 ? 'memory' : 'compute';
          f.heatColor = k % 2 ? '#ffb340' : '#2bff9a';
          f.hovered = k % 2 === 0;
          f.selected = k === 3;
          handle.update?.(f);
        }
}

function collect(root: Object3D) {
  const geos = new Set<BufferGeometry>();
  const mats = new Set<Material>();
  let instances = 0;
  root.traverse((o) => {
    const m = o as Mesh;
    if ((m as Mesh).isMesh || (o as Points).isPoints || (o as LineSegments).isLineSegments) {
      geos.add(m.geometry);
      const list = Array.isArray(m.material) ? m.material : [m.material];
      for (const mm of list) mats.add(mm);
    }
    if ((o as InstancedMesh).isInstancedMesh) {
      const im = o as InstancedMesh;
      instances += im.count;
      const arr = im.instanceMatrix.array;
      for (let i = 0; i < im.count * 16; i++) if (!Number.isFinite(arr[i])) throw new Error(`NaN instance matrix in ${im.name || o.type}`);
    }
  });
  return { geos, mats, instances };
}

let disposedGeos: Set<BufferGeometry>;
let disposedMats: Set<Material>;
beforeEach(() => {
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

function check(handle: VisualHandle, label: string): void {
  expect(handle.object, label).toBeInstanceOf(Object3D);
  expect(Number.isFinite(handle.radius ?? 1), label).toBe(true);
  const { geos, mats } = collect(handle.object);
  expect(geos.size, `${label}: has geometry`).toBeGreaterThan(0);
  for (const m of mats) {
    if (m instanceof ShaderMaterial) {
      expect(m.vertexShader, label).toContain('void main');
      expect(m.fragmentShader, label).toContain('gl_FragColor');
    }
  }
  drive(handle);
  collect(handle.object); // still finite after animation
  handle.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material ${m.type} disposed`).toBe(true);
  expect(handle.object.children.length, `${label}: cleared`).toBe(0);
  handle.dispose(); // idempotent
}

const entries = Object.entries(modules);

describe('procedural visuals', () => {
  it('found every visual module', () => {
    expect(entries.length).toBeGreaterThanOrEqual(36);
  });

  for (const [path, mod] of entries) {
    const slot = path.split('/')[2] as SlotId;
    if (slot === 'hardware' || slot === 'fabric') continue;
    for (const name of ['createVisual', 'createMicroVisual'] as const) {
      const fn = mod[name] as Factory | undefined;
      if (!fn) continue;
      it(`${path} ${name}`, () => {
        PARAM_VARIANTS.forEach((p, i) => {
          for (const quality of ['high', 'low'] as const) {
            const sim = i % 2 ? fakeSim(ACCELS[i % ACCELS.length], 512) : null;
            const model = i === 2 ? { nHeads: 128, dModel: 7168 } : i === 3 ? { nHeads: 0, dModel: 0 } : undefined;
            check(fn(p, THEME, ctxFor(slot, name === 'createMicroVisual' ? 'micro' : 'layer', quality, sim, model)), `${path}#${name}[${i},${quality}]`);
          }
        });
      });
    }
  }

  // Every registered module, including ones that build their geometry inline (e.g. DyT) rather than
  // in a sibling *.visual.ts, is built, animated and disposed with each param variant.
  for (const m of registry.all()) {
    const slot = m.meta.slot;
    const view: ZoomLevel = slot === 'hardware' || slot === 'fabric' ? 'cluster' : 'layer';
    it(`registry ${slot}/${m.meta.id} createGeometry${m.createMicroGeometry ? ' + micro' : ''}`, () => {
      PARAM_VARIANTS.forEach((p, i) => {
        const sim = i % 2 ? fakeSim(ACCELS[i % ACCELS.length]!, 512) : null;
        check(m.createGeometry(p as never, THEME, ctxFor(slot, view, 'high', sim)), `${m.meta.id}[${i}]`);
        if (m.createMicroGeometry) check(m.createMicroGeometry(p as never, THEME, ctxFor(slot, 'micro', 'low', sim)), `${m.meta.id}#micro[${i}]`);
      });
    });
  }

  it('DyT rings follow placement and add QK-Norm rings', () => {
    const dyt = registry.require('dyt');
    const count = (p: Params) => {
      const h = dyt.createGeometry(p as never, THEME, ctxFor('norm', 'layer', 'high'));
      let rings = 0;
      h.object.traverse((o) => {
        if ((o as Mesh).isMesh && !(o as InstancedMesh).isInstancedMesh && (o as Mesh).geometry.type === 'TorusGeometry') rings++;
      });
      const qk = !!h.object.getObjectByName('qk-norm');
      h.dispose();
      return { rings, qk };
    };
    expect(count({ placement: 'pre', qkNorm: false })).toEqual({ rings: 2, qk: false });
    expect(count({ placement: 'sandwich', qkNorm: true })).toEqual({ rings: 4, qk: true });
  });

  it('micro visuals exist for posenc / attention / kernel / ffn', () => {
    for (const [path, mod] of entries) {
      const slot = path.split('/')[2];
      if (['posenc', 'attention', 'kernel', 'ffn'].includes(slot)) expect(typeof mod.createMicroVisual, path).toBe('function');
    }
  });

  it('hardware cluster builds for every accelerator family', () => {
    const mod = entries.find(([p]) => p.includes('hardware/accelerator.visual'))![1];
    const fn = mod.createVisual as Factory;
    for (const spec of ACCELS)
      for (const gpuCount of [1, 8, 256, 100000])
        for (const quality of ['high', 'low'] as const) check(fn({ gpuCount }, THEME, ctxFor('hardware', 'cluster', quality), spec), `${spec.id}x${gpuCount}`);
  });

  it('fabric builds for every fabric kind and accelerator', () => {
    const mod = entries.find(([p]) => p.includes('fabric/fabric.visual'))![1];
    const fn = mod.createVisual as Factory;
    for (const spec of FABRICS)
      for (const acc of [null, ...ACCELS])
        for (const gpuCount of [8, 72, 4096]) check(fn({}, THEME, ctxFor('fabric', 'cluster', 'high', acc ? fakeSim(acc, gpuCount) : null), spec), `${spec.id}/${acc?.id}/${gpuCount}`);
  });

  it('is deterministic (same params → same instance layout)', () => {
    const mod = entries.find(([p]) => p.includes('ffn/moe.visual'))![1];
    const fn = mod.createVisual as Factory;
    const a = fn({ numExperts: 64, topK: 4 }, THEME, ctxFor('ffn', 'layer', 'high'));
    const b = fn({ numExperts: 64, topK: 4 }, THEME, ctxFor('ffn', 'layer', 'high'));
    const ia = a.object.getObjectByName('expert-pods') as InstancedMesh;
    const ib = b.object.getObjectByName('expert-pods') as InstancedMesh;
    expect(Array.from(ia.instanceMatrix.array)).toEqual(Array.from(ib.instanceMatrix.array));
    expect(ia.count).toBe(64);
    a.dispose();
    b.dispose();
  });
});
