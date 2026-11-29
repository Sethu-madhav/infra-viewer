import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, InstancedMesh, ConeGeometry, Material, Matrix4, Mesh, MeshBasicMaterial, Object3D, Points, ShaderMaterial, LineSegments, Vector3 } from 'three';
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
import { CLAY, THEME } from './theme';
import { createKit, finishKit, type Anim } from './lib/kit';
import { clayMat } from './lib/materials';
import { CLAY_IDLE, instanceClay } from './lib/clay';
import { NORM_SPINE_X } from './lib/normSites';
import { slotDepsKey, SPINE_X } from '@/scene/views';
import { clusterLayout } from '@/core/layout';
import { acceleratorById, ACCELERATORS } from '@/data/registries/accelerators';
import { fabricById } from '@/data/registries/fabrics';
import { nodeTopFor } from './lib/hardware';
import { nodeRecipe } from './lib/nodeRecipes';
import { buildLanes, laneActivity, type LaneInput } from '@/scene/trafficLanes';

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
  const instanced = new Set<InstancedMesh>();
  root.traverse((o) => {
    const m = o as Mesh;
    if ((m as Mesh).isMesh || (o as Points).isPoints || (o as LineSegments).isLineSegments) {
      geos.add(m.geometry);
      const list = Array.isArray(m.material) ? m.material : [m.material];
      for (const mm of list) mats.add(mm);
    }
    if ((o as InstancedMesh).isInstancedMesh) {
      const im = o as InstancedMesh;
      instanced.add(im);
      instances += im.count;
      const arr = im.instanceMatrix.array;
      for (let i = 0; i < im.count * 16; i++) if (!Number.isFinite(arr[i])) throw new Error(`NaN instance matrix in ${im.name || o.type}`);
    }
  });
  return { geos, mats, instances, instanced };
}

let disposedGeos: Set<BufferGeometry>;
let disposedMats: Set<Material>;
let disposedInstanced: Set<InstancedMesh>;
beforeEach(() => {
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
afterEach(() => vi.restoreAllMocks());

function check(handle: VisualHandle, label: string): void {
  expect(handle.object, label).toBeInstanceOf(Object3D);
  expect(Number.isFinite(handle.radius ?? 1), label).toBe(true);
  const { geos, mats, instanced } = collect(handle.object);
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
  for (const im of instanced) expect(disposedInstanced.has(im), `${label}: InstancedMesh ${im.name} disposed`).toBe(true);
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
    // Pre and sandwich add the final norm before the LM head; post hugs the spine with no final norm.
    expect(count({ placement: 'pre', qkNorm: false })).toEqual({ rings: 3, qk: false });
    expect(count({ placement: 'sandwich', qkNorm: true })).toEqual({ rings: 5, qk: true });
    expect(count({ placement: 'post', qkNorm: false })).toEqual({ rings: 2, qk: false });
  });

  describe('standalone (library) variants', () => {
    const sa = (ctx: VisualBuildContext, standalone: boolean | undefined): VisualBuildContext => (standalone === undefined ? ctx : { ...ctx, standalone });
    /** Names + world matrices + instance layouts: equal fingerprints mean identical scene output. */
    const fingerprint = (o: Object3D): string => {
      o.updateMatrixWorld(true);
      const out: string[] = [];
      o.traverse((c) => {
        let s = `${c.type}:${c.name}:${c.matrixWorld.elements.map((v) => v.toFixed(5)).join(',')}`;
        const m = c as Mesh;
        if (m.geometry) s += `|${m.geometry.type}:${m.geometry.getAttribute('position')?.count}`;
        const im = c as InstancedMesh;
        if (im.isInstancedMesh) s += `|${im.count}:${Array.from(im.instanceMatrix.array.slice(0, im.count * 16)).map((v) => v.toFixed(5)).join(',')}`;
        out.push(s);
      });
      return out.join('\n');
    };
    const STANDALONE_PARTS = ['embedding-riser', 'embedding-riser-flange', 'ghost-attention', 'ghost-ffn', 'norm-plinth', 'norm-residual-spine', 'norm-residual-adds', 'norm-flow', 'fabric-plinth', 'fabric-node-posts', 'ici-sockets'];
    const noStandaloneParts = (h: VisualHandle, label: string) => {
      for (const n of STANDALONE_PARTS) expect(h.object.getObjectByName(n), `${label}: no ${n} in layer mode`).toBeUndefined();
    };
    /** Layer mode (standalone false or absent) is identical either way and carries none of the library parts. */
    const layerUnchanged = (build: (ctx: VisualBuildContext) => VisualHandle, ctx: VisualBuildContext, label: string) => {
      const a = build(sa(ctx, undefined));
      const b = build(sa(ctx, false));
      expect(fingerprint(a.object), label).toBe(fingerprint(b.object));
      noStandaloneParts(a, label);
      a.dispose();
      b.dispose();
    };

    it('embedding stacks the LM head on a riser, builds and disposes cleanly', () => {
      for (const m of registry.forSlot('embedding'))
        for (const tied of [false, true]) {
          const p = { tied };
          const ctx = ctxFor('embedding', 'layer', 'high');
          const h = m.createGeometry(p as never, THEME, sa(ctx, true));
          expect(h.object.getObjectByName('embedding-riser'), `${m.meta.id} tied=${tied}`).toBeDefined();
          h.object.updateMatrixWorld(true);
          const height = new Box3().setFromObject(h.object).getSize(new Vector3()).y;
          expect(height, `${m.meta.id} standalone is compact`).toBeLessThan(8);
          check(h, `${m.meta.id} standalone tied=${tied}`);
          layerUnchanged((c) => m.createGeometry(p as never, THEME, c), ctx, `${m.meta.id} layer tied=${tied}`);
        }
    });

    it('norm shows one hero collar on a spine stub under a ghost block slice, on a plinth, and disposes cleanly', () => {
      for (const m of registry.forSlot('norm'))
        for (const placement of ['pre', 'sandwich', 'post'])
          for (const qkNorm of [false, true]) {
            const p = { placement, qkNorm };
            const ctx = ctxFor('norm', 'layer', 'high');
            const h = m.createGeometry(p as never, THEME, sa(ctx, true));
            for (const n of ['ghost-attention', 'norm-plinth', 'norm-residual-spine', 'norm-flow']) expect(h.object.getObjectByName(n), `${m.meta.id} ${placement}: ${n}`).toBeDefined();
            // One collar only (placement is the legend's job), so it can be large in the frame.
            expect(h.object.getObjectByName('final-norm'), `${m.meta.id} ${placement}: no final norm standalone`).toBeUndefined();
            const ghost = h.object.getObjectByName('ghost-attention') as Mesh;
            expect((ghost.material as Material).transparent, 'ghosts are glass').toBe(true);
            check(h, `${m.meta.id} standalone ${placement}`);
            layerUnchanged((c) => m.createGeometry(p as never, THEME, c), ctx, `${m.meta.id} layer ${placement}`);
          }
    });

    it('fabric sits on a plinth sized to its footprint, builds and disposes cleanly', () => {
      const fn = entries.find(([p]) => p.includes('fabric/fabric.visual'))![1].createVisual as Factory;
      for (const spec of FABRICS)
        for (const acc of [null, H100, ACCELS[5]!])
          for (const gpuCount of [8, 72, 4096]) {
            const ctx = ctxFor('fabric', 'cluster', 'high', acc ? fakeSim(acc, gpuCount) : null);
            const label = `${spec.id}/${acc?.id}/${gpuCount}`;
            const h = fn({}, THEME, sa(ctx, true), spec);
            const plinth = h.object.getObjectByName('fabric-plinth');
            if (acc) {
              expect(plinth, `${label}: plinth`).toBeDefined();
              if (spec.kind === 'ici') expect(h.object.getObjectByName('ici-sockets'), `${label}: sockets`).toBeDefined();
              h.object.updateMatrixWorld(true);
              const all = new Box3().setFromObject(h.object);
              const base = new Box3().setFromObject(plinth!);
              expect(base.max.y, `${label}: plinth is the floor`).toBeLessThanOrEqual(all.min.y + 0.3 + 1e-3);
            }
            check(h, `${label} standalone`);
            layerUnchanged((c) => fn({}, THEME, c, spec), ctx, `${label} layer`);
          }
    });

    it('parallelism rank bricks grow to fill the plate when there are few ranks', async () => {
      const { rankBrickSize } = await import('./builders/glyphs');
      expect(rankBrickSize(1, 1, 1)).toEqual({ cx: 1, cy: 1, cz: 1 });
      const dense = rankBrickSize(4, 4, 4);
      expect(dense.cx).toBeCloseTo(1.5 / (4 + 3 * 0.6), 6);
      const thin = rankBrickSize(1, 1, 4);
      expect(thin.cx).toBeGreaterThan(dense.cx * 2.5);
      expect(Math.max(thin.cx, thin.cy, thin.cz) / Math.min(thin.cx, thin.cy, thin.cz)).toBeLessThanOrEqual(3.2 + 1e-9);
    });
  });

  it('micro visuals exist for embedding / posenc / norm / attention / kernel / ffn', () => {
    for (const [path, mod] of entries) {
      const slot = path.split('/')[2];
      if (['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn'].includes(slot)) expect(typeof mod.createMicroVisual, path).toBe('function');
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

  it('micro dioramas never sink below the stage floor (VIEW_ORIGIN.micro y = 5)', () => {
    for (const [path, mod] of entries) {
      const slot = path.split('/')[2] as SlotId;
      const fn = mod.createMicroVisual as Factory | undefined;
      if (!fn) continue;
      const h = fn({}, THEME, ctxFor(slot, 'micro', 'high'));
      h.object.updateMatrixWorld(true);
      const box = new Box3().setFromObject(h.object);
      expect(box.min.y, path).toBeGreaterThanOrEqual(-5.0 - 1e-3);
      h.dispose();
    }
  });
});

/* ───────────────────────── HeatFx, halos and the shared clock ───────────────────────── */

function kitHandle(over: { halo?: boolean } = {}) {
  const kit = createKit(THEME, ctxFor('norm', 'layer', 'high'), 'fx-test');
  const plain = clayMat(kit, '#3355aa');
  const inst = instanceClay(kit);
  kit.root.add(new Mesh(kit.bag.add(new BufferGeometry()), plain));
  let anim: Anim | null = null;
  const handle = finishKit(kit, {
    radius: 1,
    halo: over.halo === false ? false : { radius: 1, y: 0 },
    update: (a) => {
      anim = a;
    },
  });
  const halo = kit.root.getObjectByName('selection-halo') as Mesh | undefined;
  return { kit, handle, plain, inst, halo: halo?.material as MeshBasicMaterial | undefined, anim: () => anim! };
}

const near = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b) < 1e-4;

describe('HeatFx', () => {
  it('hover and selection light up clay with the heatmap off', () => {
    const { handle, plain, inst } = kitHandle();
    const f = frame();
    handle.update!(f);
    expect(plain.emissiveIntensity).toBe(0);
    expect(inst.emissiveIntensity).toBe(0);
    f.hovered = true;
    handle.update!(f);
    const hover = plain.emissiveIntensity;
    expect(hover).toBeGreaterThan(0);
    expect(inst.emissiveIntensity).toBeGreaterThan(0);
    f.selected = true;
    handle.update!(f);
    expect(plain.emissiveIntensity).toBeGreaterThan(hover);
    expect(plain.emissiveIntensity).toBeLessThan(0.5);
    f.hovered = false;
    f.selected = false;
    handle.update!(f);
    expect(plain.emissiveIntensity).toBe(0);
    handle.dispose();
  });

  it('heatmap on idle instanced clay stays under the bloom threshold', () => {
    const { handle, inst } = kitHandle();
    const f = frame();
    f.heatmap = true;
    f.severity = { kind: 'idle', score: 0 };
    handle.update!(f);
    expect(inst.emissiveIntensity).toBeGreaterThan(0);
    expect(inst.emissiveIntensity).toBeLessThan(1);
    f.severity = { kind: 'compute', score: 1 };
    handle.update!(f);
    expect(inst.emissiveIntensity).toBeGreaterThan(1);
    handle.dispose();
  });

  it('selection halo is dark ink on light stages and light on the night stage', () => {
    const { handle, halo } = kitHandle();
    const f = frame();
    f.selected = true;
    handle.update!(f);
    const ink = new Color(CLAY.ink);
    expect(halo!.visible).toBe(true);
    expect(near(halo!.color, ink)).toBe(true);
    f.night = true;
    handle.update!(f);
    expect(near(halo!.color, ink)).toBe(false);
    expect(near(halo!.color, new Color(CLAY.bone))).toBe(true);
    f.night = false;
    handle.update!(f);
    expect(near(halo!.color, ink)).toBe(true);
    handle.dispose();
  });
});

describe('shared animation clock', () => {
  function run(over: Partial<FrameState>, frames = 30) {
    const k = kitHandle({ halo: false });
    const f = { ...frame(), ...over };
    for (let i = 0; i < frames; i++) k.handle.update!(f);
    const a = k.anim();
    const out = { t: a.t, flow: a.flow, dir: a.dir };
    k.handle.dispose();
    return out;
  }

  it('speed × stepRate scale t and flow proportionally while playing', () => {
    const base = run({ playing: true });
    const fast = run({ playing: true, speed: 2, stepRate: 2 });
    expect(base.t).toBeGreaterThan(0);
    expect(fast.t / base.t).toBeCloseTo(4, 5);
    expect(fast.flow / base.flow).toBeCloseTo(4, 5);
  });

  it('paused holds flow still, keeps a gentle idle breath and turns toward the phase direction', () => {
    const paused = run({ playing: false, phase: 'backward', speed: 8 }, 120);
    expect(paused.flow).toBe(0);
    expect(paused.t).toBeCloseTo((120 / 60) * 0.18, 5);
    expect(paused.dir).toBeLessThan(-0.9);
  });

  it('backward playing integrates flow negatively', () => {
    const back = run({ playing: true, phase: 'backward' }, 120);
    expect(back.flow).toBeLessThan(0);
  });
});

/* ───────────────────────── Behaviour probes ───────────────────────── */

const fn = (part: string, name: 'createVisual' | 'createMicroVisual') => entries.find(([p]) => p.includes(part))![1][name] as Factory;
/** Builds, reads what `read` wants, then runs the full finite / dispose check. */
function probe<T>(f: Factory, p: Params, ctx: VisualBuildContext, label: string, read: (h: VisualHandle) => T): T {
  const h = f(p, THEME, ctx);
  const out = read(h);
  if (ctx.view === 'micro') {
    h.object.updateMatrixWorld(true);
    expect(new Box3().setFromObject(h.object).min.y, `${label}: micro floor`).toBeGreaterThanOrEqual(-5.0 - 1e-3);
  }
  check(h, label);
  return out;
}
const has = (name: string) => (h: VisualHandle) => !!h.object.getObjectByName(name);
const colorOf = (h: VisualHandle, name: string) => ((h.object.getObjectByName(name) as Mesh).material as MeshBasicMaterial).color.clone();
const matrices = (name: string) => (h: VisualHandle) => Array.from((h.object.getObjectByName(name) as InstancedMesh).instanceMatrix.array);
const countOf = (name: string) => (h: VisualHandle) => (h.object.getObjectByName(name) as InstancedMesh).count;

/* ───────────────────────── Behaviour: attention, posenc and attention kernels ───────────────────────── */

describe('attention / posenc / kernel behaviour', () => {
  /** An FP8-capable Blackwell part running an FP8 (or BF16) precision recipe. */
  const B200_FP8: AcceleratorSpec = { ...ACCELS[1], peakTflops: { bf16: 2250, fp8: 4500 } };
  const simDtype = (acc: AcceleratorSpec, dtype: 'fp8' | 'bf16') => {
    const s = fakeSim(acc, 512) as unknown as { context: Record<string, unknown> };
    s.context.numerics = { computeDtype: dtype };
    return s as unknown as SimulationResult;
  };

  it('flash: every generation, fp8 and tile size builds; fa4 has TMEM, fa3/fa4 prefetch, fp8 gold collar', () => {
    for (const view of ['layer', 'micro'] as const) {
      const f = fn('kernel/flash-attention.visual', view === 'micro' ? 'createMicroVisual' : 'createVisual');
      for (const version of ['fa2', 'fa3', 'fa4', 'auto'])
        for (const fp8Attention of [false, true])
          for (const tileSize of [32, 256])
            for (const sim of [null, simDtype(H100, 'bf16'), simDtype(B200_FP8, 'fp8')])
              probe(f, { version, fp8Attention, tileSize }, ctxFor('kernel', view, 'high', sim), `flash ${view} ${version} fp8=${fp8Attention} tile=${tileSize}`, () => 0);
      const b200 = simDtype(B200_FP8, 'fp8');
      expect(probe(f, { version: 'fa4' }, ctxFor('kernel', view, 'high', b200), 'fa4', has('tmem'))).toBe(true);
      expect(probe(f, { version: 'fa2' }, ctxFor('kernel', view, 'high', b200), 'fa2', has('tmem'))).toBe(false);
      expect(probe(f, { version: 'auto' }, ctxFor('kernel', view, 'high', b200), 'auto→fa4', has('tmem'))).toBe(true);
      expect(probe(f, { version: 'fa3' }, ctxFor('kernel', view, 'high', simDtype(H100, 'bf16')), 'fa3', has('tma-prefetch'))).toBe(true);
      expect(probe(f, { version: 'fa2' }, ctxFor('kernel', view, 'high'), 'fa2', has('tma-prefetch'))).toBe(false);
      expect(probe(f, { fp8Attention: true }, ctxFor('kernel', view, 'high', b200), 'fp8 b200', has('fp8-collar'))).toBe(true);
      expect(probe(f, { fp8Attention: true }, ctxFor('kernel', view, 'high', simDtype(B200_FP8, 'bf16')), 'fp8 off (bf16)', has('fp8-collar'))).toBe(false);
      expect(probe(f, { fp8Attention: true, version: 'fa2' }, ctxFor('kernel', view, 'high', b200), 'fp8 off (fa2)', has('fp8-collar'))).toBe(false);
      // More, smaller tiles at tile 32; Q/K/V/O at 256 × 128 in BF16 spill one SM's 228 KB.
      const small = probe(f, { tileSize: 32 }, ctxFor('kernel', view, 'high'), 'tile 32', countOf('flash-tiles'));
      const big = probe(f, { tileSize: 256 }, ctxFor('kernel', view, 'high'), 'tile 256', countOf('flash-tiles'));
      expect(small).toBeGreaterThan(big);
      const spill = probe(f, { tileSize: 256 }, ctxFor('kernel', view, 'high'), 'occ 256', (h) => colorOf(h, 'sram-occupancy'));
      const fits = probe(f, { tileSize: 128 }, ctxFor('kernel', view, 'high'), 'occ 128', (h) => colorOf(h, 'sram-occupancy'));
      expect(near(spill, new Color(THEME.accent.coral))).toBe(true);
      expect(near(fits, new Color(THEME.accent.teal))).toBe(true);
    }
  });

  it('eager: pipes grow with seqLen and the micro round trip stays above the floor', () => {
    for (const view of ['layer', 'micro'] as const) {
      const f = fn('kernel/eager-attention.visual', view === 'micro' ? 'createMicroVisual' : 'createVisual');
      for (const seqLen of [1024, 8192, 32768]) {
        const ctx = ctxFor('kernel', view, 'high');
        ctx.config.training.seqLen = seqLen;
        probe(f, {}, ctx, `eager ${view} L=${seqLen}`, () => 0);
      }
    }
  });

  it('MLA: rope key and c_Q follow ropeHeadDim and qLoraRank (layer and micro)', () => {
    for (const view of ['layer', 'micro'] as const) {
      const f = fn('attention/mla.visual', view === 'micro' ? 'createMicroVisual' : 'createVisual');
      const ctx = () => ctxFor('attention', view, 'high');
      expect(probe(f, { ropeHeadDim: 0 }, ctx(), `mla ${view} rope 0`, has('rope-key'))).toBe(false);
      expect(probe(f, { ropeHeadDim: 64 }, ctx(), `mla ${view} rope 64`, has('rope-key'))).toBe(true);
      expect(probe(f, { qLoraRank: 1536 }, ctx(), `mla ${view} q 1536`, has('c-q'))).toBe(true);
      expect(probe(f, { qLoraRank: 0 }, ctx(), `mla ${view} q 0`, has('c-q'))).toBe(false);
    }
  });

  it('RoPE rotaryPct leaves trailing bands idle; YaRN scaleFactor 1 drops the temperature collar', () => {
    const rope = fn('posenc/rope.visual', 'createVisual');
    const ropeMicro = fn('posenc/rope.visual', 'createMicroVisual');
    const ctx = (view: ZoomLevel) => ctxFor('posenc', view, 'high');
    const last = (h: VisualHandle) => {
      let i = 0;
      while (h.object.getObjectByName(`rotary-ring-${i + 1}`)) i++;
      return colorOf(h, `rotary-ring-${i}`);
    };
    const idle = new Color('#cfc8bd');
    expect(near(probe(rope, { rotaryPct: 0.5 }, ctx('layer'), 'rope 50%', last), idle)).toBe(true);
    expect(near(probe(rope, { rotaryPct: 1 }, ctx('layer'), 'rope 100%', last), idle)).toBe(false);
    expect(probe(rope, {}, ctx('layer'), 'rope ticks', has('rim-ticks'))).toBe(false);
    expect(probe(ropeMicro, { rotaryPct: 1 }, ctx('micro'), 'rope micro 100%', has('rel-wedge-4'))).toBe(true);
    expect(probe(ropeMicro, { rotaryPct: 0.5 }, ctx('micro'), 'rope micro 50%', has('rel-wedge-4'))).toBe(false);
    expect(probe(ropeMicro, { rotaryPct: 0.5 }, ctx('micro'), 'rope micro 50% first', has('rel-wedge-0'))).toBe(true);

    const yarn = fn('posenc/yarn.visual', 'createVisual');
    const yarnMicro = fn('posenc/yarn.visual', 'createMicroVisual');
    expect(probe(yarn, { scaleFactor: 1 }, ctx('layer'), 'yarn s=1', has('temperature-collar'))).toBe(false);
    expect(probe(yarn, { scaleFactor: 8 }, ctx('layer'), 'yarn s=8', has('temperature-collar'))).toBe(true);
    expect(probe(yarn, { scaleFactor: 8 }, ctx('layer'), 'yarn ticks', has('rim-ticks'))).toBe(true);
    // At s = 1 every hand runs at its original frequency, so no ghost hand is visible.
    const ghostScale = (h: VisualHandle) => {
      h.update?.({ ...frame(), time: 1 });
      return matrices('ghost-arrows')(h).filter((_, k) => k % 16 === 5).reduce((a, b) => a + Math.abs(b), 0);
    };
    expect(probe(yarnMicro, { scaleFactor: 1 }, ctx('micro'), 'yarn micro s=1', ghostScale)).toBe(0);
    expect(probe(yarnMicro, { scaleFactor: 32 }, ctx('micro'), 'yarn micro s=32', ghostScale)).toBeGreaterThan(0);
  });

  it('ALiBi micro responds to slopeBase; learned responds to seqLen > maxPositions', () => {
    const alibi = fn('posenc/alibi.visual', 'createMicroVisual');
    const steep = probe(alibi, { slopeBase: 16 }, ctxFor('posenc', 'micro', 'high'), 'alibi 16', matrices('bias-bars'));
    const flat = probe(alibi, { slopeBase: 1 }, ctxFor('posenc', 'micro', 'high'), 'alibi 1', matrices('bias-bars'));
    expect(steep).not.toEqual(flat);

    for (const view of ['layer', 'micro'] as const) {
      const f = fn('posenc/learned-absolute.visual', view === 'micro' ? 'createMicroVisual' : 'createVisual');
      const ctx = () => ctxFor('posenc', view, 'high');
      expect(probe(f, { maxPositions: 2048 }, ctx(), `learned ${view} overflow`, has('overflow-ghosts'))).toBe(true);
      expect(probe(f, { maxPositions: 16384 }, ctx(), `learned ${view} fits`, has('overflow-ghosts'))).toBe(false);
      const over = probe(f, { maxPositions: 2048 }, ctx(), `learned ${view} stop`, (h) => colorOf(h, 'lmax-stop'));
      const fits = probe(f, { maxPositions: 16384 }, ctx(), `learned ${view} stop fits`, (h) => colorOf(h, 'lmax-stop'));
      expect(near(over, new Color(THEME.accent.coral))).toBe(true);
      expect(near(fits, new Color(CLAY.navy))).toBe(true);
    }
  });
});

/* ───────────────────────── Behaviour: FFN / MoE, embedding and normalisation ───────────────────────── */

describe('ffn / embedding / norm behaviour', () => {
  /** Steps a handle `n` frames in `phase` (playing) and returns it for reading. */
  const run = (h: VisualHandle, phase: TrainingPhase, n: number, from = 0) => {
    const f = frame();
    for (let i = 0; i < n; i++) {
      f.time += f.dt;
      f.phase = phase;
      f.phaseT = Math.min(1, (from + i) / Math.max(1, n));
      h.update?.(f);
    }
    return h;
  };
  /** Instance `i`'s world-axis scale (column lengths) of a named InstancedMesh. */
  const scaleAt = (h: VisualHandle, name: string, i: number) => {
    const im = h.object.getObjectByName(name) as InstancedMesh;
    const m = new Matrix4();
    im.getMatrixAt(i, m);
    return new Vector3(new Vector3().setFromMatrixColumn(m, 0).length(), new Vector3().setFromMatrixColumn(m, 1).length(), new Vector3().setFromMatrixColumn(m, 2).length());
  };
  const posAt = (h: VisualHandle, name: string, i: number) => {
    const im = h.object.getObjectByName(name) as InstancedMesh;
    const m = new Matrix4();
    im.getMatrixAt(i, m);
    return new Vector3().setFromMatrixPosition(m);
  };
  const ffnCtx = (view: ZoomLevel) => ctxFor('ffn', view, 'high');

  it('gated FFNs stand as w-up / w-gate towers under a ⊙ cap and a w-down slab; slab count follows ffnDim', () => {
    for (const id of ['swiglu', 'geglu']) {
      const f = fn(`ffn/${id}.visual`, 'createVisual');
      for (const name of ['w-up', 'w-gate', 'gate-product', 'w-down', 'act-board', 'act-curve', 'token']) expect(probe(f, {}, ffnCtx('layer'), `${id} ${name}`, has(name)), `${id} ${name}`).toBe(true);
      const narrow = probe(f, { ffnDim: 4096 }, ffnCtx('layer'), `${id} narrow`, countOf('w-up'));
      const wide = probe(f, { ffnDim: 40960 }, ffnCtx('layer'), `${id} wide`, countOf('w-gate'));
      expect(narrow).toBe(2);
      expect(wide).toBe(10);
      expect(probe(f, {}, ffnCtx('layer'), `${id} no single stack`, has('ffn-width-slabs'))).toBe(false);
    }
  });

  it('plain MLP: one stack with the activation plaque and a w-down slab, gold bias collar and bias bars toggle', () => {
    const f = fn('ffn/relu-mlp.visual', 'createVisual');
    const micro = fn('ffn/relu-mlp.visual', 'createMicroVisual');
    expect(probe(f, {}, ffnCtx('layer'), 'mlp stack', has('ffn-width-slabs'))).toBe(true);
    expect(probe(f, {}, ffnCtx('layer'), 'mlp no gate', has('w-gate'))).toBe(false);
    for (const activation of ['relu', 'gelu'])
      for (const name of ['act-board', 'act-curve', 'token', 'w-down']) expect(probe(f, { activation }, ffnCtx('layer'), `mlp ${activation} ${name}`, has(name))).toBe(true);
    for (const [view, g] of [['layer', f], ['micro', micro]] as const) {
      expect(probe(g, { bias: true }, ffnCtx(view), `mlp ${view} bias`, has('ffn-bias'))).toBe(true);
      expect(probe(g, { bias: false }, ffnCtx(view), `mlp ${view} no bias`, has('ffn-bias'))).toBe(false);
    }
    expect(probe(micro, {}, ffnCtx('micro'), 'mlp micro single up shelf', has('gate'))).toBe(false);
  });

  it('FFN micro: hidden shelves widen with ffnDim; gated micros send two balls per unit', () => {
    const swiglu = fn('ffn/swiglu.visual', 'createMicroVisual');
    const narrow = probe(swiglu, { ffnDim: 4096 }, ffnCtx('micro'), 'swiglu micro narrow', countOf('up'));
    const wide = probe(swiglu, { ffnDim: 16384 }, ffnCtx('micro'), 'swiglu micro wide', countOf('up'));
    expect(wide).toBeGreaterThan(narrow);
    expect(probe(swiglu, { ffnDim: 16384 }, ffnCtx('micro'), 'swiglu balls', countOf('product-balls'))).toBe(2 * wide);
    expect(probe(swiglu, {}, ffnCtx('micro'), 'swiglu gate row', has('gate'))).toBe(true);
  });

  it('MoE: dispatch beads and combine puck, up to 8 shared experts, islands and the dense badge', () => {
    const f = fn('ffn/moe.visual', 'createVisual');
    expect(probe(f, { numExperts: 64, topK: 6 }, ffnCtx('layer'), 'moe beads', countOf('dispatch-beads'))).toBe(6);
    expect(probe(f, {}, ffnCtx('layer'), 'moe combine', has('combine-puck'))).toBe(true);
    expect(probe(f, { numShared: 8 }, ffnCtx('layer'), 'moe shared 8', countOf('shared-experts'))).toBe(8);
    expect(probe(f, { numShared: 0 }, ffnCtx('layer'), 'moe shared 0', has('shared-experts'))).toBe(false);
    expect(probe(f, { nodeLimit: 2 }, ffnCtx('layer'), 'moe islands', has('expert-islands'))).toBe(true);
    expect(probe(f, {}, ffnCtx('layer'), 'moe no islands', has('expert-islands'))).toBe(false);
    expect(probe(f, { denseLayers: 3 }, ffnCtx('layer'), 'moe dense badge', has('dense-layers-badge'))).toBe(true);
    expect(probe(f, { denseLayers: 0 }, ffnCtx('layer'), 'moe no dense badge', has('dense-layers-badge'))).toBe(false);
    // Beads leave the router in the first half of a forward third and are mid-arc (raised) by its middle.
    const mid = probe(f, { numExperts: 64, topK: 4 }, ffnCtx('layer'), 'moe beads move', (h) => {
      const f0 = { ...frame(), phase: 'forward' as const, phaseT: 0.08 };
      h.update?.(f0);
      return posAt(h, 'dispatch-beads', 0).y;
    });
    expect(mid).toBeGreaterThan(-2.5 + 0.5 + 0.3);
    // Bigger experts → bigger beans.
    const bean = (expertDim: number) => probe(f, { expertDim }, ffnCtx('layer'), `moe f_e ${expertDim}`, (h) => {
      const g = (h.object.getObjectByName('expert-pods') as InstancedMesh).geometry;
      g.computeBoundingBox();
      return g.boundingBox!.max.y;
    });
    expect(bean(4096)).toBeGreaterThan(bean(512));
  });

  it('MoE micro: K scales with E, shared columns pop, hot experts overflow a tight capacity', () => {
    const f = fn('ffn/moe.visual', 'createMicroVisual');
    // 256 experts squeezed onto 24 columns: top-8 scales to round(8·24/256) = 1 slot per token.
    expect(probe(f, { numExperts: 256, topK: 8 }, ffnCtx('micro'), 'moe micro E256', (h) => (h.object.getObjectByName('expert-load') as InstancedMesh).instanceMatrix.count)).toBe(12);
    expect(probe(f, { numShared: 2 }, ffnCtx('micro'), 'moe micro shared', countOf('shared-columns'))).toBe(24);
    expect(probe(f, { numShared: 0 }, ffnCtx('micro'), 'moe micro no shared', has('shared-columns'))).toBe(false);
    const coral = new Color(THEME.accent.coral);
    const overflow = (capacityFactor: number) =>
      probe(f, { numExperts: 24, topK: 4, capacityFactor }, ffnCtx('micro'), `moe micro C=${capacityFactor}`, (h) => {
        const im = h.object.getObjectByName('routing-matrix') as InstancedMesh;
        const c = new Color();
        let n = 0;
        for (let i = 0; i < im.count; i++) {
          im.getColorAt(i, c);
          if (near(c, coral)) n++;
        }
        return n;
      });
    expect(overflow(1.0)).toBeGreaterThan(0);
    expect(overflow(8)).toBe(0);
  });

  it('embedding: logit bars spike at the loss, the tie rod runs behind the layer, sheets follow vocab', () => {
    const f = fn('embedding/embedding.visual', 'createVisual');
    const ctx = () => ctxFor('embedding', 'layer', 'high');
    const heights = (phase: TrainingPhase) =>
      probe(f, {}, ctx(), `logits ${phase}`, (h) => {
        run(h, phase, 90);
        return Array.from({ length: 12 }, (_, i) => scaleAt(h, 'logit-bars', i).y);
      });
    const loss = heights('loss').sort((a, b) => b - a);
    expect(loss[0]).toBeGreaterThan(0.8);
    expect(loss[1]).toBeLessThan(0.2);
    expect(Math.max(...heights('forward'))).toBeLessThan(0.5);
    // Everything stays under the top of the layer (layerTopY − embeddingY in local space).
    const top = probe(f, {}, ctx(), 'logits under top', (h) => {
      run(h, 'loss', 90);
      h.object.updateMatrixWorld(true);
      return new Box3().setFromObject(h.object.getObjectByName('logit-bars')!).max.y;
    });
    expect(top).toBeLessThanOrEqual(LAYER_ANCHORS.layerTopY - LAYER_ANCHORS.embeddingY);
    const rodZ = probe(f, { tied: true }, ctx(), 'tied rod', (h) => {
      h.object.updateMatrixWorld(true);
      return new Box3().setFromObject(h.object.getObjectByName('tied-rod')!).max.z;
    });
    expect(rodZ).toBeLessThan(-0.8);
    expect(probe(f, { tied: false }, ctx(), 'untied', has('tied-rod'))).toBe(false);
    expect(probe(f, { vocabSize: 1024 }, ctx(), 'vocab 1k', countOf('vocab-sheets'))).toBe(2);
    expect(probe(f, { vocabSize: 1_000_000 }, ctx(), 'vocab 1M', countOf('vocab-sheets'))).toBe(5);
    // Biggest vocab: the LM-head fan stays within ~0.6 above the layer top (local; layerTopY − embeddingY).
    const topAt1M = probe(f, { vocabSize: 1_000_000, tied: true }, ctx(), 'vocab 1M top', (h) => {
      h.object.updateMatrixWorld(true);
      const b = new Box3();
      h.object.traverse((o) => { if ((o as { isMesh?: boolean }).isMesh && o.name !== 'selection-halo') b.expandByObject(o, true); });
      return b.max.y;
    });
    expect(topAt1M).toBeLessThan(LAYER_ANCHORS.layerTopY - LAYER_ANCHORS.embeddingY + 0.6);
  });

  it('embedding micro: lookup and LM-head tables, tied bridge only when tied', () => {
    const f = fn('embedding/embedding.visual', 'createMicroVisual');
    const ctx = () => ctxFor('embedding', 'micro', 'high');
    for (const name of ['embed-table', 'lm-table', 'softmax-bars', 'embed-vector', 'token-ids']) expect(probe(f, {}, ctx(), `embed micro ${name}`, has(name)), name).toBe(true);
    expect(probe(f, { tied: true }, ctx(), 'embed micro tied', has('tied-bridge'))).toBe(true);
    expect(probe(f, { tied: false }, ctx(), 'embed micro untied', has('tied-bridge'))).toBe(false);
    expect(probe(f, { vocabSize: 1_000_000 }, ctx(), 'embed micro big vocab', countOf('softmax-bars'))).toBeGreaterThan(probe(f, { vocabSize: 2048 }, ctx(), 'embed micro small vocab', countOf('softmax-bars')));
  });

  it('norm sites: post collars hug the residual spine, final norm only with pre / sandwich', () => {
    expect(NORM_SPINE_X).toBe(SPINE_X);
    for (const id of ['rmsnorm', 'layernorm']) {
      const f = fn(`norm/${id}.visual`, 'createVisual');
      const ctx = () => ctxFor('norm', 'layer', 'high');
      const xs = probe(f, { placement: 'post' }, ctx(), `${id} post`, (h) => [0, 1].map((i) => posAt(h, 'norm-rings', i)));
      for (const p of xs) expect(p.x).toBeCloseTo(SPINE_X, 5);
      [LAYER_ANCHORS.residual1Y, LAYER_ANCHORS.residual2Y].forEach((y, i) => expect(Math.abs(xs[i].y - (y + 0.52))).toBeLessThan(0.05));
      expect(probe(f, { placement: 'post' }, ctx(), `${id} post no final`, has('final-norm'))).toBe(false);
      expect(probe(f, { placement: 'pre' }, ctx(), `${id} pre final`, has('final-norm'))).toBe(true);
      expect(probe(f, { placement: 'sandwich' }, ctx(), `${id} sandwich final`, has('final-norm'))).toBe(true);
      expect(probe(f, { placement: 'sandwich' }, ctx(), `${id} sandwich collars`, countOf('norm-rings'))).toBe(4);
    }
    const dyt = fn('norm/dyt.visual', 'createVisual');
    expect(probe(dyt, { placement: 'post' }, ctxFor('norm', 'layer', 'high'), 'dyt post', has('final-norm'))).toBe(false);
    expect(probe(dyt, { placement: 'pre' }, ctxFor('norm', 'layer', 'high'), 'dyt pre', has('final-norm'))).toBe(true);
  });

  it('QK-norm rings follow the norm: one ball (RMS), stepped pair (Layer), no ball (DyT)', () => {
    const ctx = () => ctxFor('norm', 'layer', 'high');
    const p = { qkNorm: true };
    expect(probe(fn('norm/rmsnorm.visual', 'createVisual'), p, ctx(), 'qk rms', countOf('qk-norm-balls'))).toBe(2);
    expect(probe(fn('norm/layernorm.visual', 'createVisual'), p, ctx(), 'qk layer', countOf('qk-norm-balls'))).toBe(4);
    expect(probe(fn('norm/layernorm.visual', 'createVisual'), p, ctx(), 'qk layer inner', has('qk-norm-inner'))).toBe(true);
    expect(probe(fn('norm/dyt.visual', 'createVisual'), p, ctx(), 'qk dyt', has('qk-norm-balls'))).toBe(false);
  });

  it('DyT responds to α (squash saturates sooner) and each norm has its own micro instrument', () => {
    const dyt = fn('norm/dyt.visual', 'createVisual');
    const squash = (alpha: number) =>
      probe(dyt, { alpha }, ctxFor('norm', 'layer', 'high'), `dyt α=${alpha}`, (h) => {
        run(h, 'forward', 3);
        return 1 - (h.object.getObjectByName('dyt-collar') as Mesh).scale.y;
      });
    expect(Math.abs(squash(4))).toBeGreaterThan(Math.abs(squash(0.1)) * 3);
    const micro = (id: string) => fn(`norm/${id}.visual`, 'createMicroVisual');
    const ctx = () => ctxFor('norm', 'micro', 'high');
    expect(probe(micro('rmsnorm'), {}, ctx(), 'rms micro caliper', has('rms-caliper'))).toBe(true);
    expect(probe(micro('rmsnorm'), {}, ctx(), 'rms micro no mean', has('mean-bar'))).toBe(false);
    expect(probe(micro('layernorm'), {}, ctx(), 'ln micro mean', has('mean-bar'))).toBe(true);
    expect(probe(micro('layernorm'), {}, ctx(), 'ln micro var', has('var-caliper'))).toBe(true);
    expect(probe(micro('dyt'), {}, ctx(), 'dyt micro plates', has('tanh-plates'))).toBe(true);
    expect(probe(micro('dyt'), {}, ctx(), 'dyt micro no mean', has('mean-bar'))).toBe(false);
    for (const id of ['rmsnorm', 'layernorm', 'dyt']) {
      expect(probe(micro(id), {}, ctx(), `${id} raw`, countOf('raw-x'))).toBe(16);
      expect(probe(micro(id), {}, ctx(), `${id} out`, has('norm-y'))).toBe(true);
    }
    const curve = (alpha: number) =>
      probe(micro('dyt'), { alpha }, ctx(), `dyt micro α=${alpha}`, (h) => {
        const g = (h.object.getObjectByName('tanh-curve') as Mesh).geometry;
        g.computeBoundingBox();
        return g.boundingBox!.max.y - g.boundingBox!.min.y;
      });
    expect(curve(4)).toBeGreaterThan(curve(0.1));
  });

  it('new micros build at every quality and param variant within the micro floor', () => {
    for (const part of ['embedding/embedding', 'norm/rmsnorm', 'norm/layernorm', 'norm/dyt', 'ffn/relu-mlp', 'ffn/moe'])
      for (const quality of ['high', 'low'] as const)
        PARAM_VARIANTS.forEach((p, i) => probe(fn(`${part}.visual`, 'createMicroVisual'), p, ctxFor(part.split('/')[0] as SlotId, 'micro', quality), `${part} micro [${i},${quality}]`, () => 0));
  });
});

/* ───────────────────────── Behaviour: hardware cluster, fabrics, traffic ───────────────────────── */

describe('cluster layout / accelerators / fabrics / traffic', () => {
  const accel = (id: string) => acceleratorById(id)!;
  const clusterFn = () => fn('hardware/accelerator.visual', 'createVisual');
  const fabricFn = () => fn('fabric/fabric.visual', 'createVisual');
  const simFor = (acc: AcceleratorSpec, gpuCount: number, tp = 8) => {
    const s = fakeSim(acc, gpuCount) as unknown as { context: { parallel: Record<string, number> } };
    s.context.parallel = { ...s.context.parallel, tp };
    return s as unknown as SimulationResult;
  };
  /** Builds a cluster (optionally driving it), reads, then runs the full finite / dispose check. */
  function hw<T>(id: string, gpuCount: number, read: (h: VisualHandle) => T, sim: SimulationResult | null = null): T {
    const h = clusterFn()({ gpuCount }, THEME, ctxFor('hardware', 'cluster', 'high', sim), accel(id));
    const out = read(h);
    check(h, `${id}x${gpuCount}`);
    return out;
  }
  function fab<T>(id: string, accId: string, gpuCount: number, p: Params, read: (h: VisualHandle) => T): T {
    const h = fabricFn()(p, THEME, ctxFor('fabric', 'cluster', 'high', simFor(accel(accId), gpuCount)), fabricById(id)!);
    const out = read(h);
    check(h, `${id}/${accId}/${gpuCount}`);
    return out;
  }
  const all = (h: VisualHandle, name: string) => {
    const out: Object3D[] = [];
    h.object.traverse((o) => o.name === name && out.push(o));
    return out;
  };
  const total = (name: string) => (h: VisualHandle) => all(h, name).reduce((s, o) => s + ((o as InstancedMesh).count ?? 1), 0);
  const topOf = (name: string) => (h: VisualHandle) => {
    h.object.updateMatrixWorld(true);
    const b = new Box3();
    for (const o of all(h, name)) b.expandByObject(o, true);
    return b.max.y;
  };
  const tubes = (name: string) => (h: VisualHandle) => {
    const m = h.object.getObjectByName(name) as Mesh | undefined;
    const a = m?.geometry.getAttribute('aIdx');
    if (!a) return 0;
    let mx = -1;
    for (const v of a.array as Float32Array) if (v > mx) mx = v;
    return mx + 1;
  };

  it('clusterLayout groups scale-up domains and keeps 2–4 arg callers unchanged', () => {
    const plain = clusterLayout(64, 8);
    expect(plain.scaleUpGroups).toEqual(plain.nodePositions.map((_, i) => [i]));
    expect(clusterLayout(64, 8, 32, 7, 8).nodePositions).toEqual(plain.nodePositions);
    // Every node drawn: consecutive domains of ceil(domain / dpn) nodes.
    expect(clusterLayout(64, 4, 32, 7, 16).scaleUpGroups).toEqual([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]);
    // Capped multi-pod grid (512 × v6e: 2 pods of 256, 64 trays, 32 drawn): two stand-in pods.
    const multi = clusterLayout(512, 8, 32, 7, 256).scaleUpGroups;
    expect(multi).toHaveLength(2);
    expect(multi.flat()).toEqual(Array.from({ length: 32 }, (_, i) => i));
    // One pod bigger than the visible grid: a single domain.
    expect(clusterLayout(4096, 4, 32, 7, 8960).scaleUpGroups).toHaveLength(1);
  });

  it('nodeTopFor matches the top of every accelerator recipe (pads and ports land flush)', () => {
    expect(ACCELERATORS).toHaveLength(13);
    for (const spec of ACCELERATORS) {
      const top = nodeTopFor(spec);
      const measured = hw(spec.id, spec.devicesPerNode, (h) => {
        h.object.updateMatrixWorld(true);
        const b = new Box3();
        h.object.traverse((o) => {
          if ((o as Mesh).isMesh && o.name !== 'ground-plinth' && !o.name.startsWith('stage-platform')) b.expandByObject(o, true);
        });
        return b.max.y;
      });
      // One stage platform (0.35) under the node.
      expect(Math.abs(measured - (0.35 + top)), spec.id).toBeLessThan(0.03);
    }
    // Every accelerator gets its own recipe.
    expect(new Set(ACCELERATORS.map((a) => nodeRecipe(a).variant)).size).toBe(13);
  });

  it('Hopper: H800 keeps the 4-NVSwitch board with fewer, thinner NVLink traces; H200 has taller HBM3e', () => {
    const h100 = hw('h100', 8, (h) => ({ bus: total('scale-up-bus')(h), die: colorOf(h, 'gpu-dies').getHexString(), rate: (h.object.getObjectByName('scale-up-bus') as Mesh).userData.pulseRate as number, hbm: total('hbm-stacks')(h) }));
    const h800 = hw('h800', 8, (h) => ({ bus: total('scale-up-bus')(h), die: colorOf(h, 'gpu-dies').getHexString(), rate: (h.object.getObjectByName('scale-up-bus') as Mesh).userData.pulseRate as number, hbm: total('hbm-stacks')(h) }));
    expect(h100.bus).toBe(4);
    expect(h800.bus).toBe(4);
    expect(hw('h800', 8, total('nvlink-traces'))).toBeLessThan(hw('h100', 8, total('nvlink-traces')));
    expect(h800.die).not.toBe(h100.die);
    expect(h800.rate / h100.rate).toBeCloseTo(400 / 900, 2);
    expect(h100.hbm).toBe(48);
    expect(hw('h200', 8, has('hbm-caps'))).toBe(false);
    expect(hw('h200', 8, topOf('hbm-stacks'))).toBeGreaterThan(hw('h100', 8, topOf('hbm-stacks')) + 0.1);
  });

  it('Blackwell: twin reticles with NV-HBI seams, two NVSwitch-5s, taller B300 HBM on liquid', () => {
    for (const id of ['b200', 'b300']) {
      expect(hw(id, 8, total('gpu-dies')), id).toBe(16);
      expect(hw(id, 8, total('nv-hbi-seams')), id).toBe(8);
      expect(hw(id, 8, total('scale-up-bus')), id).toBe(2);
      expect(hw(id, 8, total('hbm-stacks')), id).toBe(64);
    }
    expect(hw('b300', 8, topOf('hbm-stacks'))).toBeGreaterThan(hw('b200', 8, topOf('hbm-stacks')) + 0.1);
    expect(hw('b200', 8, has('cooling-loops'))).toBe(false);
    expect(hw('b300', 8, has('cooling-loops'))).toBe(true);
    // A cold plate per GPU, fed from a low manifold rail along each GPU row; on-board ConnectX-8 NICs, 1:1.
    expect(hw('b300', 8, total('cold-plates'))).toBe(8);
    expect(nodeRecipe(accel('b300')).pipes).toHaveLength(2);
    expect(hw('b300', 8, total('nic-cages'))).toBe(8);
    expect(hw('b200', 8, has('nic-cages'))).toBe(false);
  });

  it('NVL72 racks keep 27 slots when part-filled (10 compute trays over the switches, 8 under); copper spine on both, denser on Rubin; NVLink pulse tracks 3.0 vs 1.8 TB/s', () => {
    const half = hw('gb300-nvl72', 36, (h) => ({
      switches: total('scale-up-bus')(h),
      shelves: total('tray-shelves')(h),
      dies: total('gpu-dies')(h),
      empty: total('empty-sockets')(h),
      cpus: total('cpu-tiles')(h),
      cables: total('nvlink-cable-spine')(h),
      seams: total('nv-hbi-seams')(h),
    }));
    // Blackwell Ultra is dual-die: two dies + one NV-HBI seam per GPU.
    expect(half).toEqual({ switches: 9, shelves: 18, dies: 72, empty: 36, cpus: 18, cables: 7, seams: 36 });
    // Switch trays sit above the 8 lowest compute trays and below the other 10.
    const r = nodeRecipe(accel('gb300-nvl72'));
    const ys = (name: string) => r.boxes[name]!.map((b) => b[1]);
    const swLo = Math.min(...ys('scale-up-bus')), swHi = Math.max(...ys('scale-up-bus'));
    expect(ys('tray-shelves').filter((y) => y < swLo)).toHaveLength(8);
    expect(ys('tray-shelves').filter((y) => y > swHi)).toHaveLength(10);
    expect(nodeRecipe(accel('gb300-nvl72')).boxes['hbm-stacks']!.every((b) => b[2] >= -0.6)).toBe(true);
    const rubin = hw('rubin-nvl72', 72, (h) => ({
      midplane: has('orthogonal-midplane')(h),
      cables: total('nvlink-cable-spine')(h),
      base4: total('hbm4-base-dies')(h),
      supply: has('coolant-supply')(h),
      ret: has('coolant-return')(h),
      reticles: total('gpu-dies')(h),
      rate: (h.object.getObjectByName('scale-up-bus') as Mesh).userData.pulseRate as number,
    }));
    // Vera Rubin NVL72 stays on the Oberon rack with the copper cable spine (the midplane is Kyber's).
    expect(rubin).toMatchObject({ midplane: false, cables: 12, base4: 288, supply: true, ret: true, reticles: 144 });
    expect(hw('gb300-nvl72', 72, has('hbm4-base-dies'))).toBe(false);
    const gbRate = hw('gb300-nvl72', 72, (h) => (h.object.getObjectByName('scale-up-bus') as Mesh).userData.pulseRate as number);
    // Scale-up pulse rate ∝ NVLink bandwidth: Rubin NVLink 6 ships at 3000 GB/s per GPU (Oct 2026 production
    // spec, down from the 3.6 TB/s CES figure) vs GB300's NVLink 5 at 1800 GB/s → 3000 / 1800 ≈ 1.667×.
    expect(rubin.rate / gbRate).toBeCloseTo(3000 / 1800, 2);
  });

  it('a part-filled HGX tray keeps its 8-slot chassis with dark sockets', () => {
    const four = hw('h100', 4, (h) => ({ pk: total('gpu-packages')(h), empty: total('empty-sockets')(h), w: new Box3().setFromObject(h.object.getObjectByName('node-trays')!).getSize(new Vector3()).x }));
    const eight = hw('h100', 8, (h) => ({ empty: has('empty-sockets')(h), w: new Box3().setFromObject(h.object.getObjectByName('node-trays')!).getSize(new Vector3()).x }));
    expect(four.pk).toBe(4);
    expect(four.empty).toBe(4);
    expect(eight.empty).toBe(false);
    expect(four.w).toBeCloseTo(eight.w, 5);
  });

  it('AMD OAM: IOD base dies under 8 XCDs, switchless Infinity Fabric full mesh', () => {
    for (const [id, iods] of [['mi300x', 32], ['mi325x', 32], ['mi355x', 16]] as const) {
      expect(hw(id, 8, total('iod-dies')), id).toBe(iods);
      expect(hw(id, 8, total('gpu-dies')), id).toBe(64);
      expect(hw(id, 8, has('scale-up-bus')), id).toBe(false);
      expect(hw(id, 8, tubes('if-mesh')), id).toBe(28);
    }
    expect(hw('mi325x', 8, has('heatsink-towers'))).toBe(true);
    expect(hw('mi325x', 8, has('hbm-caps'))).toBe(false);
    expect(hw('mi355x', 8, has('cold-plates'))).toBe(true);
    expect(hw('mi355x', 8, has('cooling-loops'))).toBe(true);
    expect(hw('mi300x', 8, has('cooling-loops'))).toBe(false);
    expect(hw('mi355x', 8, topOf('hbm-stacks'))).toBeGreaterThan(hw('mi300x', 8, topOf('hbm-stacks')) + 0.1);
  });

  it('TPU trays: v6e is a planar 2×4 air-cooled grid, v5p / v7 carry 3D torus rings on liquid (no OCS on the tray)', () => {
    const v6e = hw('tpu-v6e', 8, (h) => {
      const m = h.object.getObjectByName('gpu-dies') as InstancedMesh;
      const xs = new Set<string>(), zs = new Set<string>();
      const mat = new Matrix4(), p = new Vector3();
      for (let i = 0; i < m.count; i++) {
        m.getMatrixAt(i, mat);
        p.setFromMatrixPosition(mat);
        xs.add(p.x.toFixed(2));
        zs.add(p.z.toFixed(2));
      }
      return { cols: xs.size, rows: zs.size, hbm: total('hbm-stacks')(h), rings: has('ici-rings')(h), prisms: has('ocs-prisms')(h), cool: has('cooling-loops')(h), fins: has('heatsink-towers')(h) };
    });
    expect(v6e).toEqual({ cols: 4, rows: 2, hbm: 16, rings: false, prisms: false, cool: false, fins: true });
    const v5p = hw('tpu-v5p', 4, (h) => ({ hbm: total('hbm-stacks')(h), rings: total('ici-rings')(h), prisms: has('ocs-prisms')(h), cool: has('cooling-loops')(h), dies: total('gpu-dies')(h) }));
    expect(v5p).toEqual({ hbm: 16, rings: 1, prisms: false, cool: true, dies: 4 });
    const v7 = hw('tpu-v7', 4, (h) => ({ hbm: total('hbm-stacks')(h), rings: total('ici-rings')(h), prisms: has('ocs-prisms')(h), dies: total('gpu-dies')(h) }));
    expect(v7).toEqual({ hbm: 32, rings: 2, prisms: false, dies: 8 });
  });

  it('dies inside a node shimmer out of step under tensor parallelism', () => {
    const spread = (tp: number) =>
      hw('h100', 8, (h) => {
        drive(h);
        const m = h.object.getObjectByName('gpu-dies') as InstancedMesh;
        const ys = Array.from({ length: m.count }, (_, i) => m.instanceMatrix.array[i * 16 + 13]);
        return Math.max(...ys) - Math.min(...ys);
      }, simFor(accel('h100'), 8, tp));
    // Two GPU rows share the same rest height, so any spread is the TP stagger.
    expect(spread(1)).toBeLessThan(1e-6);
    expect(spread(8)).toBeGreaterThan(1e-3);
  });

  it('TPU ICI: third torus axis only on 3D tori, DCN bridges between pods', () => {
    expect(fab('tpu-ici', 'tpu-v5p', 64, {}, has('ici-z-loops'))).toBe(true);
    expect(fab('tpu-ici', 'tpu-v6e', 64, {}, has('ici-z-loops'))).toBe(false);
    expect(fab('tpu-ici', 'tpu-v6e', 64, {}, has('dcn-bridges'))).toBe(false);
    expect(fab('tpu-ici', 'tpu-v6e', 512, {}, has('dcn-bridges'))).toBe(true);
    expect(fab('tpu-ici', 'tpu-v6e', 512, {}, total('dcn-gateways'))).toBe(2);
    // Torus links stay inside each pod; only the DCN bridges cross between them.
    expect(fab('tpu-ici', 'tpu-v6e', 512, {}, tubes('fabric-cables'))).toBeGreaterThan(0);
    expect(fab('tpu-ici', 'tpu-v6e', 512, {}, tubes('dcn-bridges'))).toBeGreaterThan(2);
  });

  it('spine-leaf fabrics respond to nicsPerGpu and oversubscription', () => {
    for (const id of ['ib-ndr', 'ib-xdr', 'roce-800']) {
      // Rail-optimised: 8 drawn rails (8 GPUs × NICs, capped at 8 leaves); more NICs
      // per GPU speed the bands up (bandwidth) rather than adding leaves past the 8 drawn.
      const speed = (h: VisualHandle) => ((h.object.getObjectByName('fabric-cables') as Mesh).material as ShaderMaterial).uniforms.uSpeed.value as number;
      // Cluster view: 32 trunks (one per node) + 3 trays (one per column pair) + 3 × 8 fan cables.
      expect(fab(id, 'h100', 256, { nicsPerGpu: 1 }, tubes('fabric-cables')), id).toBe(32 + 3 + 3 * 8);
      expect(fab(id, 'h100', 256, { nicsPerGpu: 1 }, total('leaf-switches')), id).toBe(8);
      expect(fab(id, 'h100', 256, { nicsPerGpu: 4 }, speed), id).toBeGreaterThan(fab(id, 'h100', 256, { nicsPerGpu: 1 }, speed));
      expect(fab(id, 'h100', 256, { oversubscription: 1 }, total('spine-switches')), id).toBe(8);
      expect(fab(id, 'h100', 256, { oversubscription: 4 }, total('spine-switches')), id).toBe(2);
    }
    expect(fab('ib-xdr', 'h100', 256, {}, total('spine-ports'))).toBe(16);
    expect(fab('ib-ndr', 'h100', 256, {}, total('spine-ports'))).toBe(8);
    const jitter = (id: string) => fab(id, 'h100', 64, {}, (h) => 'JITTER' in ((h.object.getObjectByName('fabric-cables') as Mesh).material as ShaderMaterial).defines);
    expect(jitter('roce-400')).toBe(false); // RoCEv2 + PFC is lossless: ECN tint and PFC pauses, no lossy flicker
    expect(jitter('roce-800')).toBe(false);
    expect(jitter('ib-ndr')).toBe(false);
  });

  it('sync boosts the fabric bands without clipping under the beam 3.2 ceiling', () => {
    const peaks = (id: string) =>
      fab(id, 'h100', 256, { nicsPerGpu: 8 }, (h) => {
        const mat = (h.object.getObjectByName('fabric-cables') as Mesh).material as ShaderMaterial;
        const f = frame();
        let fwd = 0, sync = 0;
        for (const phase of ['forward', 'sync'] as const)
          for (let i = 0; i < 90; i++) {
            f.time += f.dt;
            f.phase = phase;
            h.update?.(f);
            const v = mat.uniforms.uIntensity.value as number;
            if (phase === 'sync') sync = Math.max(sync, v);
            else fwd = Math.max(fwd, v);
          }
        return { fwd, sync };
      });
    const ndr = peaks('ib-ndr'), xdr = peaks('ib-xdr');
    for (const p of [ndr, xdr]) {
      expect(p.fwd).toBeLessThan(1.5);
      expect(p.sync).toBeGreaterThan(p.fwd * 1.5);
      expect(p.sync).toBeLessThan(3.2);
    }
    expect(xdr.sync).toBeGreaterThan(ndr.sync);
  });

  describe('traffic lanes', () => {
    // 4 × 4 grid, two pipeline stages by column (cols 0–1, 2–3).
    const positions = Array.from({ length: 16 }, (_, i): [number, number, number] => [(i % 4) * 7, 1, Math.floor(i / 4) * 7]);
    const base: LaneInput = { positions, cols: 4, stageOf: positions.map((_, i) => (i % 4 < 2 ? 0 : 1)), devicesPerNode: 8, tp: 1, cp: 1, pp: 2, dp: 4, ep: 1, virtualStages: 1, schedule: '1f1b', zeroStage: 1, hasEpTraffic: false };
    const stageAt = (p: readonly number[]) => (Math.round(p[0] / 7) < 2 ? 0 : 1);

    it('TP: shuttles inside a node, arcs between nodes once TP spans nodes', () => {
      const intra = buildLanes({ ...base, tp: 8 }).filter((l) => l.kind === 'tp');
      expect(intra.length).toBeGreaterThan(0);
      expect(intra.every((l) => l.height === 0.45 && l.both)).toBe(true);
      const cross = buildLanes({ ...base, tp: 16 }).filter((l) => l.kind === 'tp');
      expect(cross.length).toBeGreaterThan(0);
      expect(cross.every((l) => l.height === 0.7 && stageAt(l.from) === stageAt(l.to))).toBe(true);
      expect(laneActivity({ kind: 'tp' }, 'forward')).toBe(1);
      expect(laneActivity({ kind: 'tp' }, 'sync')).toBe(0);
    });

    it('DP rings stay inside a stage and follow the ZeRO stage', () => {
      const dp = buildLanes(base).filter((l) => l.kind === 'dp');
      expect(dp.length).toBeGreaterThan(0);
      expect(dp.every((l) => stageAt(l.from) === stageAt(l.to))).toBe(true);
      expect(laneActivity({ kind: 'dp' }, 'forward', 1)).toBe(0);
      expect(laneActivity({ kind: 'dp' }, 'sync', 1)).toBe(1);
      expect(laneActivity({ kind: 'dp' }, 'backward', 2)).toBe(1);
      expect(laneActivity({ kind: 'dp' }, 'forward', 2)).toBe(0);
      expect(laneActivity({ kind: 'dp' }, 'forward', 3)).toBe(1);
    });

    it('PP: interleaved adds loop-backs, DualPipe runs both ways at once', () => {
      const plain = buildLanes(base).filter((l) => l.kind === 'pp');
      const inter = buildLanes({ ...base, virtualStages: 2, schedule: 'interleaved' }).filter((l) => l.kind === 'pp');
      expect(plain.some((l) => l.height === 2.8)).toBe(false);
      expect(inter.filter((l) => l.height === 2.8)).toHaveLength(4);
      const dual = buildLanes({ ...base, schedule: 'dualpipe' }).filter((l) => l.kind === 'pp');
      expect(dual.every((l) => l.both && l.dualpipe)).toBe(true);
      expect(laneActivity(dual[0], 'backward')).toBe(1);
      expect(laneActivity(plain[0], 'backward')).toBe(-1);
    });

    it('CP rings and EP chords stay inside a stage; EP only on MoE', () => {
      const cp = buildLanes({ ...base, cp: 2 }).filter((l) => l.kind === 'cp');
      expect(cp.length).toBeGreaterThan(0);
      expect(cp.every((l) => stageAt(l.from) === stageAt(l.to))).toBe(true);
      expect(laneActivity(cp[0], 'backward')).toBe(-1);
      expect(buildLanes({ ...base, ep: 8, hasEpTraffic: false }).some((l) => l.kind === 'ep')).toBe(false);
      const ep = buildLanes({ ...base, ep: 8, hasEpTraffic: true }).filter((l) => l.kind === 'ep');
      expect(ep.length).toBeGreaterThan(0);
      expect(ep.every((l) => stageAt(l.from) === stageAt(l.to))).toBe(true);
    });

    it('stays bounded and still draws on a single node', () => {
      const big = Array.from({ length: 32 }, (_, i): [number, number, number] => [(i % 6) * 7, 1, Math.floor(i / 6) * 7]);
      const lanes = buildLanes({ ...base, positions: big, cols: 6, stageOf: big.map((_, i) => Math.floor((i % 6) / 3)), tp: 16, cp: 4, dp: 64, ep: 16, hasEpTraffic: true, schedule: 'interleaved', virtualStages: 2 });
      expect(lanes.length).toBeLessThanOrEqual(128);
      const one = buildLanes({ ...base, positions: [[0, 1, 0]], stageOf: [0], cols: 1, tp: 4, dp: 2, cp: 2 });
      expect(new Set(one.map((l) => l.kind))).toEqual(new Set(['tp', 'cp', 'dp']));
    });
  });
});

/* ───────────────────────── Behaviour: policy dais glyphs ───────────────────────── */

describe('policy dais glyphs (precision / optimizer / recompute / parallelism)', () => {
  const POLICY: Record<string, string[]> = {
    precision: ['fp32', 'bf16', 'fp8', 'nvfp4'],
    optimizer: ['adamw', 'adam8bit', 'muon', 'adafactor'],
    recompute: ['recompute-none', 'recompute-selective', 'recompute-full'],
    parallelism: ['ddp', 'zero1', 'zero2', 'zero3'],
  };
  const glyph = (slot: string, id: string) => fn(`${slot}/${id}.visual`, 'createVisual');
  /** Context with some slots swapped to other modules (e.g. precision → fp32, ffn → moe). */
  const ctxWith = (slot: SlotId, swap: Partial<Record<SlotId, string>> = {}, sim: SimulationResult | null = null, gpuCount?: number) => {
    const ctx = ctxFor(slot, 'layer', 'high', sim);
    for (const [k, id] of Object.entries(swap)) ctx.config.slots[k as SlotId] = { moduleId: id!, params: {} };
    if (gpuCount !== undefined) ctx.config.slots.hardware.params = { gpuCount };
    return ctx;
  };
  function build<T>(slot: SlotId, id: string, p: Params, read: (h: VisualHandle) => T, ctx = ctxWith(slot)): T {
    const h = glyph(slot, id)(p, THEME, ctx);
    const out = read(h);
    check(h, `${id} ${JSON.stringify(p)}`);
    return out;
  }
  /** Runs `frames` frames of one phase at a fixed phaseT (playing, so activity settles near 1). */
  const run = (h: VisualHandle, phase: TrainingPhase, phaseT = 0.5, frames = 60, f = frame()) => {
    for (let i = 0; i < frames; i++) {
      f.time += f.dt;
      f.phase = phase;
      f.phaseT = typeof phaseT === 'number' ? phaseT : 0.5;
      h.update?.(f);
    }
    return f;
  };
  const scaleX = (im: InstancedMesh, i: number) => {
    const m = new Matrix4();
    im.getMatrixAt(i, m);
    return new Vector3().setFromMatrixColumn(m, 0).length();
  };
  const colorCount = (im: InstancedMesh, hex: string) => {
    const want = new Color(hex).getHex();
    const c = new Color();
    let n = 0;
    for (let i = 0; i < im.count; i++) {
      im.getColorAt(i, c);
      if (c.getHex() === want) n++;
    }
    return n;
  };
  const im = (h: VisualHandle, name: string) => h.object.getObjectByName(name) as InstancedMesh;

  it('every policy glyph stays inside its dais shelf for all params and frames', () => {
    const variants: Params[] = [
      {},
      { tf32: false, fp32Grads: true, recipe: 'blockwise', fp8Activations: true, bf16LayerPct: 50, hadamard: true, stochasticRounding: true, stateDtype: 'bf16', blockSize: 64, nsSteps: 10, adamwFraction: 0.5, factored: false, momentum: true, checkpointedPct: 50, tp: 64, pp: 16, cp: 8, ep: 64, virtualStages: 16, schedule: 'interleaved' },
      { recipe: 'mxfp8', bf16LayerPct: 0, hadamard: false, stochasticRounding: false, blockSize: 8192, nsSteps: 1, adamwFraction: 0, momentum: true, checkpointedPct: 0, tp: 4, pp: 4, cp: 2, ep: 8, schedule: 'dualpipe' },
    ];
    for (const [slot, ids] of Object.entries(POLICY))
      for (const id of ids)
        for (const p of variants)
          for (const swap of [{}, { ffn: 'moe', kernel: 'eager-attention', precision: 'fp32' }]) {
            const h = glyph(slot, id)(p, THEME, ctxWith(slot as SlotId, swap));
            const f = frame();
            const box = new Box3();
            for (const phase of PHASES)
              for (let k = 0; k <= 10; k++) {
                f.time += 0.37;
                f.phase = phase;
                f.phaseT = k / 10;
                h.update?.(f);
                h.object.updateMatrixWorld(true);
                box.union(new Box3().setFromObject(h.object));
              }
            const label = `${id} ${JSON.stringify(p).slice(0, 40)} ${JSON.stringify(swap)}`;
            expect(box.min.y, label).toBeGreaterThanOrEqual(-1.2);
            expect(box.max.y, label).toBeLessThanOrEqual(2.38);
            for (const v of [box.min.x, box.max.x, box.min.z, box.max.z]) expect(Math.abs(v), label).toBeLessThanOrEqual(1.38);
            h.dispose();
          }
  });

  it('slotDepsKey rebuilds optimizer on precision / parallelism and parallelism on the FFN module', () => {
    const a = config();
    const b = config();
    b.slots.precision = { moduleId: 'fp32', params: {} };
    expect(slotDepsKey('optimizer', a)).not.toBe(slotDepsKey('optimizer', b));
    const c = config();
    c.slots.ffn = { moduleId: 'moe', params: {} };
    expect(slotDepsKey('parallelism', a)).not.toBe(slotDepsKey('parallelism', c));
    expect(slotDepsKey('optimizer', config({ dModel: 8192 }))).not.toBe(slotDepsKey('optimizer', a));
  });

  describe('precision', () => {
    it('FP32: TF32 recesses the 13 trailing mantissa tiles and speeds the pulse', () => {
      const read = (tf32: boolean) =>
        build('precision', 'fp32', { tf32 }, (h) => {
          run(h, 'forward');
          const cells = im(h, 'bit-cells');
          let small = 0;
          for (let i = 0; i < cells.count; i++) if (scaleX(cells, i) < 0.15) small++;
          return {
            n: cells.count,
            small,
            idle: colorCount(cells, CLAY_IDLE),
            gold: colorCount(cells, THEME.accent.gold),
            rate: h.object.getObjectByName('word-wall')!.userData.waveRate,
          };
        });
      const on = read(true), off = read(false);
      expect(on).toMatchObject({ n: 32, small: 13, idle: 13, gold: 8, rate: 3 });
      expect(off).toMatchObject({ n: 32, small: 0, idle: 0, gold: 8, rate: 1 });
      // A sim that resolves TF32 off (no TF32 support) wins over the param.
      const sim = fakeSim(H100, 8) as unknown as { context: Record<string, unknown> };
      sim.context.numerics = { computeDtype: 'fp32' };
      expect(build('precision', 'fp32', { tf32: true }, (h) => colorCount(im(h, 'bit-cells'), CLAY_IDLE), ctxWith('precision', {}, sim as unknown as SimulationResult))).toBe(0);
      expect(build('precision', 'fp32', {}, has('master-ring'))).toBe(false);
    });

    it('BF16: 8 gold exponent tiles like FP32, master ring, optional FP32 gradient ring', () => {
      expect(build('precision', 'bf16', {}, (h) => colorCount(im(h, 'bit-cells'), THEME.accent.gold))).toBe(8);
      expect(build('precision', 'bf16', {}, has('master-ring'))).toBe(true);
      expect(build('precision', 'bf16', { fp32Grads: false }, has('fp32-grad-ring'))).toBe(false);
      const swell = build('precision', 'bf16', { fp32Grads: true }, (h) => {
        const ring = h.object.getObjectByName('fp32-grad-ring')!;
        run(h, 'forward');
        const fwd = ring.scale.z;
        run(h, 'backward');
        return { fwd, bwd: ring.scale.z };
      });
      expect(swell.bwd).toBeGreaterThan(swell.fwd + 0.5);
    });

    it('FP8: the hybrid recipe flips E4M3 forward to E5M2 backward; recipe and activation cache change the build', () => {
      const flip = build('precision', 'fp8', { recipe: 'tensorwise' }, (h) => {
        const cells = im(h, 'bit-cells');
        run(h, 'forward', 0.5, 3);
        const fwd = { gold: colorCount(cells, THEME.accent.gold), cyan: colorCount(cells, THEME.accent.cyan) };
        run(h, 'backward', 0.5, 3);
        const bwd = { gold: colorCount(cells, THEME.accent.gold), cyan: colorCount(cells, THEME.accent.cyan) };
        run(h, 'forward', 0.5, 3);
        return { n: cells.count, fwd, bwd, again: colorCount(cells, THEME.accent.gold) };
      });
      expect(flip).toEqual({ n: 8, fwd: { gold: 4, cyan: 3 }, bwd: { gold: 5, cyan: 2 }, again: 4 });
      const block = build('precision', 'fp8', { recipe: 'blockwise' }, (h) => {
        run(h, 'backward', 0.5, 3);
        return colorCount(im(h, 'bit-cells'), THEME.accent.gold);
      });
      expect(block).toBe(4);
      expect(build('precision', 'fp8', { recipe: 'tensorwise' }, countOf('scale-markers'))).toBe(1);
      expect(build('precision', 'fp8', { recipe: 'blockwise' }, countOf('scale-markers'))).toBe(8);
      expect(build('precision', 'fp8', { recipe: 'mxfp8' }, countOf('scale-markers'))).toBe(4);
      const cache = (fp8Activations: boolean) => build('precision', 'fp8', { fp8Activations }, (h) => h.object.getObjectByName('act-cache')!.scale.y);
      expect(cache(false)).toBeCloseTo(cache(true) * 2, 5);
      expect(build('precision', 'fp8', {}, has('master-ring'))).toBe(true);
    });

    it('NVFP4: block-scale tile, tensor-scale apex, Hadamard frame and stochastic-rounding dither follow params', () => {
      const base = build('precision', 'nvfp4', {}, (h) => ({ n: countOf('bit-cells')(h), block: has('block-scale')(h), apex: has('tensor-scale')(h), master: has('master-ring')(h) }));
      expect(base).toEqual({ n: 4, block: true, apex: true, master: true });
      expect(build('precision', 'nvfp4', { bf16LayerPct: 50 }, has('bf16-cap'))).toBe(false);
      const twist = (hadamard: boolean) =>
        build('precision', 'nvfp4', { hadamard }, (h) => {
          run(h, 'backward');
          return { frame: has('hadamard-frame')(h), ry: h.object.getObjectByName('hadamard-twist')!.rotation.y };
        });
      const on = twist(true), off = twist(false);
      expect(on.frame).toBe(true);
      expect(on.ry).toBeCloseTo(Math.PI / 4, 2);
      expect(off).toEqual({ frame: false, ry: 0 });
      // Stochastic rounding dithers the shards in backward only.
      const jitter = (stochasticRounding: boolean) =>
        build('precision', 'nvfp4', { stochasticRounding }, (h) => {
          const cells = im(h, 'bit-cells');
          const f = run(h, 'backward', 0.5, 2);
          const a = Array.from(cells.instanceMatrix.array);
          run(h, 'backward', 0.5, 12, f); // ≥ 2 dither ticks (12 Hz) later
          const b = Array.from(cells.instanceMatrix.array);
          // Compare face-plane positions only (tiles never rotate; the pulse lifts them in z).
          let d = 0;
          for (let i = 0; i < cells.count; i++) for (const k of [12, 13]) d = Math.max(d, Math.abs(a[i * 16 + k] - b[i * 16 + k]));
          return d;
        });
      expect(jitter(true)).toBeGreaterThan(1e-3);
      expect(jitter(false)).toBeLessThan(1e-6);
    });
  });

  describe('optimizer', () => {
    it('every optimizer erupts in sync; the master ring follows the precision policy', () => {
      for (const id of POLICY.optimizer) {
        const rates = build('optimizer', id, { momentum: true }, (h) => {
          const f = run(h, 'forward', 0.5, 2);
          const c0 = h.object.userData.optClock as number;
          run(h, 'forward', 0.5, 60, f);
          const c1 = h.object.userData.optClock as number;
          run(h, 'sync', 0.5, 60, f);
          const c2 = h.object.userData.optClock as number;
          return { fwd: c1 - c0, sync: c2 - c1 };
        });
        expect(rates.sync / rates.fwd, id).toBeGreaterThan(3);
      }
      for (const id of ['adamw', 'adam8bit']) {
        expect(build('optimizer', id, {}, has('master-ring')), id).toBe(true);
        expect(build('optimizer', id, {}, has('master-ring'), ctxWith('optimizer', { precision: 'fp32' })), `${id} fp32`).toBe(false);
      }
      // A sim's numerics win over the module id.
      const sim = fakeSim(H100, 8) as unknown as { context: Record<string, unknown> };
      sim.context.numerics = { masterWeightBytes: 0 };
      expect(build('optimizer', 'adamw', {}, has('master-ring'), ctxWith('optimizer', {}, sim as unknown as SimulationResult))).toBe(false);
    });

    it('AdamW: BF16 state thins the m pointer; sync squeezes the parameter orb (weight decay)', () => {
      const r = (stateDtype: string) => build('optimizer', 'adamw', { stateDtype }, (h) => ((h.object.getObjectByName('moment-m-head') as Mesh).geometry as ConeGeometry).parameters.radius);
      expect(r('fp32')).toBeCloseTo(0.078, 5);
      expect(r('bf16')).toBeCloseTo(0.078 * Math.SQRT1_2, 5);
      const squeeze = build('optimizer', 'adamw', {}, (h) => {
        run(h, 'sync', 0.5, 2);
        return h.object.getObjectByName('param-orb')!.scale.x;
      });
      expect(squeeze).toBeCloseTo(0.88, 3);
    });

    it('8-bit Adam: absmax studs ring the dish rim, more of them for finer blocks', () => {
      const fine = build('optimizer', 'adam8bit', { blockSize: 64 }, countOf('quant-blocks'));
      const coarse = build('optimizer', 'adam8bit', { blockSize: 8192 }, countOf('quant-blocks'));
      expect(fine).toBe(28);
      expect(coarse).toBe(8);
      expect(build('optimizer', 'adam8bit', {}, countOf('quant-blocks'))).toBe(12);
      const radii = build('optimizer', 'adam8bit', { blockSize: 256 }, (h) => {
        const q = im(h, 'quant-blocks');
        const m = new Matrix4(), p = new Vector3();
        return Array.from({ length: q.count }, (_, i) => {
          q.getMatrixAt(i, m);
          p.setFromMatrixPosition(m);
          return [Math.hypot(p.x, p.z), p.y];
        });
      });
      // On the rim bead (bowl radius 0.9 + half the 0.035 wall), all at one height.
      expect(radii.every(([r, y]) => Math.abs(r - 0.9175) < 1e-3 && Math.abs(y - radii[0][1]) < 1e-6)).toBe(true);
    });

    it('Muon: one puck per NS step, the ellipsoid snaps toward the unit sphere in sync', () => {
      expect(build('optimizer', 'muon', { nsSteps: 3 }, countOf('ns-pucks'))).toBe(3);
      expect(build('optimizer', 'muon', { nsSteps: 8 }, countOf('ns-pucks'))).toBe(8);
      const snap = (nsSteps: number) =>
        build('optimizer', 'muon', { nsSteps }, (h) => {
          const orb = h.object.getObjectByName('param-orb')!;
          const f = run(h, 'forward', 0.5, 2);
          const skew = orb.scale.toArray();
          run(h, 'sync', 0.3, 1, f);
          const mid = orb.scale.toArray();
          run(h, 'sync', 0.99, 1, f);
          const end = orb.scale.toArray();
          const gimbal = h.object.getObjectByName('ns-gimbal')!.rotation;
          return { skew, mid, end, gimbal: Math.abs(gimbal.x) + Math.abs(gimbal.y) + Math.abs(gimbal.z) };
        });
      const s = snap(8);
      expect(s.skew).toEqual([1.5, 0.45, 1.0]);
      const off = (v: number[]) => Math.max(...v.map((x) => Math.abs(x - 1)));
      expect(off(s.mid)).toBeLessThan(off(s.skew));
      expect(off(s.end)).toBeLessThan(0.01);
      expect(s.gimbal).toBeLessThan(1e-9);
      // One NS step leaves the momentum visibly un-orthogonal.
      expect(off(snap(1).end)).toBeGreaterThan(0.05);
      expect(build('optimizer', 'muon', { adamwFraction: 0 }, has('adamw-moon'))).toBe(false);
      expect(build('optimizer', 'muon', { adamwFraction: 0.1 }, has('adamw-moon'))).toBe(true);
    });

    it('Adafactor: the dish stands on its post; factored bars + outer product vs full second moment', () => {
      const f = build('optimizer', 'adafactor', { factored: true }, (h) => ({ post: h.object.getObjectByName('dish-post')!.visible, bars: countOf('factor-bars')(h), op: countOf('outer-product')(h), full: has('full-second-moment')(h) }));
      expect(f).toEqual({ post: true, bars: 12, op: 36, full: false });
      const u = build('optimizer', 'adafactor', { factored: false }, (h) => ({ bars: has('factor-bars')(h), full: countOf('full-second-moment')(h) }));
      expect(u).toEqual({ bars: false, full: 36 });
      // The post reaches from the plinth to the underside of the raised dish.
      const gap = build('optimizer', 'adafactor', {}, (h) => {
        h.object.updateMatrixWorld(true);
        const post = new Box3().setFromObject(h.object.getObjectByName('dish-post')!);
        const dish = new Box3().setFromObject(h.object.getObjectByName('loss-dish')!);
        return { bottom: post.min.y, top: post.max.y, orbBottom: dish.min.y };
      });
      expect(gap.bottom).toBeLessThanOrEqual(-0.99 + 1e-6);
      expect(gap.top).toBeGreaterThanOrEqual(gap.orbBottom);
      // Outer-product heights track R_i · C_j and move over time.
      const moves = build('optimizer', 'adafactor', {}, (h) => {
        const op = im(h, 'outer-product');
        const f = run(h, 'forward', 0.5, 2);
        const a = Array.from(op.instanceMatrix.array);
        run(h, 'sync', 0.5, 30, f);
        return a.some((v, i) => Math.abs(v - op.instanceMatrix.array[i]) > 1e-3);
      });
      expect(moves).toBe(true);
      expect(build('optimizer', 'adafactor', { momentum: false }, has('momentum-arrow'))).toBe(false);
      expect(build('optimizer', 'adafactor', { momentum: true }, has('momentum-arrow'))).toBe(true);
    });
  });

  describe('recompute', () => {
    const sandOf = (h: VisualHandle) => h.object.getObjectByName('sand') as Points | undefined;

    it('sand always falls: the bulbs turn over, the sand stays upright and only runs in backward', () => {
      const s = build('recompute', 'recompute-full', {}, (h) => {
        const sand = sandOf(h)!;
        const f = run(h, 'forward', 0.5, 3);
        const fwd = sand.visible;
        run(h, 'backward', 0.6, 3, f);
        h.object.updateMatrixWorld(true);
        return { fwd, bwd: sand.visible, up: sand.matrixWorld.elements[5], bulbs: h.object.getObjectByName('hourglass-bulbs')!.rotation.x };
      });
      expect(s.fwd).toBe(false);
      expect(s.bwd).toBe(true);
      expect(s.up).toBeGreaterThan(0);
      expect(s.bulbs).toBeCloseTo(Math.PI, 5);
      expect(build('recompute', 'recompute-none', {}, (h) => !!sandOf(h))).toBe(false);
      expect(build('recompute', 'recompute-none', {}, countOf('checkpoint-flags'))).toBe(6);
    });

    it('selective: FlashAttention leaves only cheap norm / activation reruns (a trickle), eager attention recomputes the core', () => {
      const fused = build('recompute', 'recompute-selective', {}, (h) => ({ sand: !!sandOf(h), flags: countOf('checkpoint-flags')(h), notch: !!im(h, 'activations').userData.notch }), ctxWith('recompute'));
      expect(fused).toEqual({ sand: true, flags: 0, notch: true });
      const eager = build(
        'recompute',
        'recompute-selective',
        {},
        (h) => {
          run(h, 'backward', 0.5, 3);
          return { sand: sandOf(h)?.visible, flags: countOf('checkpoint-flags')(h) };
        },
        ctxWith('recompute', { kernel: 'eager-attention' }),
      );
      expect(eager).toEqual({ sand: true, flags: 0 });
    });

    it('full: flags and sand scale with checkpointedPct; dropped slabs re-inflate in backward', () => {
      const read = (checkpointedPct: number) =>
        build('recompute', 'recompute-full', { checkpointedPct }, (h) => ({ flags: countOf('checkpoint-flags')(h), sand: sandOf(h)?.geometry.getAttribute('position').count ?? 0 }));
      const none = read(0), half = read(50), all = read(100);
      expect(none).toEqual({ flags: 6, sand: 0 });
      expect(half.flags).toBe(3);
      expect(all.flags).toBe(0);
      expect(all.sand).toBeGreaterThan(half.sand);
      expect(half.sand).toBeGreaterThan(0);
      // Slab 5 (dropped) sits flat at rest and swells just ahead of the descending gradient front.
      const sy = build('recompute', 'recompute-full', { checkpointedPct: 100 }, (h) => {
        const slabs = im(h, 'activations');
        const syOf = () => {
          const m = new Matrix4();
          slabs.getMatrixAt(5, m);
          return new Vector3().setFromMatrixColumn(m, 1).length();
        };
        const f = run(h, 'loss', 0.5, 2);
        const rest = syOf();
        run(h, 'backward', 1 - (5.5 / 6 + 0.07), 1, f);
        return { rest, bwd: syOf() };
      });
      expect(sy.rest).toBeCloseTo(0.25, 3);
      expect(sy.bwd).toBeGreaterThan(0.9);
    });
  });

  describe('parallelism', () => {
    it('DDP and ZeRO-1/2/3 differ even at dp = 1 (partition brackets per sharded tier)', () => {
      const brackets = POLICY.parallelism.map((id) => build('parallelism', id, {}, (h) => (has('zero-brackets')(h) ? countOf('zero-brackets')(h) : 0), ctxWith('parallelism', {}, null, 1)));
      expect(brackets).toEqual([0, 1, 2, 3]);
      // A shard is only its slice: no ghost frame of the part a rank does not own.
      expect(build('parallelism', 'zero3', {}, has('rank-frames'), ctxWith('parallelism', {}, null, 1))).toBe(false);
    });

    it('ZeRO-3 all-gathers weight shards as the wave passes; ZeRO-2 inflates gradients in backward', () => {
      const sim = fakeSim(H100, 64);
      const widths = (id: string) =>
        build(
          'parallelism',
          id,
          {},
          (h) => {
            const slabs = im(h, 'zero-slabs');
            const f = run(h, 'forward', 0.5);
            const wFwd = scaleX(slabs, 0);
            run(h, 'backward', 0.5, 60, f);
            const wBwd = scaleX(slabs, 0), gBwd = scaleX(slabs, 1);
            run(h, 'sync', 0.5, 60, f);
            return { wFwd, wBwd, gBwd, wSync: scaleX(slabs, 0), gSync: scaleX(slabs, 1), full: slabs.userData.fullWidth * 0.92, shard: slabs.userData.shardWidth * 0.92 };
          },
          ctxWith('parallelism', {}, sim),
        );
      const z3 = widths('zero3');
      expect(z3.wFwd).toBeGreaterThan(z3.full * 0.9);
      expect(z3.wBwd).toBeGreaterThan(z3.full * 0.9);
      expect(z3.wSync).toBeCloseTo(z3.shard, 5);
      expect(z3.gBwd).toBeGreaterThan(z3.full * 0.9);
      expect(z3.gSync).toBeCloseTo(z3.shard, 5);
      const z2 = widths('zero2');
      expect(z2.wFwd).toBeCloseTo(z2.full, 5); // weights replicated
      expect(z2.gBwd).toBeGreaterThan(z2.full * 0.9);
      expect(z2.gSync).toBeCloseTo(z2.shard, 5);
      const z1 = widths('zero1');
      expect(z1.gBwd).toBeCloseTo(z1.full, 5); // grads replicated
    });

    it('CP collar, EP rods only on MoE, interleaved ticks and DualPipe opposing waves', () => {
      expect(build('parallelism', 'zero1', { cp: 1 }, has('cp-ring'))).toBe(false);
      expect(build('parallelism', 'zero1', { cp: 4 }, (h) => has('cp-ring')(h) && countOf('cp-beads')(h))).toBe(4);
      expect(build('parallelism', 'zero1', { ep: 8 }, has('ep-links'), ctxWith('parallelism', { ffn: 'moe' }))).toBe(true);
      expect(build('parallelism', 'zero1', { ep: 8 }, has('ep-links'), ctxWith('parallelism', { ffn: 'swiglu' }))).toBe(false);
      expect(build('parallelism', 'zero1', { ep: 1 }, has('ep-links'), ctxWith('parallelism', { ffn: 'moe' }))).toBe(false);
      const sched = (p: Params) =>
        build('parallelism', 'zero1', p, (h) => {
          run(h, 'forward', 0.3, 2);
          return { ticks: has('vstage-ticks')(h), dual: has('dualpipe-markers')(h), waves: h.object.userData.waveCount };
        });
      expect(sched({ pp: 2 })).toEqual({ ticks: false, dual: false, waves: 1 });
      expect(sched({ pp: 2, virtualStages: 3 })).toEqual({ ticks: true, dual: false, waves: 3 });
      expect(sched({ pp: 2, schedule: 'dualpipe', virtualStages: 3 })).toEqual({ ticks: false, dual: true, waves: 2 });
      expect(sched({ pp: 1, schedule: 'dualpipe' })).toEqual({ ticks: false, dual: false, waves: 1 });
    });
  });
});
