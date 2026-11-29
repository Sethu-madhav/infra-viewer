import { afterEach, describe, expect, it, vi } from 'vitest';
import { InstancedMesh, Material, Mesh, Object3D } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, Theme, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from './theme';
import { phaseProgress } from './lib/kit';

const motion = vi.hoisted(() => ({ reduced: false }));
vi.mock('@/ui/motion', () => ({ reducedMotion: () => motion.reduced, useReducedMotion: () => motion.reduced }));

type Factory = (params: Params, theme: Theme, ctx: VisualBuildContext) => VisualHandle;
const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];
const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];

function ctxFor(slot: SlotId, view: ZoomLevel): VisualBuildContext {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: {} }])) as ArchConfig['slots'];
  const config: ArchConfig = { version: 1, name: 'test', model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 }, training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 }, slots };
  return { theme: THEME, view, slot, config, sim: null, anchors: LAYER_ANCHORS, quality: 'high' };
}

/** Everything a viewer could see move: transforms, visibility, instance matrices/colours, material colour and opacity. */
function snapshot(root: Object3D, colours = true): number[] {
  const out: number[] = [];
  root.updateMatrixWorld(true);
  root.traverse((o) => {
    out.push(o.visible ? 1 : 0, ...o.matrixWorld.elements);
    if (o instanceof InstancedMesh) {
      out.push(o.count, ...o.instanceMatrix.array.slice(0, o.count * 16));
      if (colours && o.instanceColor) out.push(...o.instanceColor.array.slice(0, o.count * 3));
    }
    if (o instanceof Mesh) {
      const mats = (Array.isArray(o.material) ? o.material : [o.material]) as (Material & { color?: { r: number; g: number; b: number }; emissive?: { r: number; g: number; b: number } })[];
      for (const m of mats) {
        out.push(m.opacity);
        if (colours && m.color) out.push(m.color.r, m.color.g, m.color.b);
        if (colours && m.emissive) out.push(m.emissive.r, m.emissive.g, m.emissive.b);
      }
    }
  });
  return out;
}

/** Advances the clock (time / flow) with the phase and phaseT held, as a long-running phase would. */
function hold(h: VisualHandle, phase: TrainingPhase, frames: number, f: FrameState, phaseT = 0.5): void {
  for (let i = 0; i < frames; i++) {
    f.time += f.dt;
    f.phase = phase;
    f.phaseT = phaseT;
    h.update?.(f);
  }
}

/** Every module visual with the plain (params, theme, ctx) signature, both views; the slot is its folder. */
const MODULES = import.meta.glob('@/modules/*/*.visual.ts', { eager: true }) as Record<string, Partial<Record<'createVisual' | 'createMicroVisual', Factory>>>;
const CASES: [string, Factory, SlotId, ZoomLevel][] = [];
for (const [file, m] of Object.entries(MODULES)) {
  const [slot, name] = file.split('/').slice(-2) as [SlotId, string];
  for (const [fn, view, tag] of [['createVisual', 'layer', 'sculpture'], ['createMicroVisual', 'micro', 'close-up']] as const) {
    const f = m[fn];
    if (typeof f === 'function' && f.length <= 3) CASES.push([`${name.replace('.visual.ts', '')} ${tag}`, f, slot, view]);
  }
}

afterEach(() => {
  motion.reduced = false;
});

describe('reduced motion holds a still pose within each phase', () => {
  it('covers every module visual', () => expect(CASES.length).toBeGreaterThan(50));
  for (const [label, factory, slot, view] of CASES)
    it(label, () => {
      motion.reduced = true;
      const h = factory({}, THEME, ctxFor(slot, view));
      const f: FrameState = { time: 0, dt: 0.05, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false, severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false };
      for (const phase of PHASES) {
        hold(h, phase, 200, f); // let any eased value settle on its target
        const a = snapshot(h.object);
        hold(h, phase, 137, f); // ~7 s more of clock: flow and t keep running
        const b = snapshot(h.object);
        expect(b.length, `${label} ${phase}`).toBe(a.length);
        let worst = 0;
        for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
        expect(worst, `${label} ${phase}: max drift`).toBeLessThan(1e-4);
        // Nothing slides along with the phase's progress either (colour ramps over a phase are fine).
        hold(h, phase, 40, f, 0.3);
        const c = snapshot(h.object, false);
        hold(h, phase, 40, f, 0.62);
        const d = snapshot(h.object, false);
        let slide = 0;
        for (let i = 0; i < c.length; i++) slide = Math.max(slide, Math.abs(c[i] - d[i]));
        expect(slide, `${label} ${phase}: moves with phaseT`).toBeLessThan(1e-3);
      }
      h.dispose();
    });
});

describe('phaseProgress', () => {
  it('slides with phaseT normally', () => {
    for (const t of [0, 0.3, 0.62, 1]) expect(phaseProgress(t)).toBe(t);
  });
  it('jumps in four even steps under reduced motion, ending on 1', () => {
    motion.reduced = true;
    expect([0, 0.1, 0.24, 0.25, 0.49, 0.5, 0.74, 0.75, 0.99, 1].map((t) => phaseProgress(t))).toEqual([0.25, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1]);
  });
});
