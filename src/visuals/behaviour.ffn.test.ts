import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, InstancedMesh, Material, Matrix4, Mesh, Object3D, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, Theme, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { CLAY, THEME } from './theme';
import { CLAY_IDLE } from './lib/clay';
import { ACT } from './builders/ffn';

/* Behaviour probes for the FFN family: gated / plain MLP close-ups and the MoE sculpture + close-up. */

type Factory = (params: Params, theme: Theme, ctx: VisualBuildContext) => VisualHandle;
const modules = import.meta.glob<Record<string, unknown>>('../modules/ffn/*.visual.ts', { eager: true });
const fn = (part: string, name: 'createVisual' | 'createMicroVisual') => Object.entries(modules).find(([p]) => p.includes(part))![1][name] as Factory;

const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];
function config(parallel: Params = {}): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: s === 'parallelism' ? parallel : {} }])) as ArchConfig['slots'];
  return {
    version: 1,
    name: 'test',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 },
    slots,
  };
}
const ctxFor = (view: ZoomLevel, quality: 'high' | 'low' = 'high', parallel: Params = {}): VisualBuildContext => ({ theme: THEME, view, slot: 'ffn', config: config(parallel), sim: null, anchors: LAYER_ANCHORS, quality });

const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];
function frame(): FrameState {
  return {
    time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false,
    severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false,
  };
}
/** Steps `n` frames of `phase` (playing) with phaseT running from..to; calls `each` after every frame. */
function run(h: VisualHandle, phase: TrainingPhase, n: number, from = 0, to = 1, stepIndex = 0, each?: () => void): void {
  const f = frame();
  f.stepIndex = stepIndex;
  for (let i = 0; i < n; i++) {
    f.time += f.dt;
    f.phase = phase;
    f.phaseT = from + ((to - from) * i) / Math.max(1, n - 1);
    h.update?.(f);
    each?.();
  }
}

/* ── disposal bookkeeping (as in visuals.test.ts) ── */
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

/** Runs every phase (playing and paused), checks the matrices stay finite, then that dispose frees everything. */
function check(h: VisualHandle, label: string): void {
  const f = frame();
  for (const playing of [true, false])
    for (const phase of PHASES)
      for (let k = 0; k < 6; k++) {
        f.time += f.dt;
        f.phase = phase;
        f.phaseT = k / 5;
        f.stepIndex += k === 0 ? 1 : 0;
        f.playing = playing;
        expect(() => h.update?.(f), `${label} ${phase}`).not.toThrow();
      }
  const geos = new Set<BufferGeometry>();
  const mats = new Set<Material>();
  h.object.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh) {
      geos.add(m.geometry);
      for (const mm of Array.isArray(m.material) ? m.material : [m.material]) mats.add(mm);
    }
    const im = o as InstancedMesh;
    if (im.isInstancedMesh) for (let i = 0; i < im.count * 16; i++) expect(Number.isFinite(im.instanceMatrix.array[i]), `${label} ${im.name} finite`).toBe(true);
  });
  h.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material disposed`).toBe(true);
  expect(h.object.children.length, `${label}: cleared`).toBe(0);
}

const mesh = (h: VisualHandle, name: string) => h.object.getObjectByName(name) as InstancedMesh;
const m4 = new Matrix4();
const posAt = (h: VisualHandle, name: string, i: number) => {
  mesh(h, name).getMatrixAt(i, m4);
  return new Vector3().setFromMatrixPosition(m4);
};
const scaleAt = (h: VisualHandle, name: string, i: number) => {
  mesh(h, name).getMatrixAt(i, m4);
  return new Vector3().setFromMatrixScale(m4);
};
const colorAt = (h: VisualHandle, name: string, i: number) => {
  const c = new Color();
  mesh(h, name).getColorAt(i, c);
  return c;
};
const near = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b) < 1e-4;
const IDLE = new Color(CLAY_IDLE);

/** Ball row geometry of the dense micro (ffnMicro.ts): balls rise from y = −1.35 to the product shelf at 1.2. */
const ballT = (y: number) => (y + 1.35) / (1.2 + 1.35);
/** Gate / Up bars stand above their shelf (y = −1.6) for positive values and hang below it for negative. */
const positive = (h: VisualHandle, row: string, i: number) => posAt(h, row, i).y > -1.6 + 0.05;

describe('FFN close-ups: the gate and the activation act per channel', () => {
  for (const [id, act] of [['swiglu', 'silu'], ['geglu', 'gelu']] as const) {
    it(`${id}: shut gates (g < 0) idle-tint the product and shrink the ball past the activation`, () => {
      const h = fn(`ffn/${id}.visual`, 'createMicroVisual')({ ffnDim: 16384 }, THEME, ctxFor('micro'));
      const F = mesh(h, 'gate').count;
      const ACT_MAX = Math.abs(ACT[act](2));
      let shut = 0;
      for (let i = 0; i < F; i++) {
        const open = positive(h, 'gate', i);
        if (!open) shut++;
        expect(near(colorAt(h, 'product', i), IDLE), `${id} product ${i} idle iff gate shut`).toBe(!open);
        // Shut: |u · act(g)| ≤ 1.2 · |act min| (SiLU 0.278, GELU 0.17) × 0.7 bar scale (min bar 0.06).
        if (!open) expect(scaleAt(h, 'product', i).y).toBeLessThanOrEqual(Math.max(0.06, 1.2 * (act === 'silu' ? 0.279 : 0.171) * 0.7) + 1e-6);
      }
      expect(shut).toBeGreaterThan(0);
      expect(shut).toBeLessThan(F);
      // Forward: any Up ball that is fully past the activation is scaled by |act(g)| / act(2).
      let seenShut = 0, seenOpen = 0;
      run(h, 'forward', 240, 0, 1, 0, () => {
        for (let i = 0; i < F; i++) {
          const y = posAt(h, 'product-balls', i).y;
          if (ballT(y) < 0.64) continue;
          const s = scaleAt(h, 'product-balls', i).x;
          if (!positive(h, 'gate', i)) {
            seenShut++;
            expect(s, `${id} shut-gate ball`).toBeLessThanOrEqual(0.279 / ACT_MAX + 1e-3);
          } else if (s > 0.3) seenOpen++;
        }
      });
      expect(seenShut).toBeGreaterThan(0);
      expect(seenOpen).toBeGreaterThan(0);
      check(h, `${id} micro`);
    });
  }

  it('gated / plain: every channel pre-activation sits on the curve at high quality only', () => {
    for (const id of ['swiglu', 'geglu', 'relu-mlp']) {
      const f = fn(`ffn/${id}.visual`, 'createMicroVisual');
      const hi = f({}, THEME, ctxFor('micro'));
      const pts = mesh(hi, 'act-points');
      expect(pts.count).toBe(mesh(hi, 'up').count);
      const row = id === 'relu-mlp' ? 'up' : 'gate';
      for (let i = 0; i < pts.count; i++) expect(near(colorAt(hi, 'act-points', i), IDLE), `${id} point ${i}`).toBe(!positive(hi, row, i));
      check(hi, `${id} points`);
      const lo = f({}, THEME, ctxFor('micro', 'low'));
      expect(lo.object.getObjectByName('act-points')).toBeUndefined();
      check(lo, `${id} low`);
    }
  });

  it('ReLU: dead channels output exactly zero and pass no gradient; GELU passes a small one', () => {
    const f = fn('ffn/relu-mlp.visual', 'createMicroVisual');
    for (const activation of ['relu', 'gelu'] as const) {
      const h = f({ activation }, THEME, ctxFor('micro'));
      // The first frame re-samples for step 0; read the channels after it.
      run(h, 'forward', 30);
      const F = mesh(h, 'up').count;
      const dead: number[] = [];
      for (let i = 0; i < F; i++) if (!positive(h, 'up', i)) dead.push(i);
      expect(dead.length).toBeGreaterThan(0);
      for (const i of dead) {
        // ReLU: a flat stub (0.08); GELU: a small true negative value, idle-tinted either way.
        expect(near(colorAt(h, 'product', i), IDLE)).toBe(true);
        if (activation === 'relu') expect(scaleAt(h, 'product', i).y).toBeCloseTo(0.08, 5);
      }
      // Forward through backward: once backward starts, dead Up bars go fully idle under ReLU only.
      for (const i of dead) expect(near(colorAt(h, 'up', i), IDLE), `${activation} up ${i} fwd`).toBe(false);
      let minBelow = Infinity;
      run(h, 'backward', 240, 0, 1, 0, () => {
        for (const i of dead) {
          const t = ballT(posAt(h, 'product-balls', i).y);
          if (t < 0.46) minBelow = Math.min(minBelow, scaleAt(h, 'product-balls', i).x);
        }
      });
      for (const i of dead) expect(near(colorAt(h, 'up', i), IDLE), `${activation} up ${i} bwd`).toBe(activation === 'relu');
      expect(minBelow).toBeLessThan(Infinity);
      if (activation === 'relu') expect(minBelow).toBeLessThanOrEqual(0.0011);
      else {
        expect(minBelow).toBeGreaterThan(0.0011);
        expect(minBelow).toBeLessThan(0.6);
      }
      check(h, `mlp ${activation}`);
    }
  });
});

describe('Dense FFN sculptures: one activation plaque, ending in a narrow W_down slab', () => {
  const sculpt = (id: string, p: Params = {}) => fn(`ffn/${id}.visual`, 'createVisual')(p, THEME, ctxFor('layer'));
  const named = (h: VisualHandle, name: string) => h.object.getObjectByName(name) as Mesh;
  /** Local geometry box, moved to the mesh's position (these parts hang straight off the root). */
  const box = (m: Mesh, at = m.position) => {
    m.geometry.computeBoundingBox();
    return m.geometry.boundingBox!.clone().translate(at);
  };
  /** Box of instance 0 of a slab tower (every slab of a tower shares its x, z and size). */
  const towerBox = (h: VisualHandle, name: string) => box(mesh(h, name), posAt(h, name, 0));
  /** Top face of the top slab of a tower. */
  const towerTop = (h: VisualHandle, name: string) => towerBox(h, name).max.y + posAt(h, name, mesh(h, name).count - 1).y - posAt(h, name, 0).y;
  const inX = (inner: Box3, outer: Box3) => inner.min.x >= outer.min.x - 1e-6 && inner.max.x <= outer.max.x + 1e-6;
  /** Mounted on a face: the board's back touches the tower's front face. */
  const onFace = (board: Box3, tower: Box3) => board.min.z >= tower.max.z - 1e-3 && board.min.z <= tower.max.z + 0.05;

  it('plain MLP: the activation sits on a plaque on the stack face with a riding token, no lever on top', () => {
    for (const activation of ['relu', 'gelu']) {
      const h = sculpt('relu-mlp', { activation });
      for (const n of ['act-board', 'act-curve', 'act-axis', 'token']) expect(h.object.getObjectByName(n), `${activation} ${n}`).toBeDefined();
      for (const n of ['relu-kink', 'gelu-curve']) expect(h.object.getObjectByName(n), `${activation} no ${n}`).toBeUndefined();
      const stack = towerBox(h, 'ffn-width-slabs'), board = box(named(h, 'act-board'));
      expect(onFace(board, stack), `${activation} plaque on the stack face`).toBe(true);
      expect(inX(board, stack)).toBe(true);
      expect(board.max.y, `${activation} plaque below the stack top`).toBeLessThan(towerTop(h, 'ffn-width-slabs'));
      // The token rides the curve on the plaque.
      const tok = named(h, 'token');
      const xs: number[] = [];
      run(h, 'forward', 90, 0, 1, 0, () => xs.push(tok.position.x));
      expect(Math.max(...xs) - Math.min(...xs)).toBeGreaterThan(0.3);
      for (const x of xs) expect(x >= board.min.x && x <= board.max.x).toBe(true);
      expect(tok.position.z).toBeGreaterThan(board.max.z);
      check(h, `mlp ${activation} plaque`);
    }
  });

  it('gated FFNs: the plaque hangs on the gate tower, not between the towers', () => {
    for (const id of ['swiglu', 'geglu']) {
      const h = sculpt(id);
      const gate = towerBox(h, 'w-gate'), up = towerBox(h, 'w-up');
      const board = box(named(h, 'act-board')), curve = box(named(h, 'act-curve'), new Vector3());
      expect(onFace(board, gate), `${id} plaque on the gate face`).toBe(true);
      expect(inX(board, gate), `${id} plaque inside the gate tower`).toBe(true);
      expect(inX(curve, gate), `${id} curve inside the gate tower`).toBe(true);
      expect(board.min.x).toBeGreaterThan(up.max.x);
      expect(named(h, 'act-board').position.x).toBeCloseTo(posAt(h, 'w-gate', 0).x, 6);
      check(h, `${id} plaque`);
    }
  });

  it('SiLU and GELU plots differ on the negative side: SiLU dips deep and long, GELU returns to zero', () => {
    /** Depth of the curve below its zero axis over the leftmost 40% of the plotted domain, and overall. */
    const dips = (id: string) => {
      const h = sculpt(id);
      const pos = named(h, 'act-curve').geometry.getAttribute('position');
      let x0 = Infinity, x1 = -Infinity;
      for (let i = 0; i < pos.count; i++) {
        x0 = Math.min(x0, pos.getX(i));
        x1 = Math.max(x1, pos.getX(i));
      }
      let far = Infinity, all = Infinity;
      for (let i = 0; i < pos.count; i++) {
        all = Math.min(all, pos.getY(i));
        if (pos.getX(i) < x0 + 0.4 * (x1 - x0)) far = Math.min(far, pos.getY(i));
      }
      const axis = named(h, 'act-axis').position.y;
      h.dispose();
      return { far: axis - far, all: axis - all };
    };
    const silu = dips('swiglu'), gelu = dips('geglu');
    // Both share the tube radius; the gap is the curve itself (≈ 0.055 at x = −2.4 on the default plaque).
    expect(silu.far - gelu.far).toBeGreaterThan(0.03);
    expect(silu.all - gelu.all).toBeGreaterThan(0.02);
    // The plotted functions themselves: still clearly negative far left for SiLU only.
    expect(ACT.silu(-4)).toBeLessThan(-0.07);
    expect(Math.abs(ACT.gelu(-4))).toBeLessThan(1e-3);
  });

  it('every dense FFN ends in a W_down slab narrower than the hidden towers, ∝ d_model / d_ff', () => {
    for (const id of ['swiglu', 'geglu', 'relu-mlp']) {
      const hidden = id === 'relu-mlp' ? 'ffn-width-slabs' : 'w-gate';
      const widths: number[] = [];
      for (const ffnDim of [8192, 16384, 32768]) {
        const h = sculpt(id, { ffnDim });
        const w = box(named(h, 'w-down'));
        const t = towerBox(h, hidden);
        widths.push(w.max.x - w.min.x);
        expect(w.max.x - w.min.x, `${id} ${ffnDim} narrower than the hidden tower`).toBeLessThan(0.7 * (t.max.x - t.min.x));
        expect(w.max.x - w.min.x, `${id} ${ffnDim} still visible`).toBeGreaterThanOrEqual(0.45 - 1e-6);
        // It stays on top of the stack (and the ⊙ cap) as the waves lift them, inside the layer envelope.
        run(h, 'forward', 120, 0, 1, 0, () => {
          h.object.updateMatrixWorld(true);
          const below = id === 'relu-mlp' ? towerTop(h, hidden) : new Box3().setFromObject(named(h, 'gate-product')).max.y;
          expect(box(named(h, 'w-down')).min.y, `${id} down above`).toBeGreaterThan(below - 1e-3);
        });
        h.object.updateMatrixWorld(true);
        expect(new Box3().setFromObject(h.object).max.y, `${id} ${ffnDim} envelope`).toBeLessThanOrEqual(2.6);
        check(h, `${id} down ${ffnDim}`);
      }
      expect(widths[0]).toBeGreaterThan(widths[2]);
    }
  });
});

describe('MoE sculpture: load meters, gradient only to picked experts, all-to-all across EP islands', () => {
  const moe = () => fn('ffn/moe.visual', 'createVisual');

  it('load meters (high only) with a capacity tick that follows capacityFactor; skew overflows a tight one', () => {
    const tickY = (capacityFactor: number) => {
      const h = moe()({ numExperts: 64, topK: 6, capacityFactor }, THEME, ctxFor('layer'));
      expect(mesh(h, 'expert-load-meters').count).toBe(64);
      expect(mesh(h, 'capacity-ticks').count).toBe(64);
      const y = posAt(h, 'capacity-ticks', 0).y;
      const coral = new Color(THEME.accent.coral);
      let over = 0;
      for (let i = 0; i < 64; i++) if (near(colorAt(h, 'expert-load-meters', i), coral)) over++;
      check(h, `moe C=${capacityFactor}`);
      return { y, over };
    };
    const tight = tickY(1), loose = tickY(2);
    expect(loose.y).toBeGreaterThan(tight.y);
    expect(tight.over).toBeGreaterThan(0);
    expect(loose.over).toBeLessThan(tight.over);
    const low = moe()({}, THEME, ctxFor('layer', 'low'));
    expect(low.object.getObjectByName('expert-load-meters')).toBeUndefined();
    check(low, 'moe low');
  });

  it('meters accumulate picks across micro-batches', () => {
    const h = moe()({ numExperts: 64, topK: 6 }, THEME, ctxFor('layer'));
    const before = Array.from(mesh(h, 'expert-load-meters').instanceMatrix.array);
    for (let s = 1; s <= 4; s++) run(h, 'forward', 12, 0, 1, s);
    expect(Array.from(mesh(h, 'expert-load-meters').instanceMatrix.array)).not.toEqual(before);
    check(h, 'moe meters move');
  });

  it('backward lights only the experts this step picked (≤ 3 forward thirds × K); shared experts pulse', () => {
    const K = 4;
    const h = moe()({ numExperts: 64, topK: K, numShared: 2 }, THEME, ctxFor('layer'));
    run(h, 'forward', 90, 0, 1, 1);
    let sharedPulse = 0;
    run(h, 'backward', 90, 0, 1, 1, () => {
      sharedPulse = Math.max(sharedPulse, scaleAt(h, 'shared-experts', 0).y);
    });
    let lit = 0;
    for (let i = 0; i < 64; i++) if (scaleAt(h, 'expert-pods', i).y > 1.2) lit++;
    expect(lit).toBeGreaterThanOrEqual(K);
    expect(lit).toBeLessThanOrEqual(3 * K);
    expect(sharedPulse).toBeGreaterThan(1.05);
    check(h, 'moe backward');
  });

  it('node-limited routing keeps every pick on the allowed islands', () => {
    const h = moe()({ numExperts: 64, topK: 6, nodeLimit: 1 }, THEME, ctxFor('layer'));
    // nodeLimit 1 → 2 islands (left / right halves), a token reaches one of them.
    for (const third of [0.1, 0.45, 0.8]) {
      run(h, 'forward', 60, third, third, 2);
      let left = 0, right = 0;
      for (let i = 0; i < 64; i++)
        if (scaleAt(h, 'expert-pods', i).y > 1.3) {
          if (posAt(h, 'expert-pods', i).x < 0) left++;
          else right++;
        }
      expect(left + right).toBeGreaterThan(0);
      expect(Math.min(left, right), `third ${third}`).toBe(0);
    }
    check(h, 'moe node limit');
  });

  it('EP > 1: a home-rank chip, and beads to other islands turn cobalt (all-to-all)', () => {
    const cobalt = new Color(THEME.accent.cobalt), cream = new Color(CLAY.cream);
    const crossings = (ep: number) => {
      const h = moe()({ numExperts: 64, topK: 6 }, THEME, ctxFor('layer', 'high', { ep }));
      let cross = 0, local = 0;
      for (let s = 1; s <= 6; s++)
        for (const third of [0.1, 0.45, 0.8]) {
          run(h, 'forward', 2, third, third, s);
          for (let i = 0; i < 6; i++) {
            const c = colorAt(h, 'dispatch-beads', i);
            if (near(c, cobalt)) cross++;
            else if (near(c, cream)) local++;
          }
        }
      const home = !!h.object.getObjectByName('token-home');
      check(h, `moe ep=${ep}`);
      return { cross, local, home };
    };
    const one = crossings(1), four = crossings(4);
    expect(one).toMatchObject({ cross: 0, home: false });
    expect(four.home).toBe(true);
    expect(four.cross).toBeGreaterThan(0);
    expect(four.local).toBeGreaterThan(0);
  });
});

describe('MoE close-up: backward reaches only kept routes', () => {
  it('kept cells turn the backward colour, dropped cells go slate, the routing holds from loss to backward', () => {
    const h = fn('ffn/moe.visual', 'createMicroVisual')({ numExperts: 24, topK: 4, capacityFactor: 1, numShared: 1 }, THEME, ctxFor('micro'));
    const cells = mesh(h, 'routing-matrix');
    const gold = new Color(THEME.accent.gold), coral = new Color(THEME.accent.coral), back = new Color(THEME.phase.backward), slate = new Color(CLAY.slate);
    run(h, 'loss', 4);
    const layout = Array.from(cells.instanceMatrix.array);
    const fwdCol: Color[] = [];
    for (let i = 0; i < cells.count; i++) fwdCol.push(colorAt(h, 'routing-matrix', i));
    let popped = 0;
    run(h, 'backward', 60, 0, 1, 0, () => {
      popped = Math.max(popped, scaleAt(h, 'shared-columns', 0).z);
    });
    expect(Array.from(cells.instanceMatrix.array)).toEqual(layout);
    let kept = 0, dropped = 0;
    for (let i = 0; i < cells.count; i++) {
      const c = colorAt(h, 'routing-matrix', i);
      if (near(fwdCol[i], gold)) {
        kept++;
        expect(near(c, back)).toBe(true);
      } else if (near(fwdCol[i], coral)) {
        dropped++;
        expect(near(c, slate)).toBe(true);
      } else expect(near(c, IDLE)).toBe(true);
    }
    expect(kept).toBeGreaterThan(0);
    expect(dropped).toBeGreaterThan(0);
    expect(popped).toBeGreaterThan(0.27);
    h.object.updateMatrixWorld(true);
    expect(new Box3().setFromObject(h.object).min.y).toBeGreaterThanOrEqual(-5.0 - 1e-3);
    check(h, 'moe micro backward');
  });

  it('every FFN visual builds, animates through all phases and disposes at both qualities', () => {
    for (const id of ['swiglu', 'geglu', 'relu-mlp', 'moe'])
      for (const name of ['createVisual', 'createMicroVisual'] as const)
        for (const quality of ['high', 'low'] as const)
          for (const p of [{}, { numExperts: 256, topK: 8, nodeLimit: 4, activation: 'gelu', bias: false }] as Params[])
            for (const ep of [1, 8]) {
              const h = fn(`ffn/${id}.visual`, name)(p, THEME, ctxFor(name === 'createMicroVisual' ? 'micro' : 'layer', quality, { ep }));
              expect(h.object).toBeInstanceOf(Object3D);
              check(h, `${id} ${name} ${quality} ep=${ep}`);
            }
  });
});
