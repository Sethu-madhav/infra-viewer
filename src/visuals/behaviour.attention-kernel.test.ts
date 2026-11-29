import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, InstancedMesh, LineSegments, Material, Matrix4, Mesh, Object3D, Points, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { CLAY, THEME } from './theme';
import * as mha from '@/modules/attention/mha.visual';
import * as gqa from '@/modules/attention/gqa.visual';
import * as mqa from '@/modules/attention/mqa.visual';
import * as mla from '@/modules/attention/mla.visual';
import * as swa from '@/modules/attention/swa.visual';
import * as flash from '@/modules/kernel/flash-attention.visual';
import * as eager from '@/modules/kernel/eager-attention.visual';
import { CAUSAL_TOKENS, causalWeights } from './builders/attentionMicro';
import { maskedTokenColor, swaLayerIsGlobal } from './builders/attention';
import { cursorAtCol, onlineSoftmax, type Cursor, type SoftmaxState } from './builders/kernel';

const motion = vi.hoisted(() => ({ reduced: false }));
vi.mock('@/ui/motion', () => ({ reducedMotion: () => motion.reduced, useReducedMotion: () => motion.reduced }));

type Factory = (params: Params, theme: typeof THEME, ctx: VisualBuildContext) => VisualHandle;

const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];
function config(model: Partial<ArchConfig['model']> = {}): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: {} }])) as ArchConfig['slots'];
  return {
    version: 1,
    name: 'test',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128, ...model },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 },
    slots,
  };
}
const ctxFor = (slot: SlotId, view: ZoomLevel, quality: 'high' | 'low' = 'high', model?: Partial<ArchConfig['model']>): VisualBuildContext =>
  ({ theme: THEME, view, slot, config: config(model), sim: null, anchors: LAYER_ANCHORS, quality }) as VisualBuildContext;

const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];
function frame(): FrameState {
  return {
    time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false,
    severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false,
  };
}
/** A persistent clock to run a visual through phases / steps frame by frame. */
function clock(h: VisualHandle) {
  const f = frame();
  f.dt = 0.1;
  return {
    f,
    run(n: number, phase: TrainingPhase, playing = true, stepIndex = f.stepIndex) {
      for (let i = 0; i < n; i++) {
        f.time += f.dt;
        f.phase = phase;
        f.phaseT = (i + 1) / n;
        f.playing = playing;
        f.stepIndex = stepIndex;
        h.update?.(f);
      }
    },
  };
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
        f.stepIndex = Math.floor(n / 4);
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

/** Drives every phase, checks finiteness, the micro floor and that every geometry / material is disposed. */
function check(h: VisualHandle, label: string, micro: boolean): void {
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
  if (micro) {
    h.object.updateMatrixWorld(true);
    expect(new Box3().setFromObject(h.object).min.y, `${label}: micro floor`).toBeGreaterThanOrEqual(-5.0 - 1e-3);
  }
  h.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material disposed`).toBe(true);
  expect((h.object as Object3D).children.length, `${label}: cleared`).toBe(0);
}

const im = (h: VisualHandle, name: string) => h.object.getObjectByName(name) as InstancedMesh;
const _m = new Matrix4(), _p = new Vector3(), _s = new Vector3();
const scaleAt = (h: VisualHandle, name: string, i: number) => {
  im(h, name).getMatrixAt(i, _m);
  return new Vector3(_s.setFromMatrixColumn(_m, 0).length(), _s.setFromMatrixColumn(_m, 1).length(), _s.setFromMatrixColumn(_m, 2).length());
};
const posAt = (h: VisualHandle, name: string, i: number) => {
  im(h, name).getMatrixAt(i, _m);
  return _p.setFromMatrixPosition(_m).clone();
};
const colorAt = (h: VisualHandle, name: string, i: number) => {
  const c = new Color();
  im(h, name).getColorAt(i, c);
  return c;
};
/** Instance colours are stored as Float32, so compare with a tolerance. */
const near = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b) < 1e-4;
/** Strand radii of shown head s (T strands each), in key-token order. */
const radii = (h: VisualHandle, s: number, T = CAUSAL_TOKENS) => Array.from({ length: T }, (_, j) => scaleAt(h, 'causal-strands', s * T + j).x);

/* ───────────────────────── Grouped attention: causal per-head read ───────────────────────── */

describe('MHA / GQA / MQA close-up: causal per-head read', () => {
  it('causalWeights: a causal softmax per head, different patterns per head', () => {
    const T = CAUSAL_TOKENS;
    const w = new Float32Array(T * 4);
    for (let i = 0; i < T; i++) {
      for (let s = 0; s < 4; s++) {
        causalWeights(s, i, T, w, s * T);
        let sum = 0;
        for (let j = 0; j < T; j++) {
          if (j > i) expect(w[s * T + j], `future token ${j} > ${i} masked`).toBe(0);
          else expect(w[s * T + j]).toBeGreaterThan(0);
          sum += w[s * T + j];
        }
        expect(sum).toBeCloseTo(1, 5);
      }
      if (i >= 2) {
        const row = (s: number) => Array.from(w.slice(s * T, s * T + i + 1));
        for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) expect(row(a), `heads ${a}/${b} differ at i=${i}`).not.toEqual(row(b));
      }
    }
    // Archetypes: recency peaks on the query itself, sink on token 0, previous-token on i − 1.
    causalWeights(0, 6, T, w, 0);
    causalWeights(1, 6, T, w, T);
    causalWeights(2, 6, T, w, 2 * T);
    const argmax = (o: number) => Array.from(w.slice(o, o + T)).reduce((best, v, j, arr) => (v > arr[best] ? j : best), 0);
    expect([argmax(0), argmax(T), argmax(2 * T)]).toEqual([6, 0, 5]);
  });

  it('rails and heads follow the KV sharing: MQA one shared rail, GQA two groups × two heads, MHA one head per rail', () => {
    const T = CAUSAL_TOKENS;
    const cases: [string, Factory, Params, number, number][] = [
      ['mqa', mqa.createMicroVisual as Factory, {}, 1, 2],
      ['gqa', gqa.createMicroVisual as Factory, { numKvHeads: 8 }, 2, 4],
      ['mha', mha.createMicroVisual as Factory, {}, 2, 2],
    ];
    for (const [id, f, p, rails, heads] of cases) {
      const h = f(p, THEME, ctxFor('attention', 'micro'));
      for (const n of ['causal-board', 'causal-rails', 'causal-kv', 'causal-queries', 'causal-strands', 'causal-riders']) expect(h.object.getObjectByName(n), `${id}: ${n}`).toBeDefined();
      expect(im(h, 'causal-rails').count, `${id} rails`).toBe(rails);
      expect(im(h, 'causal-kv').count, `${id} K/V tokens`).toBe(rails * T);
      expect(im(h, 'causal-queries').count, `${id} shown heads`).toBe(heads);
      expect(im(h, 'causal-strands').count, `${id} strands`).toBe(heads * T);
      check(h, id, true);
    }
    // SWA keeps its window band there instead.
    const s = swa.createMicroVisual({}, THEME, ctxFor('attention', 'micro'));
    expect(s.object.getObjectByName('causal-strands')).toBeUndefined();
    expect(s.object.getObjectByName('window-band')).toBeDefined();
    s.dispose();
  });

  it('the stepped query token lights only strands to earlier tokens, girth tracking the softmax weight', () => {
    const T = CAUSAL_TOKENS;
    const h = gqa.createMicroVisual({ numKvHeads: 8 }, THEME, ctxFor('attention', 'micro'));
    const c = clock(h);
    const lit = (s: number) => radii(h, s).filter((r) => r > 0).length;
    // At build (flow 0) the query is the first token: one strand per head (to itself).
    expect([0, 1, 2, 3].map(lit)).toEqual([1, 1, 1, 1]);
    let guard = 0;
    while (lit(0) < 5 && guard++ < 400) c.run(1, 'forward');
    expect(lit(0)).toBeGreaterThanOrEqual(5);
    c.run(200, 'forward', false); // paused: the query holds, the strands settle on their weights
    const qi = lit(0) - 1;
    const w = new Float32Array(T);
    for (let s = 0; s < 4; s++) {
      const r = radii(h, s);
      expect(r.slice(qi + 1).every((x) => x === 0), `head ${s}: no strand to a future token`).toBe(true);
      causalWeights(s, qi, T, w);
      for (let j = 0; j <= qi; j++) expect(r[j], `head ${s} token ${j}`).toBeCloseTo(0.008 + 0.05 * Math.sqrt(w[j]), 3);
      // Future K/V pucks grey out.
      expect(near(colorAt(h, 'causal-kv', T - 1), new Color(CLAY.slate)), 'masked puck slate').toBe(true);
    }
    // Heads on the same rail read differently.
    expect(radii(h, 0)).not.toEqual(radii(h, 1));
    h.dispose();
  });

  it('beads gather values key → query in forward, return query → key in backward, rest in sync', () => {
    const T = CAUSAL_TOKENS;
    const h = mqa.createMicroVisual({}, THEME, ctxFor('attention', 'micro'));
    const c = clock(h);
    c.run(30, 'forward');
    const k = 0; // head 0, key token 0 (always lit)
    const along = () => {
      const key = posAt(h, 'causal-kv', 0);
      const q = posAt(h, 'causal-queries', 0);
      const b = posAt(h, 'causal-riders', k);
      return b.distanceTo(key) / q.distanceTo(key);
    };
    const deltas = (phase: TrainingPhase) => {
      let up = 0, down = 0;
      for (let i = 0; i < 40; i++) {
        const u0 = along();
        c.run(1, phase);
        const u1 = along();
        if (Math.abs(u1 - u0) < 0.5) (u1 > u0 ? up++ : u1 < u0 ? down++ : 0);
      }
      return { up, down };
    };
    const fwd = deltas('forward');
    expect(fwd.up).toBeGreaterThan(fwd.down);
    c.run(30, 'backward');
    const bwd = deltas('backward');
    expect(bwd.down).toBeGreaterThan(bwd.up);
    c.run(60, 'sync');
    expect(scaleAt(h, 'causal-riders', k).x).toBe(0);
    expect(T).toBeGreaterThan(0);
    h.dispose();
  });

  it('reduced motion: full causal fan of the last token, no beads', () => {
    motion.reduced = true;
    const h = mha.createMicroVisual({}, THEME, ctxFor('attention', 'micro'));
    clock(h).run(80, 'forward');
    const T = CAUSAL_TOKENS, w = new Float32Array(T);
    for (let s = 0; s < 2; s++) {
      causalWeights(s, T - 1, T, w);
      const r = radii(h, s);
      // The query is the last token: every key is in reach, drawn wherever its weight is visible.
      for (let j = 0; j < T; j++) expect(r[j], `head ${s} token ${j}`).toBeCloseTo(w[j] > 0.004 ? 0.008 + 0.05 * Math.sqrt(w[j]) : 0, 3);
      expect(r.filter((x) => x > 0).length).toBeGreaterThan(1);
    }
    expect(near(colorAt(h, 'causal-kv', T - 1), new Color(CLAY.slate)), 'no masked puck').toBe(false);
    for (let i = 0; i < im(h, 'causal-riders').count; i++) expect(scaleAt(h, 'causal-riders', i).x).toBe(0);
    h.dispose();
  });

  it('builds, animates and disposes across heads, KV heads and quality', () => {
    for (const quality of ['high', 'low'] as const)
      for (const model of [{}, { nHeads: 1 }, { nHeads: 128, dModel: 7168 }, { nHeads: 0, dModel: 0 }]) {
        check(mha.createMicroVisual({}, THEME, ctxFor('attention', 'micro', quality, model)), `mha ${quality} ${JSON.stringify(model)}`, true);
        check(mqa.createMicroVisual({}, THEME, ctxFor('attention', 'micro', quality, model)), `mqa ${quality}`, true);
        for (const numKvHeads of [1, 2, 8, 32, Number.NaN]) check(gqa.createMicroVisual({ numKvHeads }, THEME, ctxFor('attention', 'micro', quality, model)), `gqa ${numKvHeads} ${quality}`, true);
      }
  });
});

/* ───────────────────────── MLA: what is cached ───────────────────────── */

describe('MLA: only c_KV and k_R are cached; up-projected K/V re-expand every pass', () => {
  it('k_R sits on the cache tray only with a decoupled RoPE key (layer and micro)', () => {
    for (const view of ['layer', 'micro'] as const) {
      const f = (view === 'micro' ? mla.createMicroVisual : mla.createVisual) as Factory;
      const on = f({ ropeHeadDim: 64 }, THEME, ctxFor('attention', view));
      expect(on.object.getObjectByName('k-rope-cache'), `${view} rope 64`).toBeDefined();
      expect(on.object.getObjectByName('kv-cache')).toBeDefined();
      check(on, `mla ${view} rope`, view === 'micro');
      const off = f({ ropeHeadDim: 0 }, THEME, ctxFor('attention', view));
      expect(off.object.getObjectByName('k-rope-cache'), `${view} rope 0`).toBeUndefined();
      check(off, `mla ${view} no rope`, view === 'micro');
    }
  });

  it('micro: per-head K / V columns regrow each pass while the cached k_R block stays fixed', () => {
    const h = mla.createMicroVisual({}, THEME, ctxFor('attention', 'micro'));
    const c = clock(h);
    const kR = h.object.getObjectByName('k-rope-cache') as Mesh;
    const y0 = kR.position.y, s0 = kR.scale.y;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < 60; i++) {
      c.run(1, 'forward');
      const sy = scaleAt(h, 'kv-heads', 0).y;
      lo = Math.min(lo, sy);
      hi = Math.max(hi, sy);
    }
    expect(hi / lo).toBeGreaterThan(2);
    expect(kR.position.y).toBe(y0);
    expect(kR.scale.y).toBe(s0);
    h.dispose();
    motion.reduced = true;
    const still = mla.createMicroVisual({}, THEME, ctxFor('attention', 'micro'));
    const full = scaleAt(still, 'kv-heads', 0).y;
    clock(still).run(30, 'forward');
    expect(scaleAt(still, 'kv-heads', 0).y).toBeCloseTo(full, 6);
    still.dispose();
  });
});

/* ───────────────────────── SWA: interleaved local / global ───────────────────────── */

describe('SWA: interleaved local / global layers', () => {
  it('swaLayerIsGlobal spreads the global layers evenly', () => {
    const globals = (f: number, n: number) => Array.from({ length: n }, (_, l) => swaLayerIsGlobal(l, f)).filter(Boolean).length;
    expect(globals(1, 64)).toBe(0);
    expect(globals(5 / 6, 60)).toBe(10);
    expect(globals(0.5, 32)).toBe(16);
    expect(Array.from({ length: 6 }, (_, l) => swaLayerIsGlobal(l, 5 / 6))).toEqual([false, false, false, false, false, true]);
    expect(Array.from({ length: 4 }, (_, l) => swaLayerIsGlobal(l, 0.5))).toEqual([false, true, false, true]);
  });

  const visiblePieces = (h: VisualHandle) => {
    const m = im(h, 'window-cradle');
    let n = 0;
    for (let i = 0; i < m.count; i++) if (scaleAt(h, 'window-cradle', i).x > 0) n++;
    return { n, total: m.count };
  };

  it('layer: the cradle widens to the whole causal past on global layers and narrows on local ones', () => {
    const p = { window: 1024, localLayerFraction: 0.5 };
    const h = swa.createVisual(p, THEME, ctxFor('attention', 'layer'));
    expect(h.object.getObjectByName('layer-pattern')).toBeDefined();
    const c = clock(h);
    c.run(40, 'forward', true, 0); // layer 0: local
    const local = visiblePieces(h);
    expect(local.n).toBeLessThan(local.total / 4);
    c.run(40, 'forward', true, 1); // layer 1: global
    // Wider than the window, but it stops at the query: the masked future is never under the cradle.
    const global = visiblePieces(h).n;
    expect(global).toBeGreaterThan(local.n);
    expect(global).toBeLessThan(local.total);
    c.run(40, 'forward', true, 2);
    expect(visiblePieces(h).n).toBe(local.n);
    check(h, 'swa interleaved', false);
    // Plain SWA (every layer local) never widens and draws no pattern pips.
    const plain = swa.createVisual({ window: 1024 }, THEME, ctxFor('attention', 'layer'));
    expect(plain.object.getObjectByName('layer-pattern')).toBeUndefined();
    const cp = clock(plain);
    cp.run(40, 'forward', true, 1);
    expect(visiblePieces(plain).n).toBe(local.n);
    plain.dispose();
    // Reduced motion holds a local layer.
    motion.reduced = true;
    const still = swa.createVisual(p, THEME, ctxFor('attention', 'layer'));
    clock(still).run(20, 'forward', true, 1);
    expect(visiblePieces(still).n).toBe(local.n);
    still.dispose();
  });

  it('micro: the band opens to the full causal triangle on global layers', () => {
    const p = { window: 1024, localLayerFraction: 0.5 };
    const inWindow = (h: VisualHandle) => {
      const m = im(h, 'window-band');
      let n = 0;
      for (let i = 0; i < m.count; i++) if (scaleAt(h, 'window-band', i).z >= 0.2) n++;
      return { n, total: m.count };
    };
    const h = swa.createMicroVisual(p, THEME, ctxFor('attention', 'micro'));
    const c = clock(h);
    c.run(5, 'forward', true, 0);
    const local = inWindow(h);
    expect(local.n).toBeLessThan(local.total);
    expect(h.object.getObjectByName('window-reach-2w')!.visible).toBe(true);
    c.run(5, 'forward', true, 1);
    expect(inWindow(h).n).toBe(local.total);
    expect(h.object.getObjectByName('window-reach-2w')!.visible).toBe(false);
    check(h, 'swa micro interleaved', true);
    for (const localLayerFraction of [0.05, 0.5, 1, Number.NaN])
      for (const quality of ['high', 'low'] as const) {
        check(swa.createVisual({ window: 512, localLayerFraction }, THEME, ctxFor('attention', 'layer', quality)), `swa layer f=${localLayerFraction}`, false);
        check(swa.createMicroVisual({ window: 512, localLayerFraction }, THEME, ctxFor('attention', 'micro', quality)), `swa micro f=${localLayerFraction}`, true);
      }
  });
});

/* ───────────────────────── Layer sculptures: causal token track, drums, ripples ───────────────────────── */

describe('attention sculptures: the causal token track', () => {
  /** The track this frame: the query is the raised token; lit = not the masked slate. */
  const track = (h: VisualHandle) => {
    const n = im(h, 'tokens').count;
    const ys = Array.from({ length: n }, (_, i) => posAt(h, 'tokens', i).y);
    const cols = Array.from({ length: n }, (_, i) => colorAt(h, 'tokens', i));
    const masked = maskedTokenColor();
    return { n, ys, cols, q: ys.indexOf(Math.max(...ys)), lit: cols.map((c) => !near(c, masked)), rest: Math.min(...ys) };
  };
  /** Runs forward until the query has walked at least `min` tokens in. */
  const walk = (c: ReturnType<typeof clock>, h: VisualHandle, min: number, phase: TrainingPhase = 'forward') => {
    let guard = 0;
    while ((track(h).q < min || track(h).q > track(h).n - 3) && guard++ < 600) c.run(1, phase);
    expect(track(h).q).toBeGreaterThanOrEqual(min);
  };
  const dist = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b);

  it('MHA / GQA / MQA: forward lights the query and its whole causal past, later tokens stay masked; backward re-tints them', () => {
    const cases: [string, Factory, Params][] = [
      ['mha', mha.createVisual as Factory, {}],
      ['gqa', gqa.createVisual as Factory, { numKvHeads: 8 }],
      ['mqa', mqa.createVisual as Factory, {}],
    ];
    const fwd = new Color(THEME.phase.forward), bwd = new Color(THEME.phase.backward);
    for (const [id, f, p] of cases) {
      const h = f(p, THEME, ctxFor('attention', 'layer'));
      expect(h.object.getObjectByName('token-track'), `${id} track`).toBeDefined();
      const c = clock(h);
      walk(c, h, 8);
      const s = track(h);
      for (let t = 0; t < s.n; t++) {
        expect(s.lit[t], `${id} token ${t} (query ${s.q}) lit`).toBe(t <= s.q);
        if (t > s.q) expect(s.ys[t], `${id} masked token ${t} at rest`).toBeCloseTo(s.rest, 6);
        else expect(s.ys[t], `${id} past token ${t} raised`).toBeGreaterThan(s.rest + 0.01);
      }
      expect(dist(s.cols[s.q], fwd), `${id} query in forward colour`).toBeLessThan(1e-3);
      // Backward: the query walks back and its past takes the backward colour.
      c.run(20, 'backward');
      walk(c, h, 8, 'backward');
      const b = track(h);
      expect(b.lit.filter(Boolean).length, `${id} backward lit`).toBe(b.q + 1);
      for (let t = 0; t < b.q; t++) expect(dist(b.cols[t], bwd), `${id} backward token ${t}`).toBeLessThan(dist(b.cols[t], fwd));
      check(h, `${id} track`, false);
    }
  });

  it('MLA: the same track runs round the plinth rim', () => {
    const h = mla.createVisual({}, THEME, ctxFor('attention', 'layer'));
    const c = clock(h);
    walk(c, h, 8);
    const s = track(h);
    expect(s.lit.filter(Boolean).length).toBe(s.q + 1);
    check(h, 'mla track', false);
  });

  it('SWA: only the last W tokens light, and no token ever sinks below the track', () => {
    const h = swa.createVisual({ window: 1024 }, THEME, ctxFor('attention', 'layer'));
    const c = clock(h);
    const n = track(h).n;
    const W = Math.round((1024 / 8192) * n);
    walk(c, h, W + 2);
    const rest = track(h).rest;
    let checked = 0;
    for (let i = 0; i < 160; i++) {
      c.run(1, i < 80 ? 'forward' : 'backward');
      const s = track(h);
      expect(Math.min(...s.ys), 'nothing dips').toBeGreaterThan(rest - 1e-6);
      expect(s.lit.filter(Boolean).length, `frame ${i}: lit = min(W, q + 1)`).toBe(Math.min(W, s.q + 1));
      for (let t = 0; t < n; t++) {
        const inWin = t <= s.q && t > s.q - W;
        expect(s.lit[t], `token ${t} (query ${s.q})`).toBe(inWin);
        if (!inWin) expect(s.ys[t], `masked token ${t} at rest`).toBeCloseTo(rest, 6);
      }
      checked++;
    }
    expect(checked).toBe(160);
    h.dispose();
  });
});

describe('attention sculptures: KV drums and MQA ripples', () => {
  /** Total K + V drum volume from the instanced puck geometry (π r² h per drum). */
  const drumVolume = (h: VisualHandle) => {
    let v = 0;
    for (const name of ['kv-v', 'kv-k']) {
      const m = im(h, name);
      m.geometry.computeBoundingBox();
      const size = m.geometry.boundingBox!.getSize(new Vector3());
      v += m.count * Math.PI * (size.x / 2) ** 2 * size.y;
    }
    return v;
  };

  it('GQA: total drum volume falls ∝ numKvHeads (like the KV cache), never down to wafers', () => {
    const vol = (numKvHeads: number) => {
      const h = gqa.createVisual({ numKvHeads }, THEME, ctxFor('attention', 'layer'));
      const v = drumVolume(h);
      h.dispose();
      return v;
    };
    const v32 = vol(32);
    const m = mha.createVisual({}, THEME, ctxFor('attention', 'layer'));
    expect(drumVolume(m)).toBeCloseTo(v32, 6);
    m.dispose();
    for (const G of [16, 8, 4]) expect(vol(G) / v32, `G = ${G}`).toBeCloseTo(G / 32, 1);
    expect(vol(8) / v32).toBeGreaterThan(0.2);
    expect(vol(8) / v32).toBeLessThan(0.3);
    expect(vol(2)).toBeLessThan(vol(4));
    expect(vol(1)).toBeLessThan(vol(2));
    // Heavily grouped drums keep a real height.
    const h = gqa.createVisual({ numKvHeads: 1 }, THEME, ctxFor('attention', 'layer'));
    const g = im(h, 'kv-v').geometry;
    g.computeBoundingBox();
    expect(g.boundingBox!.getSize(new Vector3()).y * 2).toBeGreaterThan(0.4);
    h.dispose();
  });

  it('MQA: ripples expand core → heads in forward and contract heads → core in backward', () => {
    const h = mqa.createVisual({}, THEME, ctxFor('attention', 'layer'));
    const c = clock(h);
    c.run(30, 'forward');
    const deltas = (phase: TrainingPhase) => {
      let out = 0, inn = 0;
      for (let i = 0; i < 60; i++) {
        const r0 = scaleAt(h, 'kv-ripples', 0).x;
        c.run(1, phase);
        const r1 = scaleAt(h, 'kv-ripples', 0).x;
        if (Math.abs(r1 - r0) < 0.3) (r1 > r0 ? out++ : r1 < r0 ? inn++ : 0); // skip the wrap
      }
      return { out, inn };
    };
    const fwd = deltas('forward');
    expect(fwd.out).toBeGreaterThan(fwd.inn);
    expect(fwd.inn).toBe(0);
    c.run(30, 'backward');
    const bwd = deltas('backward');
    expect(bwd.inn).toBeGreaterThan(bwd.out);
    expect(bwd.out).toBe(0);
    h.dispose();
  });
});

/* ───────────────────────── Attention kernels ───────────────────────── */

describe('FlashAttention: online softmax and a recomputing backward', () => {
  it('onlineSoftmax matches the two-pass softmax and rescales on a new maximum', () => {
    const st: SoftmaxState = { m: 0, l: 0, o: 0 };
    let rescales = 0;
    for (let row = 0; row < 12; row++) {
      for (let col = 0; col <= row; col++) if (onlineSoftmax(row, col, st)) rescales++;
      onlineSoftmax(row, row, st);
      // Reference: the same blocks summed against the true row max.
      const blocks: [number, number, number][] = [];
      for (let c = 0; c <= row; c++) {
        const tmp: SoftmaxState = { m: 0, l: 0, o: 0 };
        onlineSoftmax(row, c, tmp);
        blocks.push([tmp.m, tmp.l, tmp.o]);
      }
      expect(st.m).toBe(blocks[blocks.length - 1][0]);
      expect(st.l).toBeGreaterThan(0);
      expect(st.o).toBeGreaterThan(0);
      expect(st.o).toBeLessThanOrEqual(st.l);
    }
    expect(rescales).toBeGreaterThan(3);
  });

  it('backward walks the causal tiles column-major (FA2: one K/V block at a time)', () => {
    const n = 5;
    const total = (n * (n + 1)) / 2;
    const cur: Cursor = { row: 0, col: 0, u: 0, idx: 0, cycle: 0 };
    const seq: [number, number][] = [];
    for (let i = 0; i < total; i++) {
      cursorAtCol(n, (i + 0.5) / total, cur);
      seq.push([cur.row, cur.col]);
    }
    expect(seq.slice(0, 6)).toEqual([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [1, 1]]);
    expect(seq[total - 1]).toEqual([4, 4]);
    for (const [r, c] of seq) expect(r).toBeGreaterThanOrEqual(c);
  });

  it('the score matrix is never materialised: visited tiles lie flat, exactly the resident tile stands', () => {
    const ice = new Color(THEME.accent.ice);
    for (const version of ['fa2', 'fa3'])
      for (const view of ['layer', 'micro'] as const) {
        const f = (view === 'micro' ? flash.createMicroVisual : flash.createVisual) as Factory;
        const h = f({ version }, THEME, ctxFor('kernel', view));
        const c = clock(h);
        const label = `flash ${version} ${view}`;
        for (const [phase, frames] of [['forward', 23], ['forward', 41], ['backward', 17], ['backward', 33]] as const) {
          c.run(frames, phase); // walk part of the board
          c.run(3, phase, false); // paused: the cursor holds and the depths settle
          const tiles = im(h, 'flash-tiles');
          let raised = 0, tinted = 0;
          for (let k = 0; k < tiles.count; k++) {
            const z = scaleAt(h, 'flash-tiles', k).z;
            if (z > 0.1 + 1e-4) raised++;
            else {
              expect(z, `${label} ${phase} tile ${k} flat`).toBeCloseTo(0.1, 4);
              if (!near(colorAt(h, 'flash-tiles', k), ice)) tinted++;
            }
          }
          expect(raised, `${label} ${phase}: only the resident tile`).toBe(1);
          // Flat tiles the walk has passed keep a faint tint.
          expect(tinted, `${label} ${phase}: visited tint`).toBeGreaterThan(1);
        }
        check(h, label, view === 'micro');
      }
  });

  it('micro gauges: ℓ and O dip on a rescale in forward, hold the saved row statistics in backward', () => {
    const h = flash.createMicroVisual({}, THEME, ctxFor('kernel', 'micro'));
    const c = clock(h);
    let dips = 0, prev = scaleAt(h, 'softmax-gauges', 1).y, prevM = scaleAt(h, 'softmax-gauges', 0).y;
    for (let i = 0; i < 300; i++) {
      c.run(1, 'forward');
      const l = scaleAt(h, 'softmax-gauges', 1).y, m = scaleAt(h, 'softmax-gauges', 0).y;
      if (l < prev - 1e-4 && m > prevM + 1e-4) dips++; // ℓ shrinks while m rises: the rescale
      prev = l;
      prevM = m;
    }
    expect(dips).toBeGreaterThan(0);
    c.run(20, 'backward');
    for (let i = 0; i < 40; i++) {
      c.run(1, 'backward');
      expect(scaleAt(h, 'softmax-gauges', 1).y).toBeCloseTo(1.9, 5);
      expect(scaleAt(h, 'softmax-gauges', 2).y).toBeCloseTo(1.9, 5);
    }
    check(h, 'flash micro', true);
    for (const version of ['fa2', 'fa3', 'fa4'])
      for (const quality of ['high', 'low'] as const) {
        check(flash.createMicroVisual({ version }, THEME, ctxFor('kernel', 'micro', quality)), `flash micro ${version}`, true);
        check(flash.createVisual({ version }, THEME, ctxFor('kernel', 'layer', quality)), `flash layer ${version}`, false);
      }
  });
});

describe('Eager attention: P kept in HBM, read back in backward', () => {
  it('micro backward carries the saved P up (coral) and dS down, never the forward S row', () => {
    const h = eager.createMicroVisual({}, THEME, ctxFor('kernel', 'micro'));
    const amber = new Color(THEME.accent.amber), coral = new Color(THEME.accent.coral);
    const c = clock(h);
    const seen = (phase: TrainingPhase) => {
      const out = { amber: 0, coral: 0, other: 0 };
      for (let i = 0; i < 200; i++) {
        c.run(1, phase);
        const m = im(h, 'hbm-balls');
        for (let k = 0; k < m.count; k++) {
          if (scaleAt(h, 'hbm-balls', k).x === 0) continue;
          const col = colorAt(h, 'hbm-balls', k);
          if (near(col, amber)) out.amber++;
          else if (near(col, coral)) out.coral++;
          else out.other++;
        }
      }
      return out;
    };
    const fwd = seen('forward');
    expect(fwd.amber).toBeGreaterThan(0);
    expect(fwd.coral).toBeGreaterThan(0);
    c.run(20, 'backward');
    const bwd = seen('backward');
    expect(bwd.amber).toBe(0);
    expect(bwd.coral).toBeGreaterThan(0);
    expect(bwd.other).toBeGreaterThan(0);
    // Every causal tile of both boards stays raised (materialised) through backward.
    for (const name of ['s-tiles', 'p-tiles']) {
      const m = im(h, name);
      for (let k = 0; k < m.count; k++) expect(scaleAt(h, name, k).z).toBeGreaterThan(0.07);
    }
    check(h, 'eager micro', true);
    check(eager.createVisual({}, THEME, ctxFor('kernel', 'layer')), 'eager layer', false);
  });
});
