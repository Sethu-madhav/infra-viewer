import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, InstancedMesh, Material, Matrix4, Mesh, Quaternion, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, Theme, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { THEME } from './theme';
import { hash01 } from './lib/rng';
import { LOGIT_TOTAL, buildEmbedding, buildEmbeddingMicro, sheetCount } from './builders/embedding';
import { buildAlibi, buildLearnedAbsolute, buildRotary, contextSweep, usedPositions, yarnTurns } from './builders/posenc';
import { buildAlibiMicro, buildLearnedMicro, buildRotaryMicro } from './builders/posencMicro';

/* ───────────── helpers (trimmed copies of visuals.test.ts) ───────────── */

type Factory = (params: Params, theme: Theme, ctx: VisualBuildContext) => VisualHandle;
const SLOTS: SlotId[] = ['embedding', 'posenc', 'norm', 'attention', 'kernel', 'ffn', 'precision', 'optimizer', 'recompute', 'parallelism', 'hardware', 'fabric'];
const PHASES: TrainingPhase[] = ['forward', 'loss', 'backward', 'sync'];

function config(seqLen = 8192): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s, { moduleId: s, params: {} }])) as ArchConfig['slots'];
  return { version: 1, name: 'test', model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 }, training: { seqLen, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 }, slots };
}
function ctxFor(slot: SlotId, view: ZoomLevel, quality: 'high' | 'low' = 'high', seqLen = 8192): VisualBuildContext {
  return { theme: THEME, view, slot, config: config(seqLen), sim: null, anchors: LAYER_ANCHORS, quality };
}
function frame(): FrameState {
  return { time: 0, dt: 1 / 60, phase: 'forward', phaseT: 0, stepT: 0, stepIndex: 0, playing: true, heatmap: false, severity: { kind: 'compute', score: 0 }, heatColor: '#ff2e4d', hovered: false, selected: false };
}
/** Plays `n` frames of `phase` with phaseT running 0 → 1, at step `step`. */
function run(h: VisualHandle, phase: TrainingPhase, n: number, step = 0, f = frame()): FrameState {
  for (let i = 0; i < n; i++) {
    f.time += f.dt;
    f.phase = phase;
    f.phaseT = Math.min(1, i / Math.max(1, n - 1));
    f.stepIndex = step;
    h.update?.(f);
  }
  return f;
}
/** One full step through every phase. */
function step(h: VisualHandle, s: number, n = 90, f = frame()): FrameState {
  for (const p of PHASES) run(h, p, n, s, f);
  return f;
}
function drive(h: VisualHandle): void {
  const f = frame();
  let n = 0;
  for (const playing of [true, false])
    for (const phase of PHASES)
      for (let k = 0; k < 6; k++) {
        n++;
        f.time += f.dt;
        f.phase = phase;
        f.phaseT = k / 5;
        f.stepIndex = Math.floor(n / 24);
        f.playing = playing;
        h.update?.(f);
      }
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

/** Animates through every phase, checks finiteness, then disposal of every geometry / material. */
function check(h: VisualHandle, label: string): void {
  const geos = new Set<BufferGeometry>();
  const mats = new Set<Material>();
  h.object.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh) {
      geos.add(m.geometry);
      for (const mm of Array.isArray(m.material) ? m.material : [m.material]) mats.add(mm);
    }
  });
  expect(() => drive(h), label).not.toThrow();
  h.object.traverse((o) => {
    const im = o as InstancedMesh;
    if (im.isInstancedMesh) for (const v of im.instanceMatrix.array) expect(Number.isFinite(v), `${label}: ${im.name} finite`).toBe(true);
  });
  h.dispose();
  for (const g of geos) expect(disposedGeos.has(g), `${label}: geometry disposed`).toBe(true);
  for (const m of mats) expect(disposedMats.has(m), `${label}: material disposed`).toBe(true);
  expect(h.object.children.length, label).toBe(0);
}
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

const inst = (h: VisualHandle, name: string) => {
  const im = h.object.getObjectByName(name) as InstancedMesh | undefined;
  if (!im) throw new Error(`no ${name}`);
  return im;
};
const m4 = new Matrix4(), pv = new Vector3(), qv = new Quaternion(), sv = new Vector3();
const posAt = (h: VisualHandle, name: string, i: number) => {
  inst(h, name).getMatrixAt(i, m4);
  m4.decompose(pv, qv, sv);
  return { p: pv.clone(), q: qv.clone(), s: sv.clone() };
};
const colorAt = (h: VisualHandle, name: string, i: number) => {
  const c = new Color();
  inst(h, name).getColorAt(i, c);
  return c;
};
const colors = (h: VisualHandle, name: string) => Array.from({ length: inst(h, name).count }, (_, i) => colorAt(h, name, i));
/** How far a colour has been pulled toward the backward phase colour (orange: r up, b down). */
const warm = (c: Color) => c.r - c.b;
const BACK = new Color(THEME.phase.backward);
/** Fraction of the way `c` has moved from `rest` toward the backward phase colour (0 = untouched). */
const pull = (c: Color, rest: Color) => {
  const dr = BACK.r - rest.r, dg = BACK.g - rest.g, db = BACK.b - rest.b;
  const den = dr * dr + dg * dg + db * db;
  return den < 1e-9 ? 0 : ((c.r - rest.r) * dr + (c.g - rest.g) * dg + (c.b - rest.b) * db) / den;
};

/* ───────────── Embedding & LM head ───────────── */

describe('embedding: softmax logits, sparse input / dense head gradients', () => {
  const ctx = () => ctxFor('embedding', 'layer');
  const heights = (h: VisualHandle) => Array.from({ length: 12 }, (_, i) => posAt(h, 'logit-bars', i).s.y);

  it('loss bars renormalise to a fixed total and pick out the target, even when it is not the top guess', () => {
    for (const s of [0, 1, 3, 7]) {
      const out = probe(buildEmbedding, {}, ctx(), `logits step ${s}`, (h) => {
        run(h, 'forward', 90, s);
        run(h, 'loss', 120, s);
        const hs = heights(h);
        const loss = new Color(THEME.phase.loss);
        const targets = colors(h, 'logit-bars').map((c, i) => (Math.abs(c.r - loss.r) + Math.abs(c.g - loss.g) + Math.abs(c.b - loss.b) < 1e-3 ? i : -1)).filter((i) => i >= 0);
        return { hs, targets };
      });
      const sum = out.hs.reduce((a, b) => a + (b - 0.03), 0);
      expect(sum, `step ${s}`).toBeCloseTo(LOGIT_TOTAL, 2);
      expect(out.targets.length, `step ${s}: one target`).toBe(1);
      const top = out.hs.indexOf(Math.max(...out.hs));
      // Every fourth step a distractor outranks the target (high-loss token).
      if (s % 4 === 3) expect(top).not.toBe(out.targets[0]);
      else expect(top).toBe(out.targets[0]);
    }
  });

  it('backward shows |p − y| on every bar (dense), still summing like the softmax', () => {
    const out = probe(buildEmbedding, {}, ctx(), 'logit grad', (h) => {
      run(h, 'loss', 120);
      const p = heights(h).map((x) => (x - 0.03) / LOGIT_TOTAL);
      run(h, 'backward', 120);
      const g = heights(h).map((x) => (x - 0.03) / LOGIT_TOTAL);
      const back = colors(h, 'logit-bars').map(warm);
      return { p, g, back };
    });
    const t = out.p.indexOf(Math.max(...out.p));
    for (let i = 0; i < 12; i++) expect(out.g[i]).toBeCloseTo(i === t ? 1 - out.p[i] : out.p[i], 2);
    // Every bar takes the backward tint.
    for (const w of out.back) expect(w).toBeGreaterThan(warm(new Color(THEME.accent.violet)) + 0.1);
  });

  /** Sheets looked up at step s (mirrors `pick` in buildEmbedding). */
  const inBatch = (s: number, nS: number) => {
    const set = new Set<number>();
    for (let i = 0; i < 4; i++) set.add(Math.min(nS - 1, Math.floor(hash01(s * 977 + 3 + 23, i) * nS)));
    return set;
  };

  it('untied: only looked-up sheets take the gradient; every LM-head sheet does', () => {
    const vocab = 1_000_000;
    const nS = sheetCount(vocab);
    // A step whose batch leaves at least one sheet untouched.
    let s = 0;
    while (inBatch(s, nS).size === nS) s++;
    const batch = inBatch(s, nS);
    const out = probe(buildEmbedding, { vocabSize: vocab }, ctx(), 'sparse untied', (h) => {
      run(h, 'forward', 2, s);
      const rest = colors(h, 'vocab-sheets');
      const headRest = colors(h, 'lm-head');
      run(h, 'forward', 90, s);
      run(h, 'loss', 60, s);
      run(h, 'backward', 120, s);
      return { rest, headRest, table: colors(h, 'vocab-sheets'), head: colors(h, 'lm-head') };
    });
    for (let k = 0; k < nS; k++) {
      if (batch.has(k)) expect(pull(out.table[k], out.rest[k]), `sheet ${k} in batch`).toBeGreaterThan(0.1);
      else expect(pull(out.table[k], out.rest[k]), `sheet ${k} untouched`).toBeLessThan(0.01);
      expect(pull(out.head[k], out.headRest[k]), `head sheet ${k}`).toBeGreaterThan(0.1);
    }
  });

  it('tied: the dense head gradient lands on every table sheet, looked-up sheets stronger', () => {
    const vocab = 1_000_000;
    const nS = sheetCount(vocab);
    let s = 0;
    while (inBatch(s, nS).size === nS) s++;
    const batch = inBatch(s, nS);
    const out = probe(buildEmbedding, { vocabSize: vocab, tied: true }, ctx(), 'sparse tied', (h) => {
      run(h, 'forward', 2, s);
      const rest = colors(h, 'vocab-sheets');
      const beadRest = colorAt(h, 'tied-beads', 0);
      run(h, 'forward', 90, s);
      run(h, 'loss', 60, s);
      run(h, 'backward', 120, s);
      return { rest, table: colors(h, 'vocab-sheets'), bead: pull(colorAt(h, 'tied-beads', 0), beadRest) };
    });
    const lift = out.table.map((c, k) => pull(c, out.rest[k]));
    const inside = lift.filter((_, k) => batch.has(k));
    const outside = lift.filter((_, k) => !batch.has(k));
    for (const d of outside) expect(d).toBeGreaterThan(0.05);
    expect(Math.min(...inside)).toBeGreaterThan(Math.max(...outside));
    expect(out.bead, 'beads carry the gradient').toBeGreaterThan(0.1);
  });

  it('sync consumes the gradient tint before the next forward', () => {
    probe(buildEmbedding, { tied: true }, ctx(), 'sync clears', (h) => {
      run(h, 'forward', 2, 0);
      const rest = colors(h, 'lm-head');
      step(h, 0);
      run(h, 'forward', 30, 1);
      colors(h, 'lm-head').forEach((c, k) => expect(Math.abs(pull(c, rest[k]))).toBeLessThan(0.02));
      return 0;
    });
  });

  it('micro: softmax bars sum to a fixed total; backward tints used rows only (untied) and the whole head', () => {
    const ctxM = () => ctxFor('embedding', 'micro');
    for (const tied of [false, true]) {
      const out = probe(buildEmbeddingMicro, { tied }, ctxM(), `micro tied=${tied}`, (h) => {
        const V = inst(h, 'softmax-bars').count;
        run(h, 'forward', 2);
        const restE = colors(h, 'embed-table');
        const restL = colors(h, 'lm-table');
        run(h, 'forward', 240);
        run(h, 'loss', 120);
        const sum = Array.from({ length: V }, (_, c) => posAt(h, 'softmax-bars', c).s.y - 0.04).reduce((a, b) => a + b, 0);
        run(h, 'backward', 30);
        const e = colors(h, 'embed-table').map((c, i) => pull(c, restE[i]));
        const l = colors(h, 'lm-table').map((c, i) => pull(c, restL[i]));
        return { V, sum, e, l, Dv: inst(h, 'embed-vector').count };
      });
      expect(out.sum).toBeCloseTo(2.0, 1);
      for (const d of out.l) expect(d, 'dense head').toBeGreaterThan(0.08);
      const rows = Array.from({ length: out.V }, (_, r) => Math.min(...out.e.slice(r * out.Dv, (r + 1) * out.Dv)));
      const hit = rows.filter((d) => d > 0.15).length;
      expect(hit, 'some rows were looked up').toBeGreaterThan(0);
      if (!tied) expect(rows.filter((d) => d < 0.03).length, 'untouched rows stay clean').toBeGreaterThan(0);
      else for (const d of rows) expect(d, 'tied: whole table').toBeGreaterThan(0.08);
    }
  });

  it('builds, animates and disposes at both qualities, tied and untied, layer and standalone', () => {
    for (const quality of ['high', 'low'] as const)
      for (const tied of [false, true]) {
        probe(buildEmbedding, { tied }, ctxFor('embedding', 'layer', quality), `embed ${quality} ${tied}`, () => 0);
        probe(buildEmbedding, { tied }, { ...ctxFor('embedding', 'layer', quality), standalone: true }, `embed sa ${quality} ${tied}`, () => 0);
        probe(buildEmbeddingMicro, { tied }, ctxFor('embedding', 'micro', quality), `embed micro ${quality} ${tied}`, () => 0);
      }
  });
});

/* ───────────── RoPE / YaRN ───────────── */

describe('rotary: constant q·k readout, V passes through, YaRN seen-range arcs', () => {
  const ropeMicro: Factory = (p, t, c) => buildRotaryMicro(p, t, c);
  const yarn = (s: number): Factory => (p, t, c) => buildRotary(p, t, c, s);
  const yarnMicro = (s: number): Factory => (p, t, c) => buildRotaryMicro(p, t, c, s);

  it('micro: one dot gauge per rotated pair reading cos(θΔ), frozen while the hands slide', () => {
    for (const rotaryPct of [1, 0.5]) {
      const out = probe(ropeMicro, { rotaryPct }, ctxFor('posenc', 'micro'), `rope gauge ${rotaryPct}`, (h) => {
        const g0 = Array.from(inst(h, 'dot-gauge').instanceMatrix.array);
        const a0 = Array.from(inst(h, 'arrows').instanceMatrix.array);
        run(h, 'forward', 120);
        return { n: inst(h, 'dot-gauge').count, same: Array.from(inst(h, 'dot-gauge').instanceMatrix.array).every((v, i) => v === g0[i]), moved: Array.from(inst(h, 'arrows').instanceMatrix.array).some((v, i) => Math.abs(v - a0[i]) > 1e-3) };
      });
      expect(out.n).toBe(Math.max(1, Math.round(6 * rotaryPct)));
      expect(out.same, 'gauge constant').toBe(true);
      expect(out.moved, 'hands slide').toBe(true);
    }
    // A larger θ slows the pairs, so θΔ shrinks and cos grows toward 1 (taller bars).
    const tall = (theta: number) => probe(ropeMicro, { theta }, ctxFor('posenc', 'micro'), `gauge θ=${theta}`, (h) => posAt(h, 'dot-gauge', 5).s.y * Math.sign(posAt(h, 'dot-gauge', 5).p.y - posAt(h, 'dot-gauge-zero', 5).p.y));
    expect(tall(1e8)).toBeGreaterThan(tall(100));
  });

  it('micro: V cubes slide past the rings without ever turning', () => {
    probe(ropeMicro, {}, ctxFor('posenc', 'micro'), 'v lane', (h) => {
      const x0 = posAt(h, 'v-passthrough', 0).p.x;
      let moved = false;
      for (let k = 0; k < 6; k++) {
        run(h, 'forward', 20);
        inst(h, 'v-passthrough').getMatrixAt(0, m4);
        const e = m4.elements;
        // Pure scale + translation: no off-diagonal terms, so no rotation.
        expect(Math.abs(e[1]) + Math.abs(e[2]) + Math.abs(e[4]) + Math.abs(e[6]) + Math.abs(e[8]) + Math.abs(e[9])).toBeLessThan(1e-6);
        const p = new Vector3().setFromMatrixPosition(m4);
        if (Math.abs(p.x - x0) > 0.05) moved = true;
      }
      expect(moved).toBe(true);
      return 0;
    });
  });

  it('contextSweep runs 0 → 1 over a sequence and returns to 0', () => {
    expect(contextSweep(0, 8)).toBe(0);
    expect(contextSweep(8, 8)).toBe(1);
    expect(contextSweep(4, 8)).toBe(0.5);
    expect(contextSweep(9, 8)).toBe(0);
    expect(contextSweep(8.5, 8)).toBeCloseTo(0.5, 6);
  });

  /** Clockwise angle from 12 o'clock of `name`[i] around hub `hub`[i]. */
  const clock = (h: VisualHandle, name: string, i: number, hubName: string, hubIndex = i) => {
    const b = posAt(h, name, i).p, c = posAt(h, hubName, hubIndex).p;
    const a = Math.atan2(b.x - c.x, b.y - c.y);
    return a < -1e-6 ? a + 2 * Math.PI : Math.max(0, a);
  };

  it('YaRN sculpture: seen arcs on every rotated ring, coral beyond on slow rings, slow hands stay inside', () => {
    const N = 4;
    const r = yarnTurns(N, 10000, 4096, 128);
    expect(r[N - 1]).toBeLessThan(1);
    const out = probe(yarn(8), {}, ctxFor('posenc', 'layer'), 'yarn arcs', (h) => {
      const seen = h.object.getObjectByName('seen-arcs')!.children.length;
      const ood = !!h.object.getObjectByName(`ood-arc-${N - 1}`);
      let maxReal = 0, maxGhost = 0;
      const f = frame();
      for (let k = 0; k < 600; k++) {
        f.time += f.dt;
        f.dt = 1 / 30;
        h.update?.(f);
        maxReal = Math.max(maxReal, clock(h, 'rotary-balls', N - 1, 'ring-hubs'));
        // Ghost hand centre sits halfway out along its direction.
        maxGhost = Math.max(maxGhost, clock(h, 'ghost-hands', N - 1, 'ring-hubs'));
      }
      return { seen, ood, maxReal, maxGhost };
    });
    expect(out.seen).toBe(N);
    expect(out.ood).toBe(true);
    expect(out.maxReal).toBeLessThanOrEqual(2 * Math.PI * r[N - 1] + 1e-3);
    expect(out.maxReal).toBeGreaterThan(2 * Math.PI * r[N - 1] * 0.9);
    expect(out.maxGhost).toBeGreaterThan(2 * Math.PI * r[N - 1] * 2);
    // Scale 1: nothing to extend, no coral and no ghost hands; low quality skips the ghost hands.
    expect(probe(yarn(1), {}, ctxFor('posenc', 'layer'), 'yarn s=1', (h) => !!h.object.getObjectByName('ood-arcs') || !!h.object.getObjectByName('ghost-hands'))).toBe(false);
    expect(probe(yarn(8), {}, ctxFor('posenc', 'layer', 'low'), 'yarn low', (h) => !!h.object.getObjectByName('ghost-hands'))).toBe(false);
    // Plain RoPE has none of it.
    expect(probe((p, t, c) => buildRotary(p, t, c), {}, ctxFor('posenc', 'layer'), 'rope', (h) => !!h.object.getObjectByName('seen-arcs'))).toBe(false);
  });

  it('YaRN micro: slow-ring q stays inside its seen arc, the unscaled ghost runs past it', () => {
    const K = 6;
    const r = yarnTurns(K, 10000, 4096, 128);
    const slow = r.map((x, i) => (x < 1 ? i : -1)).filter((i) => i >= 0);
    expect(slow.length).toBeGreaterThan(0);
    const out = probe(yarnMicro(4), {}, ctxFor('posenc', 'micro'), 'yarn micro sweep', (h) => {
      const maxQ = new Array<number>(K).fill(0), maxG = new Array<number>(K).fill(0);
      const f = frame();
      for (let k = 0; k < 900; k++) {
        f.time += f.dt;
        f.dt = 1 / 30;
        h.update?.(f);
        for (const i of slow) {
          maxQ[i] = Math.max(maxQ[i], clock(h, 'arrow-heads', i, 'ring-hubs'));
          maxG[i] = Math.max(maxG[i], clock(h, 'ghost-heads', i, 'ring-hubs'));
        }
      }
      return { maxQ, maxG, seen: slow.every((i) => !!h.object.getObjectByName(`seen-arc-${i}`) && !!h.object.getObjectByName(`ood-arc-${i}`)) };
    });
    expect(out.seen).toBe(true);
    for (const i of slow) {
      const arc = 2 * Math.PI * r[i];
      expect(out.maxQ[i], `ring ${i} q inside`).toBeLessThanOrEqual(arc + 1e-3);
      expect(out.maxQ[i], `ring ${i} q reaches the end`).toBeGreaterThan(arc * 0.9);
      expect(out.maxG[i], `ring ${i} ghost past`).toBeGreaterThan(Math.min(2 * Math.PI - 0.2, arc * 1.5));
    }
  });

  it('rotary builds and disposes across quality and scale', () => {
    for (const quality of ['high', 'low'] as const)
      for (const s of [1, 4, 32]) {
        probe(yarn(s), { rotaryPct: 0.5 }, ctxFor('posenc', 'layer', quality), `yarn ${s} ${quality}`, () => 0);
        probe(yarnMicro(s), { rotaryPct: 0.5 }, ctxFor('posenc', 'micro', quality), `yarn micro ${s} ${quality}`, () => 0);
        probe(ropeMicro, { theta: 500000 }, ctxFor('posenc', 'micro', quality), `rope micro ${quality}`, () => 0);
      }
  });
});

/* ───────────── ALiBi ───────────── */

describe('ALiBi: bias added to the scores, no learning', () => {
  const L = 12;
  /** Index of cell (head h, query i, key j) in the micro's bias-bars. */
  const idx = (h: number, i: number, j: number) => h * ((L * (L + 1)) / 2) + (i * (i + 1)) / 2 + j;

  it('micro: scores sink after the bias is added, deeper with distance and with the steeper slope', () => {
    const out = probe(buildAlibiMicro, {}, ctxFor('posenc', 'micro'), 'alibi sink', (h) => {
      const H = (k: number) => posAt(h, 'bias-bars', k).s.y;
      const f = frame();
      run(h, 'forward', 40, 0, f);
      f.phaseT = 0.4;
      h.update?.(f);
      const raw = { far: H(idx(0, L - 1, 0)), diag: H(idx(0, L - 1, L - 1)) };
      run(h, 'forward', 60, 0, f);
      const biased = { far0: H(idx(0, L - 1, 0)), diag0: H(idx(0, L - 1, L - 1)), mid0: H(idx(0, L - 1, 6)), far2: H(idx(2, L - 1, 0)), rawFar2: 0 };
      return { raw, biased };
    });
    // Before the bias: far and near scores are alike (within the raw-score spread).
    expect(Math.abs(out.raw.far - out.raw.diag)).toBeLessThan(0.45);
    // After: the farther from the diagonal, the lower; steep head 1 sinks further than shallow head H.
    expect(out.biased.far0).toBeLessThan(out.biased.mid0);
    expect(out.biased.mid0).toBeLessThan(out.biased.diag0);
    expect(out.biased.far0).toBeLessThan(out.raw.far - 0.5);
    expect(out.biased.far2).toBeGreaterThan(out.biased.far0);
  });

  it('micro and sculpture: backward adds no gradient tint (no parameters)', () => {
    probe(buildAlibiMicro, {}, ctxFor('posenc', 'micro'), 'alibi no grad', (h) => {
      run(h, 'forward', 90);
      run(h, 'loss', 60);
      const hs = Array.from({ length: inst(h, 'bias-bars').count }, (_, k) => posAt(h, 'bias-bars', k).s.y);
      const cs = colors(h, 'bias-bars');
      run(h, 'backward', 60);
      let compared = 0;
      for (let k = 0; k < cs.length; k++) {
        // Skip the highlighted query rows (they lift and lighten in either snapshot).
        if (Math.abs(posAt(h, 'bias-bars', k).s.y - hs[k]) > 1e-6) continue;
        expect(colorAt(h, 'bias-bars', k).equals(cs[k])).toBe(true);
        compared++;
      }
      expect(compared).toBeGreaterThan(cs.length / 2);
      return 0;
    });
    probe(buildAlibi, {}, ctxFor('posenc', 'layer'), 'alibi sculpture no grad', (h) => {
      const before = colors(h, 'alibi-steps');
      step(h, 0, 40);
      colors(h, 'alibi-steps').forEach((c, k) => expect(c.equals(before[k])).toBe(true));
      return 0;
    });
  });

  it('micro builds, animates and disposes for every slope and quality', () => {
    for (const quality of ['high', 'low'] as const) for (const slopeBase of [1, 8, 16]) probe(buildAlibiMicro, { slopeBase }, ctxFor('posenc', 'micro', quality), `alibi ${slopeBase} ${quality}`, () => 0);
  });
});

/* ───────────── Learned absolute ───────────── */

describe('learned absolute: positions past seqLen are never trained', () => {
  it('usedPositions maps seqLen onto the table slots', () => {
    expect(usedPositions(10, 8192, 65536)).toBe(2);
    expect(usedPositions(10, 8192, 8192)).toBe(10);
    expect(usedPositions(10, 16384, 8192)).toBe(10);
    expect(usedPositions(10, 0, 8192)).toBe(10);
    expect(usedPositions(10, 1, 1e7)).toBe(1);
  });

  it('sculpture: bars past seqLen never lift and stay untinted on backward; used bars take the gradient', () => {
    const P = 10, U = usedPositions(P, 8192, 65536);
    const out = probe(buildLearnedAbsolute, { maxPositions: 65536 }, ctxFor('posenc', 'layer'), 'learned short seq', (h) => {
      run(h, 'loss', 30);
      const rest = colors(h, 'pos-tiles');
      const restY = Array.from({ length: P }, (_, p) => posAt(h, 'pos-tiles', p).p.y);
      let liftedPast = false, maxBallX = -Infinity;
      const f = frame();
      for (let k = 0; k < 300; k++) {
        f.time += f.dt;
        h.update?.(f);
        for (let p = U; p < P; p++) if (posAt(h, 'pos-tiles', p).p.y - restY[p] > 1e-4) liftedPast = true;
        maxBallX = Math.max(maxBallX, posAt(h, 'learned-ball', 0).p.x);
      }
      run(h, 'backward', 90, 0, f);
      return { lift: colors(h, 'pos-tiles').map((c, p) => pull(c, rest[p])), liftedPast, maxBallX, lastUsedX: posAt(h, 'pos-tiles', U - 1).p.x };
    });
    expect(out.liftedPast).toBe(false);
    expect(out.maxBallX).toBeLessThanOrEqual(out.lastUsedX + 1e-3);
    out.lift.forEach((d, p) => (p < U ? expect(d, `bar ${p} used`).toBeGreaterThan(0.05) : expect(Math.abs(d), `bar ${p} idle`).toBeLessThan(1e-6)));
  });

  it('micro: rows past seqLen are never pulled and stay untinted on backward', () => {
    const out = probe(buildLearnedMicro, { maxPositions: 65536 }, ctxFor('posenc', 'micro'), 'learned micro short', (h) => {
      const D = inst(h, 'pos-table').count;
      run(h, 'loss', 30);
      const rest = colors(h, 'pos-table');
      const restZ = Array.from({ length: D }, (_, i) => posAt(h, 'pos-table', i).s.z);
      let pulledPast = false;
      const f = frame();
      const P = Math.min(16, Math.max(6, Math.round(Math.log2(65536)) - 1));
      const U = usedPositions(P, 8192, 65536);
      const perRow = D / P;
      for (let k = 0; k < 400; k++) {
        f.time += f.dt;
        h.update?.(f);
        for (let i = U * perRow; i < D; i++) if (Math.abs(posAt(h, 'pos-table', i).s.z - restZ[i]) > 1e-4) pulledPast = true;
      }
      run(h, 'backward', 90, 0, f);
      const d = colors(h, 'pos-table').map((c, i) => pull(c, rest[i]));
      return { pulledPast, used: d.slice(0, U * perRow), past: d.slice(U * perRow) };
    });
    expect(out.pulledPast).toBe(false);
    expect(Math.min(...out.used.map(Math.abs))).toBeGreaterThan(0.02);
    for (const d of out.past) expect(Math.abs(d)).toBeLessThan(1e-6);
  });

  it('overflow keeps the stop-slam behaviour and every variant disposes cleanly', () => {
    for (const view of ['layer', 'micro'] as const)
      for (const maxPositions of [2048, 8192, 65536])
        for (const quality of ['high', 'low'] as const) {
          const f = view === 'micro' ? buildLearnedMicro : buildLearnedAbsolute;
          const ghosts = probe(f, { maxPositions }, ctxFor('posenc', view, quality), `learned ${view} ${maxPositions} ${quality}`, (h) => !!h.object.getObjectByName('overflow-ghosts'));
          expect(ghosts).toBe(maxPositions < 8192);
        }
  });
});

