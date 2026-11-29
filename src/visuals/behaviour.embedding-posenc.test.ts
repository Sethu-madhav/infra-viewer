import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Box3, BufferGeometry, Color, InstancedMesh, Material, Matrix4, Mesh, Quaternion, Vector3 } from 'three';
import type { ArchConfig, FrameState, Params, SlotId, Theme, TrainingPhase, VisualBuildContext, VisualHandle, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { CLAY, THEME } from './theme';
import { hash01 } from './lib/rng';
import { LOGIT_TOTAL, ROWS, STRIP_PULL, buildEmbedding, buildEmbeddingMicro, sheetCount } from './builders/embedding';
import { LEARNED_SEGMENTS, bandRadii, buildAlibi, buildLearnedAbsolute, buildNope, buildRotary, contextSweep, nopeTile, usedPositions, yarnTurns } from './builders/posenc';
import { buildAlibiMicro, buildLearnedMicro, buildRotaryMicro } from './builders/posencMicro';

const motion = vi.hoisted(() => ({ reduced: false }));
vi.mock('@/ui/motion', () => ({ reducedMotion: () => motion.reduced, useReducedMotion: () => motion.reduced }));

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
afterEach(() => {
  vi.restoreAllMocks();
  motion.reduced = false;
});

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

  /** Half-extents of an instanced part's geometry. */
  const half = (im: InstancedMesh) => {
    im.geometry.computeBoundingBox();
    return im.geometry.boundingBox!.max.clone();
  };
  /**
   * Row strip / rule / ball `i` of `name` in the frame of the table sheet it lies on: that sheet's
   * index, the part's centre there, and how far its top stands above the sheet's top face.
   */
  const onSheet = (h: VisualHandle, name: string, i: number) => {
    const sheets = inst(h, 'vocab-sheets'), part = inst(h, name);
    const sh = half(sheets), ph = half(part);
    const m = new Matrix4(), mk = new Matrix4(), q = new Quaternion(), qk = new Quaternion();
    part.getMatrixAt(i, m);
    const c = new Vector3().setFromMatrixPosition(m);
    m.decompose(new Vector3(), q, new Vector3());
    for (let k = 0; k < sheets.count; k++) {
      sheets.getMatrixAt(k, mk);
      mk.decompose(new Vector3(), qk, new Vector3());
      const local = c.clone().applyMatrix4(mk.clone().invert());
      const proud = local.y + ph.y - sh.y;
      // Resting on (or set into) this sheet's top face, not the one 0.3 below or above.
      if (Math.abs(local.y) < 0.2 && proud > -0.01) return { k, x: local.x, y: local.y, z: local.z, proud, turned: Math.abs(q.dot(qk)), sheetHalf: sh, partHalf: ph };
    }
    throw new Error(`${name} ${i} lies on no sheet`);
  };
  const B = 4;
  const strips = (h: VisualHandle) => Array.from({ length: B }, (_, i) => onSheet(h, 'row-strips', i));
  /** The pose every strip holds at rest: centred in its sheet, flush (top barely proud), inside the footprint, turned with it. */
  const expectFlush = (h: VisualHandle, label: string) => {
    for (const s of strips(h)) {
      expect(Math.abs(s.x), `${label}: strip centred`).toBeLessThan(1e-3);
      expect(s.proud, `${label}: strip barely proud`).toBeGreaterThanOrEqual(0);
      expect(s.proud, `${label}: strip barely proud`).toBeLessThan(0.02);
      expect(s.partHalf.x, `${label}: strip spans the sheet`).toBeGreaterThan(s.sheetHalf.x * 0.8);
      expect(Math.abs(s.x) + s.partHalf.x, `${label}: strip inside its sheet`).toBeLessThanOrEqual(s.sheetHalf.x);
      expect(Math.abs(s.z) + s.partHalf.z, `${label}: strip inside its sheet`).toBeLessThanOrEqual(s.sheetHalf.z);
      expect(s.turned, `${label}: strip turned with its sheet`).toBeCloseTo(1, 6);
    }
  };
  /** Every strip slid STRIP_PULL of its length out along its sheet's width, its end well past the sheet's edge. */
  const expectOut = (h: VisualHandle, label: string) => {
    for (const s of strips(h)) {
      expect(s.x, `${label}: strip pulled out`).toBeCloseTo(STRIP_PULL * 2 * s.partHalf.x, 3);
      expect(s.x + s.partHalf.x, `${label}: strip end past the sheet edge`).toBeGreaterThan(s.sheetHalf.x + 0.3);
      expect(s.proud, `${label}: strip stays at its row's height`).toBeLessThan(0.02);
    }
  };

  it('row strips: flush at rest, out with their token through forward and loss, back in on backward and sync', () => {
    for (const s of [0, 1, 6])
      probe(buildEmbedding, {}, ctx(), `strips step ${s}`, (h) => {
        if (s === 0) expectFlush(h, 'built');
        const f = run(h, 'forward', 1, s);
        expectFlush(h, `step ${s} forward start`);
        // At rest each ball sits on its strip's leading (right) end.
        for (let i = 0; i < B; i++) {
          const b = onSheet(h, 'token-lookups', i), st = onSheet(h, 'row-strips', i);
          expect(b.k).toBe(st.k);
          expect(Math.abs(b.z - st.z), 'ball on its row').toBeLessThan(1e-3);
          expect(b.x, 'ball on the leading end').toBeGreaterThan(st.x + st.partHalf.x - 0.3);
          expect(b.x).toBeLessThan(st.x + st.partHalf.x);
          expect(b.y - b.partHalf.y - (st.y + st.partHalf.y), 'ball resting on the strip').toBeCloseTo(0, 3);
        }
        // Early in forward the first strip is part-way out with its ball still riding its end.
        f.phaseT = 0.12;
        h.update?.(f);
        const s0 = onSheet(h, 'row-strips', 0), b0 = onSheet(h, 'token-lookups', 0);
        expect(s0.x).toBeGreaterThan(0.1);
        expect(s0.x).toBeLessThan(STRIP_PULL * 2 * s0.partHalf.x - 0.1);
        expect(b0.x, 'ball rides the strip end').toBeGreaterThan(s0.x + s0.partHalf.x - 0.3);
        expect(b0.x).toBeLessThan(s0.x + s0.partHalf.x);
        expect(b0.y - b0.partHalf.y - (s0.y + s0.partHalf.y), 'ball still on the strip').toBeCloseTo(0, 3);
        run(h, 'forward', 90, s, f);
        expectOut(h, `step ${s} forward end`);
        // The tokens themselves have risen off their strips, into the model.
        for (let i = 0; i < B; i++) expect(posAt(h, 'token-lookups', i).p.y - posAt(h, 'row-strips', i).p.y).toBeGreaterThan(1);
        run(h, 'loss', 60, s, f);
        expectOut(h, `step ${s} loss`);
        run(h, 'backward', 90, s, f);
        expectFlush(h, `step ${s} backward end`);
        run(h, 'sync', 60, s, f);
        expectFlush(h, `step ${s} sync`);
        return 0;
      });
  });

  it('only looked-up sheets carry a strip, one strip per row, and all of them come out', () => {
    const vocab = 1_000_000;
    const nS = sheetCount(vocab);
    for (let s = 0; s < 24; s++)
      probe(buildEmbedding, { vocabSize: vocab }, ctx(), `lookup sheets step ${s}`, (h) => {
        run(h, 'forward', 90, s);
        const st = strips(h);
        expect(new Set(st.map((x) => x.k)), `step ${s}: strips on the looked-up sheets`).toEqual(inBatch(s, nS));
        const rows = new Set(st.map((x) => `${x.k}:${Math.round(x.z / 0.2 + 0.5)}`));
        expect(rows.size, `step ${s}: one strip per row`).toBe(B);
        expectOut(h, `step ${s}`);
        return 0;
      });
  });

  it('backward: the sparse gradient lands on the looked-up rows first and strongest; sync puts them back quiet', () => {
    for (const tied of [false, true])
      probe(buildEmbedding, { tied }, ctx(), `row grad tied=${tied}`, (h) => {
        const rest = colors(h, 'row-strips'), sheetRest = colors(h, 'vocab-sheets');
        const k = strips(h).map((x) => x.k);
        // Quiet at rest: a shade off its sheet, never cream.
        rest.forEach((c, i) => {
          const sc = sheetRest[k[i]];
          expect(Math.abs(c.r - sc.r) + Math.abs(c.g - sc.g) + Math.abs(c.b - sc.b), 'rest strip close to its sheet').toBeLessThan(0.12);
        });
        const f = run(h, 'forward', 90);
        run(h, 'loss', 60, 0, f);
        // Lit cream while out.
        const cream = new Color(CLAY.cream);
        const dist = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b);
        colors(h, 'row-strips').forEach((c, i) => expect(dist(c, cream), `strip ${i} lit`).toBeLessThan(0.3 * dist(rest[i], cream)));
        // Part-way through backward the rows already carry more gradient than their sheets.
        f.phase = 'backward';
        for (let n = 0; n < 90; n++) {
          f.time += f.dt;
          f.phaseT = Math.min(0.7, n / 50);
          h.update?.(f);
        }
        const mid = colors(h, 'row-strips'), midSheets = colors(h, 'vocab-sheets');
        for (let i = 0; i < B; i++) expect(pull(mid[i], rest[i]), `row ${i} before sheet`).toBeGreaterThan(pull(midSheets[k[i]], sheetRest[k[i]]) + 0.1);
        run(h, 'backward', 120, 0, f);
        const end = colors(h, 'row-strips'), endSheets = colors(h, 'vocab-sheets');
        for (let i = 0; i < B; i++) {
          expect(pull(end[i], rest[i]), `row ${i} strongest`).toBeGreaterThan(0.7);
          expect(pull(end[i], rest[i])).toBeGreaterThan(pull(endSheets[k[i]], sheetRest[k[i]]) + 0.2);
        }
        run(h, 'sync', 120, 0, f);
        colors(h, 'row-strips').forEach((c, i) => expect(Math.abs(pull(c, rest[i])), `row ${i} consumed`).toBeLessThan(0.05));
        expectFlush(h, `sync tied=${tied}`);
        return 0;
      });
  });

  it('every table sheet is ruled into rows with faint rules that follow its tint; the LM head is not', () => {
    for (const vocabSize of [1024, 128000, 1_000_000])
      probe(buildEmbedding, { vocabSize }, ctx(), `ruling V=${vocabSize}`, (h) => {
        const nS = sheetCount(vocabSize);
        const rules = inst(h, 'vocab-rules');
        expect(rules.count).toBe(nS * (ROWS - 1));
        const sheetRest = colors(h, 'vocab-sheets');
        const perSheet = new Array<number>(nS).fill(0);
        for (let i = 0; i < rules.count; i++) {
          const r = onSheet(h, 'vocab-rules', i);
          perSheet[r.k]++;
          expect(r.proud, 'rule barely proud').toBeGreaterThan(0);
          expect(r.proud).toBeLessThan(0.02);
          expect(Math.abs(r.x) + r.partHalf.x, 'rule inside the sheet').toBeLessThanOrEqual(r.sheetHalf.x);
          expect(Math.abs(r.z), 'rule inside the sheet').toBeLessThan(r.sheetHalf.z - 0.2);
          expect(r.partHalf.z * 2, 'thin').toBeLessThan(0.04);
          // Low contrast: a little darker than the sheet, same hue family.
          const c = colorAt(h, 'vocab-rules', i), sc = sheetRest[r.k];
          const dl = sc.r + sc.g + sc.b - (c.r + c.g + c.b);
          expect(dl, 'rule darker than its sheet').toBeGreaterThan(0.02);
          expect(dl, 'rule faint').toBeLessThan(0.3);
        }
        expect(perSheet.every((n) => n === ROWS - 1)).toBe(true);
        // The rules on a looked-up sheet take its gradient tint with it (no orange sheet with periwinkle lines).
        const k = onSheet(h, 'row-strips', 0).k;
        const ruleRest = colorAt(h, 'vocab-rules', k * (ROWS - 1));
        const f = run(h, 'forward', 90);
        run(h, 'loss', 60, 0, f);
        run(h, 'backward', 120, 0, f);
        expect(pull(colorAt(h, 'vocab-rules', k * (ROWS - 1)), ruleRest)).toBeGreaterThan(0.1);
        let named = 0;
        h.object.traverse((o) => { if (/rules/.test(o.name)) named++; });
        expect(named, 'table only').toBe(1);
        return 0;
      });
  });

  it('reduced motion: strips hold out through forward and loss, in from backward on; tokens hold up then down', () => {
    motion.reduced = true;
    probe(buildEmbedding, {}, ctx(), 'strips reduced', (h) => {
      const f = frame();
      const pose = (phase: TrainingPhase, phaseT: number) => {
        f.phase = phase;
        f.phaseT = phaseT;
        for (let n = 0; n < 20; n++) {
          f.time += f.dt;
          h.update?.(f);
        }
        return { strips: Array.from(inst(h, 'row-strips').instanceMatrix.array), ballY: posAt(h, 'token-lookups', 0).p.y, stripY: posAt(h, 'row-strips', 0).p.y };
      };
      for (const phase of PHASES) {
        const a = pose(phase, 0.05), b = pose(phase, 0.95);
        b.strips.forEach((v, i) => expect(v, `${phase}: strips still within the phase`).toBeCloseTo(a.strips[i], 6));
        if (phase === 'forward' || phase === 'loss') {
          expectOut(h, `reduced ${phase}`);
          expect(b.ballY - b.stripY, `${phase}: token up`).toBeGreaterThan(1);
        } else {
          expectFlush(h, `reduced ${phase}`);
          expect(b.ballY - b.stripY, `${phase}: token back on its row`).toBeLessThan(0.2);
        }
      }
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

  it('YaRN sculpture: seen / out-of-range bands are thick filled sectors, not wires', () => {
    const N = 4;
    probe(yarn(8), {}, ctxFor('posenc', 'layer'), 'yarn bands', (h) => {
      const R = (i: number) => 0.3 + (0.38 * i) / (N - 1);
      for (let i = 0; i < N; i++) {
        const m = h.object.getObjectByName(`seen-arc-${i}`) as Mesh;
        const pos = m.geometry.getAttribute('position');
        let lo = Infinity, hi = 0;
        for (let k = 0; k < pos.count; k++) {
          const r = Math.hypot(pos.getX(k), pos.getY(k));
          lo = Math.min(lo, r);
          hi = Math.max(hi, r);
        }
        // At least twice the old wire (tube radius 0.03, so 0.06 across), inside the ring's tube.
        expect(hi - lo, `seen band ${i} width`).toBeGreaterThanOrEqual(0.12);
        expect(hi, `seen band ${i} inside the ring`).toBeLessThan(R(i) - 0.065 + 1e-3);
        expect(bandRadii(R(i))[1] - bandRadii(R(i))[0]).toBeGreaterThanOrEqual(0.12);
      }
      expect(h.object.getObjectByName(`ood-arc-${N - 1}`)).toBeTruthy();
      return 0;
    });
  });

  it('YaRN sculpture: a slow hand runs into the stop at the end of its teal band, recoils and dwells there', () => {
    const N = 4;
    const r = yarnTurns(N, 10000, 4096, 128);
    const arc = 2 * Math.PI * r[N - 1];
    const out = probe(yarn(8), {}, ctxFor('posenc', 'layer'), 'yarn stop', (h) => {
      const slow = r.filter((x) => x < 1).length;
      const stops = inst(h, 'seen-stops');
      // The stop sits just past the end of the teal band on the slowest ring (stops are in ring order).
      const stopAng = clock(h, 'seen-stops', stops.count - 1, 'ring-hubs', N - 1);
      const f = frame();
      // Fine steps so the short recoil is sampled.
      f.dt = 1 / 120;
      const angs: number[] = [];
      for (let k = 0; k < 2400; k++) {
        f.time += f.dt;
        h.update?.(f);
        angs.push(clock(h, 'rotary-balls', N - 1, 'ring-hubs'));
      }
      return { slow, n: stops.count, stopAng, angs };
    });
    expect(out.n).toBe(out.slow);
    expect(out.stopAng).toBeGreaterThan(arc);
    expect(out.stopAng).toBeLessThan(arc + 0.4);
    expect(Math.max(...out.angs)).toBeLessThanOrEqual(arc + 1e-3);
    // Each arrival: the hand runs up to the stop, bounces back a little, then rests on it.
    let arrivals = 0;
    for (let k = 1; k < out.angs.length - 120; k++) {
      if (!(out.angs[k] >= arc - 0.01 && out.angs[k - 1] < arc - 0.01)) continue;
      const after = out.angs.slice(k, k + 120);
      const dip = arc - Math.min(...after.slice(0, 30));
      expect(dip, `arrival ${arrivals} recoils`).toBeGreaterThan(0.04);
      expect(dip, `arrival ${arrivals} small bump`).toBeLessThan(0.2);
      expect(after.filter((a) => a > arc - 1e-3).length, `arrival ${arrivals} dwells`).toBeGreaterThan(40);
      arrivals++;
      k += 120;
    }
    expect(arrivals).toBeGreaterThan(0);
  });

  it('RoPE micro: every rotated ring shares one pink (speed is not a colour); YaRN keeps its ramp tint', () => {
    const pink = new Color(THEME.slot.posenc), idle = new Color('#cfc8bd');
    const near = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b) < 2e-3;
    for (const rotaryPct of [1, 0.5]) {
      const cs = probe(ropeMicro, { rotaryPct }, ctxFor('posenc', 'micro'), `rope micro colour ${rotaryPct}`, (h) => colors(h, 'unit-circles'));
      const active = Math.max(1, Math.round(6 * rotaryPct));
      cs.forEach((c, i) => expect(near(c, i < active ? pink : idle), `ring ${i}`).toBe(true));
    }
    const yc = probe(yarnMicro(32), {}, ctxFor('posenc', 'micro'), 'yarn micro colour', (h) => colors(h, 'unit-circles'));
    expect(yc.some((c) => !near(c, yc[0])), 'YaRN rings differ by ramp').toBe(true);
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

/* ───────────── NoPE ───────────── */

describe('NoPE: the causal mask alone, nothing added', () => {
  const L = 6;
  /** Residual of `c` off the rest → lit line (0 when it is only ever a mix of the two). */
  const offLine = (c: Color, rest: Color, lit: Color) => {
    const d = [lit.r - rest.r, lit.g - rest.g, lit.b - rest.b], v = [c.r - rest.r, c.g - rest.g, c.b - rest.b];
    const den = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const k = (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / den;
    return Math.hypot(v[0] - k * d[0], v[1] - k * d[1], v[2] - k * d[2]);
  };

  it('a lower-triangular field of flat, equal-height tiles under a row of identical tokens', () => {
    probe(buildNope, {}, ctxFor('posenc', 'layer'), 'nope field', (h) => {
      run(h, 'forward', 60);
      const n = inst(h, 'nope-mask-tiles').count;
      expect(n).toBe((L * (L + 1)) / 2);
      const t = Array.from({ length: n }, (_, k) => posAt(h, 'nope-mask-tiles', k));
      for (const x of t) expect(x.s.y).toBeCloseTo(t[0].s.y, 9);
      // Flat: much wider than tall.
      expect(t[0].s.y).toBeLessThan(0.4 * Math.min(t[0].s.x, t[0].s.z));
      expect(inst(h, 'nope-tokens').count).toBe(L);
      for (let i = 0; i < L; i++)
        for (let j = 0; j <= i; j++) {
          // Query i's strip sits behind token i; key j runs back from the token row.
          expect(t[nopeTile(i, j)].p.x).toBeCloseTo(posAt(h, 'nope-tokens', i).p.x, 6);
          if (j > 0) expect(t[nopeTile(i, j)].p.z).toBeLessThan(t[nopeTile(i, j - 1)].p.z);
        }
      return 0;
    });
  });

  it('the current query row lights every earlier key equally, steps along, and nothing tints on backward', () => {
    const out = probe(buildNope, {}, ctxFor('posenc', 'layer'), 'nope query', (h) => {
      const f = frame();
      const lit = new Set<number>();
      let rest: Color | null = null, bright: Color | null = null;
      const lum = (c: Color) => c.r + c.g + c.b;
      for (let k = 0; k < 400; k++) {
        f.time += f.dt;
        f.phase = 'forward';
        h.update?.(f);
        const cs = colors(h, 'nope-mask-tiles');
        for (let i = 0; i < L; i++) {
          const strip = Array.from({ length: i + 1 }, (_, j) => cs[nopeTile(i, j)]);
          // No decay: every key of a query's strip carries the same light.
          for (const c of strip) expect(c.equals(strip[0]), `query ${i} strip uniform`).toBe(true);
          if (!rest || lum(strip[0]) < lum(rest)) rest = strip[0].clone();
          if (!bright || lum(strip[0]) > lum(bright)) bright = strip[0].clone();
        }
        // The fully lit strip (the query at rest) and its row lifted.
        for (let i = 0; i < L; i++) if (bright && cs[nopeTile(i, 0)].equals(bright)) lit.add(i);
      }
      // Backward: still only ever a mix of rest and lit, never the backward phase colour.
      let worst = 0;
      for (let k = 0; k < 200; k++) {
        f.time += f.dt;
        f.phase = 'backward';
        f.phaseT = k / 199;
        h.update?.(f);
        for (const c of colors(h, 'nope-mask-tiles')) worst = Math.max(worst, offLine(c, rest!, bright!));
      }
      return { lit: lit.size, contrast: lum(bright!) - lum(rest!), worst };
    });
    expect(out.contrast, 'lit strip reads').toBeGreaterThan(0.15);
    expect(out.lit, 'query steps along').toBeGreaterThan(2);
    expect(out.worst, 'no backward tint').toBeLessThan(1e-4);
  });

  it('builds, animates and disposes at both qualities, layer and standalone', () => {
    for (const quality of ['high', 'low'] as const) {
      probe(buildNope, {}, ctxFor('posenc', 'layer', quality), `nope ${quality}`, () => 0);
      probe(buildNope, {}, { ...ctxFor('posenc', 'layer', quality), standalone: true }, `nope sa ${quality}`, () => 0);
    }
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

  it('sculpture: stacks past seqLen never lift and stay untinted on backward; used stacks take the gradient', () => {
    const P = 10, SEG = LEARNED_SEGMENTS, U = usedPositions(P, 8192, 65536);
    const out = probe(buildLearnedAbsolute, { maxPositions: 65536 }, ctxFor('posenc', 'layer'), 'learned short seq', (h) => {
      run(h, 'loss', 30);
      const rest = colors(h, 'pos-segments');
      const restY = Array.from({ length: P * SEG }, (_, i) => posAt(h, 'pos-segments', i).p.y);
      let liftedPast = false, maxBallX = -Infinity;
      const f = frame();
      for (let k = 0; k < 300; k++) {
        f.time += f.dt;
        h.update?.(f);
        for (let i = U * SEG; i < P * SEG; i++) if (posAt(h, 'pos-segments', i).p.y - restY[i] > 1e-4) liftedPast = true;
        maxBallX = Math.max(maxBallX, posAt(h, 'learned-ball', 0).p.x);
      }
      run(h, 'backward', 90, 0, f);
      return { lift: colors(h, 'pos-segments').map((c, i) => pull(c, rest[i])), liftedPast, maxBallX, lastUsedX: posAt(h, 'pos-segments', (U - 1) * SEG).p.x };
    });
    expect(out.liftedPast).toBe(false);
    expect(out.maxBallX).toBeLessThanOrEqual(out.lastUsedX + 1e-3);
    out.lift.forEach((d, i) => (i < U * SEG ? expect(d, `segment ${i} used`).toBeGreaterThan(0.05) : expect(Math.abs(d), `segment ${i} idle`).toBeLessThan(1e-6)));
  });

  it('sculpture: each position is a stack of coloured segments (a vector), the same on every build', () => {
    const P = 10;
    const read = (quality: 'high' | 'low') =>
      probe(buildLearnedAbsolute, { maxPositions: 65536 }, ctxFor('posenc', 'layer', quality), `learned stacks ${quality}`, (h) => {
        const n = inst(h, 'pos-segments').count;
        return { n, seg: Array.from({ length: n }, (_, i) => posAt(h, 'pos-segments', i)), cs: colors(h, 'pos-segments') };
      });
    for (const [quality, SEG] of [['high', LEARNED_SEGMENTS], ['low', 3]] as const) {
      const a = read(quality), b = read(quality);
      expect(a.n).toBe(P * SEG);
      expect(SEG).toBeGreaterThanOrEqual(3);
      expect(SEG).toBeLessThanOrEqual(4);
      for (let p = 0; p < P; p++) {
        const s = a.seg.slice(p * SEG, (p + 1) * SEG);
        // One column per position, segments stacked bottom-up without overlapping.
        for (let d = 1; d < SEG; d++) {
          expect(s[d].p.x).toBeCloseTo(s[0].p.x, 6);
          expect(s[d].p.y - s[d].s.y / 2, `position ${p} segment ${d} above ${d - 1}`).toBeGreaterThan(s[d - 1].p.y + s[d - 1].s.y / 2);
        }
        // A vector, not a scalar: its components differ in height and colour.
        expect(new Set(s.map((x) => x.s.y.toFixed(4))).size, `position ${p} heights`).toBeGreaterThan(1);
        expect(new Set(a.cs.slice(p * SEG, (p + 1) * SEG).map((c) => c.getHexString())).size, `position ${p} colours`).toBeGreaterThan(1);
      }
      // Deterministic per position.
      a.seg.forEach((x, i) => expect(x.s.y).toBe(b.seg[i].s.y));
      a.cs.forEach((c, i) => expect(c.equals(b.cs[i])).toBe(true));
    }
  });

  it('sculpture: on forward the current position tints the token (its row is added); cream outside forward', () => {
    const SEG = LEARNED_SEGMENTS;
    const cream = new Color(CLAY.cream);
    const dist = (a: Color, b: Color) => Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b);
    const out = probe(buildLearnedAbsolute, { maxPositions: 16384 }, ctxFor('posenc', 'layer'), 'learned token tint', (h) => {
      const f = frame();
      run(h, 'loss', 90, 0, f);
      const atLoss = dist(colorAt(h, 'learned-ball', 0), cream);
      const segs = colors(h, 'pos-segments');
      const P = segs.length / SEG;
      let best = 0, match = Infinity;
      for (let k = 0; k < 240; k++) {
        f.time += f.dt;
        f.phase = 'forward';
        h.update?.(f);
        const c = colorAt(h, 'learned-ball', 0);
        const d = dist(c, cream);
        if (d > best) {
          best = d;
          // Resting on a stack, the token wears that stack's tallest segment colour.
          const bx = posAt(h, 'learned-ball', 0).p.x;
          let p = 0;
          for (let q = 1; q < P; q++) if (Math.abs(posAt(h, 'pos-segments', q * SEG).p.x - bx) < Math.abs(posAt(h, 'pos-segments', p * SEG).p.x - bx)) p = q;
          let tall = 0;
          for (let s = 1; s < SEG; s++) if (posAt(h, 'pos-segments', p * SEG + s).s.y > posAt(h, 'pos-segments', p * SEG + tall).s.y) tall = s;
          match = dist(c, segs[p * SEG + tall]);
        }
      }
      run(h, 'backward', 90, 0, f);
      return { atLoss, best, match, atBack: dist(colorAt(h, 'learned-ball', 0), cream) };
    });
    expect(out.atLoss, 'cream at loss').toBeLessThan(0.02);
    expect(out.best, 'tinted on forward').toBeGreaterThan(0.15);
    expect(out.match, 'by its own stack').toBeLessThan(0.02);
    expect(out.atBack, 'cream on backward').toBeLessThan(0.02);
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

