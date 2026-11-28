import { describe, expect, it } from 'vitest';
import { Box3, Group, Matrix4, Mesh, PerspectiveCamera, Ray, Raycaster, TubeGeometry, Vector3, type InstancedMesh, type Object3D } from 'three';
import type { ArchConfig, Params, SlotId, Theme, Vec3, VisualBuildContext, VisualHandle } from '@/core/types';
import {
  BENCH_GLYPH_Y,
  BENCH_SLOTS,
  LAYER_ANCHORS as A,
  RUNTIME_BENCH as B,
  SLOTS,
  layerPlacement,
  posencDock,
  slotDef,
} from '@/core/slots';
import { registry } from '@/core/registry';
import { THEME } from '@/visuals/theme';
import { NORM_SPINE_X } from '@/visuals/lib/normSites';
import { SPINE_X, viewPose } from './views';
import { solidMeshes, surfacePoint } from './calloutAnchor';
import {
  BAYS,
  BENCH_X,
  LANE_Z,
  LAYER_FRAME as F,
  LAYER_EYE,
  LM_HEAD_PLINTH_Y,
  PLINTH,
  SERVICE_LANES,
  SPINE,
  bayInPath,
  bayOutPath,
  embedPaths,
  headPath,
  laneActivity,
  lanePath,
  layerLabelSpots,
  layerTagSpots,
  roundedPath,
  tagText,
} from './layerLayout';

type Factory = (params: Params, theme: Theme, ctx: VisualBuildContext) => VisualHandle;
const visuals = import.meta.glob<Record<string, unknown>>('../modules/**/*.visual.ts', { eager: true });
const factory = (path: string) => visuals[`../modules/${path}.visual.ts`].createVisual as Factory;

/** Glyph envelope every bench instrument promises (EXTENDING.md): y ∈ [−1.15, 2.35], |x|,|z| ≤ 1.35. */
const GLYPH = { below: 1.15, above: 2.35, half: 1.35 };
const POSENC_IDS = ['rope', 'yarn', 'nope', 'alibi', 'learned-absolute'];

function config(): ArchConfig {
  const slots = Object.fromEntries(SLOTS.map((s) => [s.id, { moduleId: s.defaultModuleId, params: s.id === 'hardware' ? { gpuCount: 256 } : {} }])) as ArchConfig['slots'];
  return {
    version: 1,
    name: 'test',
    model: { nLayers: 32, dModel: 4096, nHeads: 32, headDim: 128 },
    training: { seqLen: 8192, globalBatchSeqs: 512, microBatchSeqs: 1, totalTokens: 1e12 },
    slots,
  };
}

const box = (min: [number, number, number], max: [number, number, number]) => new Box3(new Vector3(...min), new Vector3(...max));
/** Strict overlap (touching faces is fine). */
const overlaps = (a: Box3, b: Box3, eps = 1e-3) =>
  a.min.x < b.max.x - eps && a.max.x > b.min.x + eps && a.min.y < b.max.y - eps && a.max.y > b.min.y + eps && a.min.z < b.max.z - eps && a.max.z > b.min.z + eps;

const fmt = (b: Box3) => `[${b.min.toArray().map((v) => v.toFixed(2))}]→[${b.max.toArray().map((v) => v.toFixed(2))}]`;

function dockBox(id: string): Box3 {
  const d = posencDock(id);
  const [x, y, z] = d.anchor;
  return box([x - d.halfW, y - d.below, z - d.halfD], [x + d.halfW, y + d.above, z + d.halfD]);
}

/** Per-mesh world boxes of a slot visual mounted at its layer anchor (so one AABB doesn't hide the gaps). */
function meshBoxes(path: string, slot: SlotId, params: Params = {}): Box3[] {
  const cfg = config();
  const h = factory(path)(params, THEME, { theme: THEME, view: 'layer', slot, config: cfg, sim: null, anchors: A, quality: 'high' });
  h.object.position.set(...slotDef(slot).layerAnchor);
  h.object.updateMatrixWorld(true);
  const out: Box3[] = [];
  const m = new Matrix4();
  h.object.traverse((o: Object3D) => {
    if (!(o as Mesh).isMesh || o.name === 'selection-halo' || !o.visible) return;
    const im = o as InstancedMesh;
    if (im.geometry instanceof TubeGeometry) {
      // Bent rods: boxes along the path, not one AABB over the whole bend.
      const { path, radius } = im.geometry.parameters;
      for (const pt of path.getSpacedPoints(96)) out.push(new Box3().setFromCenterAndSize(pt.applyMatrix4(im.matrixWorld), new Vector3().setScalar(radius * 2)));
      return;
    }
    if (!im.isInstancedMesh) {
      const b = new Box3().setFromObject(o, true);
      if (!b.isEmpty()) out.push(b);
      return;
    }
    // One box per instance: rings / balls at several heights must not merge into one slab.
    im.geometry.computeBoundingBox();
    for (let i = 0; i < im.count; i++) {
      im.getMatrixAt(i, m);
      m.premultiply(im.matrixWorld);
      const b = im.geometry.boundingBox!.clone().applyMatrix4(m);
      if (b.max.x - b.min.x > 1e-4) out.push(b); // zero-scaled (hidden) instances
    }
  });
  h.dispose();
  return out;
}

/** Frame parts as boxes (posts, boundary bars, divider). */
function frameBoxes(): Box3[] {
  const z0 = F.z - F.depth / 2, z1 = F.z + F.depth / 2;
  const top = F.topY + F.barH / 2;
  return [
    box([F.x0 - F.postW / 2, PLINTH.top, z0], [F.x0 + F.postW / 2, top, z1]),
    box([F.x1 - F.serviceW / 2, PLINTH.top, z0], [F.x1 + F.serviceW / 2, top, z1]),
    box([F.x0, F.bottomY - F.barH / 2, z0], [F.x1, F.bottomY + F.barH / 2, z1]),
    box([F.x0, F.topY - F.barH / 2, z0], [F.x1, F.topY + F.barH / 2, z1]),
    box([F.x0, F.dividerY - 0.07, F.z - 0.1], [F.x1, F.dividerY + 0.07, F.z + 0.1]),
  ];
}

describe('layer view: runtime bench', () => {
  it('replaces the dais tower: policy slots sit on the bench at their stations', () => {
    for (const s of BENCH_SLOTS) {
      expect(slotDef(s).layerAnchor).toEqual([B.stations[s], BENCH_GLYPH_Y, B.stationZ]);
      expect(layerPlacement(s, slotDef(s).defaultModuleId)).toEqual({ position: slotDef(s).layerAnchor, scale: 1 });
    }
  });

  it('glyph envelopes rest flush on their pads, fit inside them, and never touch each other', () => {
    // Base flush: glyph bottom (anchor − 1.15) is the pad top.
    expect(BENCH_GLYPH_Y - GLYPH.below).toBeCloseTo(B.topY + B.padH, 6);
    expect(GLYPH.half).toBeLessThanOrEqual(B.padR);
    const xs = BENCH_SLOTS.map((s) => B.stations[s]).sort((a, b) => a - b);
    for (let i = 1; i < xs.length; i++) expect(xs[i] - xs[i - 1]).toBeGreaterThan(2 * B.padR + 0.8);
    // Pads stay on the bench slab (x) and inside its depth (z).
    expect(xs[0] - B.padR).toBeGreaterThan(BENCH_X.x0);
    expect(xs[xs.length - 1] + B.padR).toBeLessThan(BENCH_X.x1);
    expect(B.stationZ - B.padR).toBeGreaterThan(B.z0);
    expect(B.stationZ + B.padR).toBeLessThan(B.z1);
  });

  it('is a low front terrace: below the plinth top, in front of the column, glyphs under the embedding', () => {
    expect(B.topY).toBeLessThan(PLINTH.top);
    expect(B.z0).toBeGreaterThanOrEqual(PLINTH.z1);
    // Low: the tallest glyph envelope tops out around the embedding plinth, far under the attention bay.
    expect(BENCH_GLYPH_Y + GLYPH.above).toBeLessThan(A.embeddingY + 1.5);
    expect(BENCH_GLYPH_Y + GLYPH.above).toBeLessThan(BAYS[0].floorY - 3);
  });

  it('does not occlude Embedding or Attention from the default camera', () => {
    const pose = viewPose('layer', config(), null);
    const eye = new Vector3(pose.pos[0], pose.pos[1] - 11, pose.pos[2]); // layer-local (VIEW_ORIGIN.layer y = 11)
    const glyphs = BENCH_SLOTS.map((s) => {
      const [x, y, z] = slotDef(s).layerAnchor;
      return box([x - GLYPH.half, y - GLYPH.below, z - GLYPH.half], [x + GLYPH.half, y + GLYPH.above, z + GLYPH.half]);
    });
    // Sample the embedding plinth's front face and the attention body front.
    const targets: Vector3[] = [];
    for (const x of [-2.2, 0, 2.2]) {
      targets.push(new Vector3(x, A.embeddingY - 0.6, 1.3), new Vector3(x, A.embeddingY + 0.2, 1.3));
      targets.push(new Vector3(x, A.attentionY - 1.5, 1.2), new Vector3(x, A.attentionY, 1.2));
    }
    for (const t of targets) {
      const dir = t.clone().sub(eye);
      const len = dir.length();
      dir.normalize();
      for (const g of glyphs) {
        const p = new Ray(eye, dir).intersectBox(g, new Vector3());
        expect(p === null || p.distanceTo(eye) > len, `bench glyph occludes ${t.toArray().map((v) => v.toFixed(1))}`).toBe(true);
      }
    }
  });
});

describe('layer view: positional-encoding docks', () => {
  it('docks per family, scaled down beside attention, full size under the frame for learned positions', () => {
    expect(posencDock('rope').kind).toBe('qk-wing');
    expect(posencDock('yarn').kind).toBe('qk-wing');
    expect(posencDock('nope').kind).toBe('qk-wing');
    expect(posencDock('alibi').kind).toBe('score-board');
    expect(posencDock('learned-absolute').kind).toBe('embedding');
    expect(posencDock('some-future-posenc').kind).toBe('qk-wing');
    for (const id of POSENC_IDS) {
      const d = posencDock(id);
      expect(layerPlacement('posenc', id)).toEqual({ position: d.anchor, scale: d.scale });
      // The visual rests on its cradle.
      expect(d.anchor[1] - d.below).toBeCloseTo(d.cradleTop, 6);
    }
    expect(slotDef('posenc').layerAnchor).toEqual(posencDock('rope').anchor);
  });

  it('learned-absolute sits between the embedding top and the layer frame bottom', () => {
    const b = dockBox('learned-absolute');
    expect(b.min.y).toBeGreaterThan(A.embeddingY + 0.4);
    expect(b.max.y).toBeLessThan(F.bottomY - F.barH / 2);
    expect(b.max.y).toBeLessThan(BAYS[0].forkY); // under the attention fork
  });

  it('never collides with attention, kernel, norm (incl. qkNorm), the tied rod, the frame or the lanes', () => {
    const others: [string, Box3[]][] = [];
    for (const a of ['gqa', 'mha', 'mqa', 'mla', 'swa']) others.push([`attention/${a}`, meshBoxes(`attention/${a}`, 'attention')]);
    for (const k of ['flash-attention', 'eager-attention']) others.push([`kernel/${k}`, meshBoxes(`kernel/${k}`, 'kernel')]);
    for (const placement of ['pre', 'post', 'sandwich'])
      for (const n of ['rmsnorm', 'layernorm', 'dyt']) others.push([`norm/${n} ${placement}`, meshBoxes(`norm/${n}`, 'norm', { placement, qkNorm: true })]);
    others.push(['embedding tied', meshBoxes('embedding/embedding', 'embedding', { tied: true })]);
    others.push(['frame', frameBoxes()]);
    for (const s of BENCH_SLOTS) {
      const pts = lanePath(s);
      const lb = new Box3();
      for (const p of pts.slice(-2)) lb.expandByPoint(new Vector3(...p));
      others.push([`lane ${s}`, [lb.expandByScalar(0.07)]]);
    }
    for (const id of POSENC_IDS) {
      const d = dockBox(id);
      for (const [name, boxes] of others) for (const b of boxes) expect(overlaps(d, b), `${id} dock vs ${name} ${fmt(b)} (dock ${fmt(d)})`).toBe(false);
    }
  });
});

describe('layer view: block anatomy', () => {
  it('norm sites ride the highway', () => {
    expect(NORM_SPINE_X).toBe(SPINE_X);
  });

  it('the frame encloses exactly one layer: embedding below, LM head above', () => {
    expect(A.embeddingY + 1).toBeLessThan(F.bottomY);
    for (const b of BAYS) {
      expect(b.forkY).toBeGreaterThan(F.bottomY + F.barH);
      expect(b.resY).toBeLessThan(F.topY - F.barH);
    }
    expect(BAYS[0].resY).toBeLessThan(F.dividerY);
    expect(BAYS[1].forkY).toBeGreaterThan(F.dividerY);
    expect(LM_HEAD_PLINTH_Y).toBeGreaterThan(F.topY + F.barH);
    // The highway spans the frame and reaches past both bars.
    expect(SPINE.bottomY).toBeLessThan(F.bottomY);
    expect(SPINE.topY).toBeGreaterThan(F.topY);
  });

  it('every skip branch is one connected U: highway → sub-block floor, sub-block top → ⊕', () => {
    for (const b of BAYS) {
      const inP = bayInPath(b), outP = bayOutPath(b);
      expect(inP[0][0]).toBe(SPINE_X);
      expect(inP[inP.length - 1][1]).toBeGreaterThan(b.floorY);
      expect(inP[inP.length - 1][1]).toBeLessThan(b.y);
      expect(outP[0][1]).toBeLessThan(b.y + A.blockHalfHeight);
      const end = outP[outP.length - 1];
      expect(Math.abs(end[0] - SPINE_X)).toBeLessThan(0.75);
      expect(end[1]).toBe(b.resY);
      // Continuous curves, no gaps.
      for (const p of [inP, outP]) {
        const c = roundedPath(p);
        expect(c.getPoint(0).distanceTo(new Vector3(...p[0]))).toBeLessThan(1e-6);
        expect(c.getPoint(1).distanceTo(new Vector3(...p[p.length - 1]))).toBeLessThan(1e-6);
      }
    }
  });

  it('embedding feeds the highway (through learned positions when docked there); the highway feeds the head', () => {
    for (const id of POSENC_IDS) {
      const paths = embedPaths(id);
      const first = paths[0][0], last = paths[paths.length - 1];
      expect(first[1]).toBeGreaterThan(A.embeddingY);
      expect(Math.abs(last[last.length - 1][0] - SPINE_X)).toBeLessThan(0.75);
    }
    const h = headPath();
    expect(h[0][0]).toBe(SPINE_X);
    expect(h[h.length - 1][1]).toBeGreaterThan(LM_HEAD_PLINTH_Y);
  });
});

describe('layer view: service lanes', () => {
  it('run from each bench station up the service post', () => {
    for (const s of BENCH_SLOTS) {
      const p = lanePath(s);
      expect(p[0][0]).toBe(B.stations[s]);
      const end = p[p.length - 1];
      expect(end[2]).toBe(LANE_Z);
      expect(end[1]).toBe(SERVICE_LANES[s].endY);
      expect(Math.abs(end[0] - F.x1)).toBeLessThan(F.serviceW / 2);
    }
  });

  it('pulse with the phases each policy acts in', () => {
    expect(laneActivity('precision', 'forward')).toBe(1);
    expect(laneActivity('precision', 'backward')).toBe(1);
    expect(laneActivity('precision', 'sync')).toBe(0);
    expect(laneActivity('recompute', 'forward')).toBe(0);
    expect(laneActivity('recompute', 'backward', 'recompute-full')).toBe(1);
    expect(laneActivity('recompute', 'backward', 'recompute-selective')).toBeGreaterThan(laneActivity('recompute', 'backward', 'recompute-none'));
    expect(laneActivity('optimizer', 'sync')).toBe(1);
    expect(laneActivity('optimizer', 'forward')).toBe(0);
    for (const ph of ['forward', 'backward', 'sync'] as const) expect(laneActivity('parallelism', ph)).toBeGreaterThan(0);
    expect(laneActivity('parallelism', 'loss')).toBe(0);
  });
});

/* ───────────────────────── Callout overlap (projected) ───────────────────────── */

interface Rect {
  name: string;
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

const SANS = 6.4; // ≈ px per char, 11.5px Geist
const SANS_V = 8.2; // ≈ px per char, 14px Geist semibold
const MONO = 6.7; // px per char, 11px Geist Mono

function labelWidth(slot: SlotId): number {
  const def = slotDef(slot);
  const names = registry.forSlot(slot).map((m) => m.meta.shortName);
  const longest = Math.max(...names.map((n) => n.length), 4);
  return Math.max(13 + 22 + def.label.length * SANS, longest * SANS_V) + 21 + 2;
}

function project(cam: PerspectiveCamera, p: Vec3, w: number, h: number) {
  const v = new Vector3(p[0], p[1] + 11, p[2]).project(cam);
  return { x: ((v.x + 1) / 2) * w, y: ((1 - v.y) / 2) * h };
}

function rects(posencId: string, w: number, h: number): Rect[] {
  const pose = viewPose('layer', config(), null);
  const cam = new PerspectiveCamera(40, w / h, 0.1, 1500);
  cam.position.set(...pose.pos);
  cam.lookAt(new Vector3(...pose.target));
  cam.updateMatrixWorld(true);
  const out: Rect[] = [];
  for (const l of layerLabelSpots(posencId)) {
    const { x, y } = project(cam, l.card, w, h);
    const lw = labelWidth(l.slot), lh = 48;
    const x0 = l.align === 'left' ? x : x - lw;
    out.push({ name: `label:${l.slot}`, x0, x1: x0 + lw, y0: y - lh / 2, y1: y + lh / 2 });
  }
  for (const t of layerTagSpots()) {
    const { x, y } = project(cam, t.position, w, h);
    const tw = tagText(t.kind, 128).length * MONO + 7 + 6 + 16 + 2, th = 22;
    const x0 = t.side === 'west' ? x - tw : t.side === 'east' ? x : x - tw / 2;
    out.push({ name: `tag:${t.kind}`, x0, x1: x0 + tw, y0: y - th / 2, y1: y + th / 2 });
  }
  return out;
}

describe('layer view: callouts', () => {
  const CASES = [
    { w: 1280, h: 760 },
    { w: 1600, h: 900 },
  ];

  for (const c of CASES) {
    for (const id of POSENC_IDS) {
      it(`labels and tags never overlap and stay on screen (${c.w}×${c.h}, ${id})`, () => {
        const rs = rects(id, c.w, c.h);
        for (let i = 0; i < rs.length; i++) {
          const a = rs[i];
          expect(a.x0, `${a.name} off left`).toBeGreaterThan(0);
          expect(a.x1, `${a.name} off right`).toBeLessThan(c.w);
          expect(a.y0, `${a.name} off top`).toBeGreaterThan(0);
          expect(a.y1, `${a.name} off bottom`).toBeLessThan(c.h);
          for (let j = i + 1; j < rs.length; j++) {
            const b = rs[j];
            const hit = a.x0 < b.x1 + 4 && a.x1 + 4 > b.x0 && a.y0 < b.y1 + 2 && a.y1 + 2 > b.y0;
            expect(hit, `${a.name} overlaps ${b.name}`).toBe(false);
          }
        }
      });
    }
  }

  it('the layer tag counts config.model.nLayers', () => {
    expect(tagText('layer', 61)).toBe('Transformer layer × 61');
  });
});

/* ───────────────────────── Callout pins (raycast onto the module) ───────────────────────── */

type Mounted = { slot: SlotId; object: Object3D; dispose: () => void };

function mountAll(choice: Partial<Record<SlotId, string>>, normParams: Params): Mounted[] {
  const cfg = config();
  return layerLabelSpots(choice.posenc ?? 'rope', normParams).map(({ slot }) => {
    const id = choice[slot] ?? slotDef(slot).defaultModuleId;
    const params = slot === 'norm' ? normParams : {};
    const h = factory(`${slot}/${id}`)(params, THEME, { theme: THEME, view: 'layer', slot, config: cfg, sim: null, anchors: A, quality: 'high' });
    const g = new Group();
    const p = layerPlacement(slot, id);
    g.position.set(...p.position);
    g.scale.setScalar(p.scale);
    g.add(h.object);
    g.updateMatrixWorld(true);
    return { slot, object: g, dispose: () => h.dispose() };
  });
}

const eye = new Vector3(...LAYER_EYE);
const sight = new Raycaster();

/** Every label's pin lands on its own module, on a face the default camera actually sees. */
function checkPins(choice: Partial<Record<SlotId, string>>, normParams: Params = {}) {
  const mounted = mountAll(choice, normParams);
  const problems: string[] = [];
  try {
    for (const spot of layerLabelSpots(choice.posenc ?? 'rope', normParams)) {
      const own = mounted.find((m) => m.slot === spot.slot)!;
      const tag = `${spot.slot}:${choice[spot.slot] ?? slotDef(spot.slot).defaultModuleId}`;
      const pin = surfacePoint(own.object, new Vector3(...spot.aim), eye, mounted.map((m) => m.object));
      if (!pin) {
        problems.push(`${tag} sight line misses its module`);
        continue;
      }
      const d = pin.distanceTo(eye);
      sight.set(eye, pin.clone().sub(eye).normalize());
      for (const other of mounted) {
        if (other === own) continue;
        const hit = sight.intersectObjects(solidMeshes(other.object), false)[0];
        if (hit && hit.distance < d - 0.05) problems.push(`${tag} pin hidden behind ${other.slot}`);
      }
    }
  } finally {
    for (const m of mounted) m.dispose();
  }
  if (problems.length) console.log(`PINS ${JSON.stringify(problems)}`);
  expect(problems).toEqual([]);
}

describe('layer view: callout pins', () => {
  const PIN_SLOTS: SlotId[] = ['embedding', 'posenc', 'attention', 'kernel', 'ffn', 'norm', ...BENCH_SLOTS];

  it('defaults', () => checkPins({}));

  for (const slot of PIN_SLOTS) {
    for (const m of registry.forSlot(slot)) {
      it(`${slot}/${m.meta.id}`, () => checkPins({ [slot]: m.meta.id }));
    }
  }

  for (const placement of ['pre', 'post', 'sandwich']) {
    for (const n of ['rmsnorm', 'layernorm', 'dyt']) {
      it(`norm/${n} ${placement}`, () => checkPins({ norm: n }, { placement }));
    }
  }
});
