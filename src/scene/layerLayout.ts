import { CurvePath, LineCurve3, QuadraticBezierCurve3, Vector3 } from 'three';
import type { SlotId, TrainingPhase, Vec3 } from '@/core/types';
import { BENCH_GLYPH_Y, BENCH_SLOTS, LAYER_ANCHORS as A, RUNTIME_BENCH as B, posencDock, type BenchSlot } from '@/core/slots';
import { FINAL_NORM_DROP } from '@/visuals/lib/normSites';
import { SPINE_X, VIEW_ORIGIN } from './views';

/**
 * Layer-view scaffold layout (layer-local coordinates), shared by `LayerExtras` and its tests.
 *
 * Reading order, bottom → top: the runtime bench (front terrace) and the bone plinth; the
 * Embedding bookend; the repeated Transformer layer inside a clay frame (Attention bay, ⊕, FFN
 * bay, ⊕) whose right post doubles as the runtime service riser; the final norm and the LM-head
 * bookend above the frame's top boundary bar.
 */

const bh = A.blockHalfHeight;

/** Bone plinth under the whole layer: top = layerBottomY, bottom = stage floor. */
export const PLINTH = { top: A.layerBottomY, bottom: -VIEW_ORIGIN.layer[1], x0: -8.6, x1: 8.6, z0: -5.0, z1: B.z0 } as const;
/** Pale deck under the hero column (stops short of the service post so the lanes run on bare plinth). */
export const HERO_DECK = { x0: -7.6, x1: 3.3, z0: -3.8, z1: 2.6, h: 0.3 } as const;
/** Runtime bench slab: x extent (z and top come from RUNTIME_BENCH). */
export const BENCH_X = { x0: -10.0, x1: 8.0 } as const;

/**
 * The 1× Transformer-layer frame: a standing clay frame behind the column (z = −2) with legs to
 * the plinth, a boundary bar under the attention fork and over the last ⊕ (the bookends sit
 * outside it), and a thin divider between the Attention bay and the FFN bay.
 */
export const LAYER_FRAME = {
  x0: SPINE_X - 1.3,
  x1: 4.0,
  z: -2.0,
  bottomY: -4.35,
  dividerY: 4.55,
  topY: 12.95,
  /** Post / bar cross-sections. */
  postW: 0.42,
  serviceW: 1.1,
  barH: 0.26,
  depth: 0.3,
} as const;

/** Residual highway: pink track from the embedding junction to the head crossover. */
export const SPINE = { bottomY: -6.3, topY: 13.35, w: 1.05, d: 0.6, junctionY: -6.85, junctionH: 1.1 } as const;

/** Final norm (pre / sandwich) and the LM-head plinth bottom (embedding.ts: layerTopY − 1.2 − 0.25). */
export const FINAL_NORM_Y = A.layerTopY - FINAL_NORM_DROP;
export const LM_HEAD_PLINTH_Y = A.layerTopY - 1.45;

/** One sub-block bay: Fork (on the highway) → Norm → Sub-block → ⊕ (back on the highway). */
export interface Bay {
  id: 'attention' | 'ffn';
  /** Sub-block anchor y, its floor (plinth bottom) and the ⊕ it merges into. */
  y: number;
  floorY: number;
  resY: number;
  /** Height where the skip branch leaves the highway (below the pre-norm collar). */
  forkY: number;
  /** Output riser start: hidden inside the sub-block's body so the pipe emerges from its top. */
  outStart: Vec3;
}

export const BAYS: readonly Bay[] = [
  { id: 'attention', y: A.attentionY, floorY: A.attentionY - bh, resY: A.residual1Y, forkY: A.attentionY - bh - 0.85, outStart: [0, A.attentionY - 0.7, -0.9] },
  { id: 'ffn', y: A.ffnY, floorY: A.ffnY - bh, resY: A.residual2Y, forkY: A.ffnY - bh - 0.75, outStart: [0, A.ffnY - 0.45, -0.6] },
];

/** ⊕ collar radius on the highway (the pipes end inside it). */
export const ADD_R = 0.72;
export const PIPE_R = 0.11;

/** Highway → (under the pre-norm collar) → up into the sub-block floor. */
export function bayInPath(b: Bay): Vec3[] {
  return [
    [SPINE_X, b.forkY, 0],
    [0, b.forkY, 0],
    [0, b.floorY + 0.15, 0],
  ];
}

/** Out of the sub-block top → over → into the ⊕ collar on the highway (a clean U back to the stream). */
export function bayOutPath(b: Bay): Vec3[] {
  const [x, y, z] = b.outStart;
  return [
    [x, y, z],
    [x, b.resY, z],
    [SPINE_X + 1.5, b.resY, z],
    [SPINE_X + 0.3, b.resY, 0],
  ];
}

/** Embedding output → (learned positions, when docked there) → highway junction under the frame. */
export function embedPaths(posencId: string): Vec3[][] {
  const start: Vec3 = [-1, A.embeddingY + 0.25, 0];
  const d = posencDock(posencId);
  if (d.kind === 'embedding') {
    const plinthY = d.cradleTop + 0.11;
    return [
      [start, [-1, d.cradleTop + 0.15, 0]],
      [
        [-d.halfW + 0.4, plinthY, 0],
        [SPINE_X + 0.4, plinthY, 0],
      ],
    ];
  }
  return [[start, [-1, SPINE.junctionY, 0], [SPINE_X + 0.4, SPINE.junctionY, 0]]];
}

/** Highway top → under the final-norm collar → up through it into the LM-head plinth. */
export function headPath(): Vec3[] {
  const y = SPINE.topY - 0.2;
  return [
    [SPINE_X, y, 0],
    [0, y, 0],
    [0, LM_HEAD_PLINTH_Y + 0.15, 0],
  ];
}

/* ───────────────────────── Runtime bench service lanes ───────────────────────── */

/** Heights of the tap stubs off the service post into the attention and FFN plinths. */
export const TAP_Y = { attention: A.attentionY - bh + 0.18, ffn: A.ffnY - bh + 0.3 } as const;
/** Lanes ride the front face of the frame's service post. */
export const LANE_Z = LAYER_FRAME.z + LAYER_FRAME.depth / 2 + 0.08;
export const LANE_R = 0.07;

export interface ServiceLane {
  slot: BenchSlot;
  /** Lane x on the service post and z of its bus run along the plinth front. */
  x: number;
  busZ: number;
  /** Where the lane ends on the post (a sub-block tap, or the layer's top boundary). */
  endY: number;
  /** What it governs (passive caption) and the phases that drive it. */
  governs: string;
  phases: readonly TrainingPhase[];
}

export const SERVICE_LANES: Record<BenchSlot, ServiceLane> = {
  precision: { slot: 'precision', x: LAYER_FRAME.x1 - 0.38, busZ: 3.0, endY: TAP_Y.ffn, governs: 'compute sub-blocks', phases: ['forward', 'backward'] },
  recompute: { slot: 'recompute', x: LAYER_FRAME.x1 - 0.13, busZ: 3.3, endY: TAP_Y.ffn, governs: 'attention & FFN activations', phases: ['backward'] },
  optimizer: { slot: 'optimizer', x: LAYER_FRAME.x1 + 0.12, busZ: 3.6, endY: LAYER_FRAME.topY - 0.25, governs: 'weight update', phases: ['sync'] },
  parallelism: { slot: 'parallelism', x: LAYER_FRAME.x1 + 0.37, busZ: 3.0, endY: LAYER_FRAME.topY - 0.25, governs: 'sharding & collectives', phases: ['forward', 'backward', 'sync'] },
};

/** Bench station → back up the step → bus along the plinth front → service post → up to its target. */
export function lanePath(slot: BenchSlot): Vec3[] {
  const l = SERVICE_LANES[slot];
  const sx = B.stations[slot];
  const lo = B.topY + LANE_R;
  const hi = PLINTH.top + LANE_R;
  return [
    [sx, lo, B.stationZ - B.padR - 0.05],
    [sx, lo, B.z0 + 0.3],
    [sx, hi, B.z0 - 0.3],
    [sx, hi, l.busZ],
    [l.x, hi, l.busZ],
    [l.x, hi, LANE_Z],
    [l.x, l.endY, LANE_Z],
  ];
}

/** Activity target (0..1) of a lane in a phase; recompute only runs hot when checkpointing is on. */
export function laneActivity(slot: BenchSlot, phase: TrainingPhase, recomputeModuleId = 'recompute-selective'): number {
  const l = SERVICE_LANES[slot];
  if (!l.phases.includes(phase)) return 0;
  if (slot === 'recompute') return recomputeModuleId === 'recompute-none' ? 0.25 : recomputeModuleId === 'recompute-full' ? 1 : 0.8;
  if (slot === 'parallelism' && phase !== 'sync') return 0.7;
  return 1;
}

/* ───────────────────────── Geometry helper ───────────────────────── */

/** Polyline with rounded (quadratic) corners, as an arc-length parameterised curve for tubes and beads. */
export function roundedPath(points: Vec3[], r = 0.4): CurvePath<Vector3> {
  const P = points.map((p) => new Vector3(p[0], p[1], p[2]));
  const path = new CurvePath<Vector3>();
  let cur = P[0].clone();
  for (let i = 1; i < P.length - 1; i++) {
    const a = P[i - 1], b = P[i], c = P[i + 1];
    const din = b.clone().sub(a), dout = c.clone().sub(b);
    const lin = din.length(), lout = dout.length();
    if (lin < 1e-6 || lout < 1e-6) continue;
    din.divideScalar(lin);
    dout.divideScalar(lout);
    if (din.dot(dout) > 0.9999) continue;
    const rr = Math.min(r, lin / 2, lout / 2);
    const p1 = b.clone().addScaledVector(din, -rr);
    const p2 = b.clone().addScaledVector(dout, rr);
    if (cur.distanceTo(p1) > 1e-5) path.add(new LineCurve3(cur, p1));
    path.add(new QuadraticBezierCurve3(p1, b.clone(), p2));
    cur = p2;
  }
  path.add(new LineCurve3(cur, P[P.length - 1].clone()));
  return path;
}

/* ───────────────────────── Callouts ───────────────────────── */

export interface LabelSpot {
  slot: SlotId;
  position: Vec3;
  align: 'left' | 'right';
}

export type TagKind = 'residual' | 'add' | 'layer' | 'input' | 'output' | 'bench';
export interface TagSpot {
  kind: TagKind;
  position: Vec3;
  /** Which side of the anchor the tag hangs on. */
  side: 'west' | 'east' | 'center';
}

/** Left-hand column for the highway callouts (cards hang to the left of it). */
const LEFT_X = SPINE_X - 0.75;
const RIGHT_X = 3.05;

/**
 * Slot callouts: structure on the open right side of the column (posenc follows its dock), norm on
 * the highway side, and the four runtime instruments around their bench stations (outer two
 * beside their glyph, inner two hanging off the bench front, clear of the centred bench tag).
 */
export function layerLabelSpots(posencId: string): LabelSpot[] {
  const d = posencDock(posencId);
  const [ax, ay, az] = d.anchor;
  const posenc: Vec3 =
    d.kind === 'embedding' ? [RIGHT_X - 0.1, ay + 1.55, 0.6] : [ax + d.halfW + 0.15, ay + (d.kind === 'qk-wing' ? -0.45 : -1.2), az];
  const st = B.stations;
  const benchFront = B.z1 + 0.1;
  return [
    { slot: 'embedding', position: [RIGHT_X - 0.1, A.embeddingY + 0.25, 1.2], align: 'left' },
    { slot: 'posenc', position: posenc, align: 'left' },
    { slot: 'attention', position: [RIGHT_X, A.attentionY + 1.6, 1.2], align: 'left' },
    { slot: 'kernel', position: [2.3, A.attentionY + 3.85, -3.85], align: 'left' },
    { slot: 'ffn', position: [RIGHT_X - 0.4, A.ffnY + 0.2, 1.2], align: 'left' },
    { slot: 'norm', position: [LEFT_X, A.residual1Y + 0.6, 0], align: 'right' },
    { slot: 'precision', position: [st.precision - B.padR - 0.2, BENCH_GLYPH_Y + 0.5, B.stationZ], align: 'right' },
    { slot: 'parallelism', position: [st.parallelism + B.padR + 0.2, BENCH_GLYPH_Y + 0.85, B.stationZ], align: 'left' },
    { slot: 'recompute', position: [st.recompute - 0.9, B.topY - 0.6, benchFront], align: 'right' },
    { slot: 'optimizer', position: [st.optimizer + 0.9, B.topY - 0.6, benchFront], align: 'left' },
  ];
}

/** Passive scaffold tags (not clickable): highway, ⊕, the repeated-layer frame, the bookends and the bench. */
export function layerTagSpots(): TagSpot[] {
  const st = B.stations;
  return [
    { kind: 'residual', position: [LEFT_X, A.attentionY - 0.9, 0], side: 'west' },
    { kind: 'add', position: [LEFT_X, A.residual2Y, 0], side: 'west' },
    { kind: 'layer', position: [LAYER_FRAME.x1 + LAYER_FRAME.serviceW / 2 + 0.25, LAYER_FRAME.topY + 0.1, LAYER_FRAME.z], side: 'east' },
    { kind: 'input', position: [-2.95, A.embeddingY + 0.2, 1.2], side: 'west' },
    { kind: 'output', position: [-2.6, LM_HEAD_PLINTH_Y + 0.75, 0.4], side: 'west' },
    { kind: 'bench', position: [(st.recompute + st.optimizer) / 2, B.topY + 0.02, B.z1 + 0.1], side: 'center' },
  ];
}

export function tagText(kind: TagKind, nLayers: number): string {
  switch (kind) {
    case 'residual':
      return 'Residual stream';
    case 'add':
      return '⊕ Residual add';
    case 'layer':
      return `Transformer layer × ${nLayers}`;
    case 'input':
      return 'Input · token embedding';
    case 'output':
      return 'Output · LM head';
    case 'bench':
      return 'Training runtime';
  }
}

export { BENCH_SLOTS };
