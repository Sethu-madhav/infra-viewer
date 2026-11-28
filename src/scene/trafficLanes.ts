import type { AcceleratorSpec, FabricSpec, PipelineSchedule, SimulationResult, TrainingPhase, Vec3 } from '@/core/types';
import { THEME } from '@/visuals/theme';

export type LaneKind = 'tp' | 'cp' | 'pp' | 'dp' | 'ep';

export interface Lane {
  from: Vec3;
  to: Vec3;
  kind: LaneKind;
  height: number;
  /** Balls run both ways along the pipe (all-reduce, all-to-all, DualPipe): alternate balls travel back. */
  both: boolean;
  /** DualPipe: forward (gold) and backward (coral) micro-batches overlap on the same PP pipe. */
  dualpipe?: boolean;
}

export const KINDS: LaneKind[] = ['tp', 'cp', 'pp', 'dp', 'ep'];
/** Pipe and ball radius per lane kind: PP is the chunky pipe between stages, the rest thinner. */
export const PIPE_R: Record<LaneKind, number> = { tp: 0.07, cp: 0.08, pp: 0.17, dp: 0.08, ep: 0.1 };
export const BALL_R: Record<LaneKind, number> = { tp: 0.2, cp: 0.22, pp: 0.32, dp: 0.24, ep: 0.26 };
/** Ball colours (also the legend). DualPipe's backward stream is coral. */
export const BALL_COLOR: Record<LaneKind, string> = {
  tp: THEME.accent.cyan,
  cp: THEME.accent.teal,
  pp: THEME.accent.gold,
  dp: THEME.accent.cobalt,
  ep: THEME.accent.magenta,
};
export const DUALPIPE_BACK = THEME.accent.coral;

/** Lane caps per kind (at most 128 lanes in total, so the instanced balls stay cheap). */
const CAP: Record<LaneKind, number> = { tp: 16, cp: 16, pp: 32, dp: 40, ep: 24 };

export interface LaneInput {
  /** Port positions on top of each visible node (already on their stage platforms). */
  positions: Vec3[];
  cols: number;
  stageOf: number[];
  devicesPerNode: number;
  tp: number;
  cp: number;
  pp: number;
  dp: number;
  ep: number;
  virtualStages: number;
  schedule: PipelineSchedule;
  zeroStage: number;
  /** EP only moves tokens on MoE models (sim ep bytes > 0, or an MoE FFN without a sim). */
  hasEpTraffic: boolean;
}

/** Which lane kinds are active (and in which direction: −1 runs the balls backwards) per phase. */
export function laneActivity(lane: Pick<Lane, 'kind' | 'dualpipe'>, phase: TrainingPhase, zeroStage = 0): number {
  const fb = phase === 'forward' || phase === 'backward';
  switch (lane.kind) {
    case 'tp':
    case 'ep':
      return fb ? 1 : 0;
    case 'cp':
      return phase === 'forward' ? 1 : phase === 'backward' ? -1 : 0;
    case 'pp':
      if (lane.dualpipe) return fb ? 1 : 0;
      return phase === 'forward' ? 1 : phase === 'backward' ? -1 : 0;
    case 'dp':
      // ZeRO-1: one all-reduce at sync. ZeRO-2: grad reduce-scatter in backward + all-gather at
      // sync. ZeRO-3 / FSDP: per-layer weight all-gathers in forward and backward as well.
      if (phase === 'sync') return 1;
      if (zeroStage >= 3) return fb ? 1 : 0;
      if (zeroStage === 2) return phase === 'backward' ? 1 : 0;
      return 0;
  }
}

const off = (p: Vec3, dx: number, dy: number, dz: number): Vec3 => [p[0] + dx, p[1] + dy, p[2] + dz];

/**
 * Lanes between (and on) the visible nodes, each collective along its real topology:
 * - TP: a shuttle over each node when the group fits in a node, else low arcs chaining the
 *   nodes of one group inside a stage.
 * - CP: a ring through each stage's nodes (ring-attention KV exchange).
 * - PP: every stage boundary along a row (plus loop-backs from the last stage to the first when
 *   interleaved; DualPipe streams both ways at once).
 * - DP: a ring down the columns of each stage, never across stages (ZeRO decides when it runs).
 * - EP: fixed all-to-all chords inside each stage, MoE only.
 */
export function buildLanes(o: LaneInput): Lane[] {
  const { positions: P, cols, stageOf } = o;
  const n = P.length;
  const lanes: Lane[] = [];
  if (n === 0) return lanes;
  const byStage = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const s = stageOf[i] ?? 0;
    const list = byStage.get(s);
    if (list) list.push(i);
    else byStage.set(s, [i]);
  }
  const stageLists = [...byStage.values()];
  const push = (l: Lane) => {
    if (lanes.filter((x) => x.kind === l.kind).length < CAP[l.kind]) lanes.push(l);
  };

  if (o.tp > 1) {
    if (o.tp > o.devicesPerNode) {
      for (const list of stageLists) {
        const size = Math.min(list.length, Math.ceil(o.tp / Math.max(1, o.devicesPerNode)));
        for (let g = 0; g + 1 < list.length; g += size)
          for (let k = g; k + 1 < Math.min(list.length, g + size); k++) push({ from: P[list[k]], to: P[list[k + 1]], kind: 'tp', height: 0.7, both: true });
      }
    } else for (let i = 0; i < Math.min(16, n); i++) push({ from: off(P[i], -0.9, 0, 0), to: off(P[i], 0.9, 0, 0), kind: 'tp', height: 0.45, both: true });
  }

  if (o.cp > 1)
    for (const list of stageLists) {
      if (list.length === 1) {
        const p = P[list[0]];
        push({ from: off(p, -0.8, 0, -0.8), to: off(p, 0.8, 0, 0.8), kind: 'cp', height: 1.2, both: false });
        continue;
      }
      for (let k = 0; k < list.length; k++) {
        if (k + 1 === list.length && list.length < 3) break;
        push({ from: P[list[k]], to: P[list[(k + 1) % list.length]], kind: 'cp', height: 2.1, both: false });
      }
    }

  if (o.pp > 1) {
    const dualpipe = o.schedule === 'dualpipe';
    const interleaved = !dualpipe && (o.schedule === 'interleaved' || o.virtualStages > 1);
    for (let i = 0; i < n; i++) {
      const c = i % cols;
      const j = i + 1;
      if (c + 1 < cols && j < n && stageOf[j] !== stageOf[i]) push({ from: P[i], to: P[j], kind: 'pp', height: 1.4, both: dualpipe, ...(dualpipe ? { dualpipe } : {}) });
    }
    if (interleaved)
      for (let row = 0; row * cols < n; row++) {
        const first = row * cols;
        const last = Math.min(n - 1, first + cols - 1);
        if (last > first && stageOf[last] !== stageOf[first]) push({ from: P[last], to: P[first], kind: 'pp', height: 2.8, both: false });
      }
  }

  if (o.dp > 1)
    for (const list of stageLists) {
      // Down each column, then on to the stage's next column.
      const ring = [...list].sort((a, b) => (a % cols) - (b % cols) || a - b);
      if (ring.length === 1) {
        const p = P[ring[0]];
        push({ from: off(p, 0, 0, -1.0), to: off(p, 0, 0, 1.0), kind: 'dp', height: 1.6, both: true });
        continue;
      }
      for (let k = 0; k < ring.length; k++) {
        if (k + 1 === ring.length && ring.length < 3) break;
        push({ from: P[ring[k]], to: P[ring[(k + 1) % ring.length]], kind: 'dp', height: 4.8, both: true });
      }
    }

  if (o.ep > 1 && o.hasEpTraffic) {
    let seed = 1337;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const multi = stageLists.filter((l) => l.length > 1);
    for (let k = 0; k < Math.min(CAP.ep, n * 2) && multi.length; k++) {
      const list = multi[k % multi.length];
      const a = Math.floor(rnd() * list.length);
      let b = Math.floor(rnd() * list.length);
      if (b === a) b = (a + 1) % list.length;
      push({ from: P[list[a]], to: P[list[b]], kind: 'ep', height: 3.2, both: true });
    }
  }
  return lanes;
}

/** Legend badges for the lane kinds present, labelled for the schedule / ZeRO stage in use. */
/** Scale-up transport name per vendor (NVLink, Infinity Fabric, ICI). */
function scaleUpName(acc: AcceleratorSpec | null | undefined): string {
  if (!acc) return 'scale-up';
  return acc.vendor === 'Google' ? 'ICI' : acc.vendor === 'AMD' ? 'IF' : 'NVLink';
}

/** Scale-out transport name: DCN between TPU pods, else the fabric's family (IB / RoCE). */
function scaleOutName(acc: AcceleratorSpec | null | undefined, fabric: FabricSpec | null | undefined): string {
  if (acc?.vendor === 'Google') return 'DCN';
  if (fabric?.kind === 'infiniband') return 'IB';
  if (fabric?.kind === 'ethernet') return 'RoCE';
  return 'scale-out';
}

/**
 * One legend entry per lane kind on screen, named for the collective it carries and, given the
 * simulation's comm stats, the link it rides (`TP all-reduce · NVLink`, `DP all-reduce · IB`).
 */
export function laneLegend(
  lanes: Lane[],
  o: Pick<LaneInput, 'schedule' | 'virtualStages' | 'zeroStage'>,
  comm?: SimulationResult['comm'],
  acc?: AcceleratorSpec | null,
  fabric?: FabricSpec | null,
): { kind: LaneKind; label: string; color: string }[] {
  const present = new Set(lanes.map((l) => l.kind));
  const out: { kind: LaneKind; label: string; color: string }[] = [];
  const pp = o.schedule === 'dualpipe' ? 'DualPipe fwd ⇄ bwd' : o.schedule === 'interleaved' || o.virtualStages > 1 ? 'PP interleaved' : 'PP activations';
  const dp = o.zeroStage >= 3 ? 'DP ZeRO-3 gather / scatter' : o.zeroStage === 2 ? 'DP ZeRO-2 reduce-scatter' : 'DP all-reduce';
  const label: Record<LaneKind, string> = { tp: 'TP all-reduce', cp: 'CP ring KV', pp, dp, ep: 'EP all-to-all' };
  const transport = (k: LaneKind) => {
    const link = comm?.[k]?.link;
    return link === 'scale-up' ? ` · ${scaleUpName(acc)}` : link === 'scale-out' ? ` · ${scaleOutName(acc, fabric)}` : '';
  };
  for (const k of KINDS) if (present.has(k)) out.push({ kind: k, label: label[k] + transport(k), color: BALL_COLOR[k] });
  return out;
}
