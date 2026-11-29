import { Color } from 'three';
import type { SimulationResult, Theme, TrainingPhase, VisualBuildContext } from '@/core/types';
import { NODE_POWER_OVERHEAD, PUE } from '@/engine/constants';
import type { ClusterLayout } from '@/core/layout';
import { CLAY } from '../theme';
import { coolingOf, formOf, hwVariant, nodeRecipe, type Cooling, type HwVariant, type NodeForm, type RecipeSpec } from './nodeRecipes';

export type { Cooling, HwVariant, NodeForm } from './nodeRecipes';

export interface FamilyStyle {
  variant: HwVariant;
  form: NodeForm;
  /** Air (fin-stack towers) or liquid (cold plates on manifold rails). */
  coolingClass: Cooling;
  /** Tray / rack-frame clay the GPUs sit in (dark, so the candy dies read against the bone stage). */
  chassis: string;
  /** Scale-up accent: NVSwitch chips, rack switch trays, Infinity Fabric links, ICI bridges and torus. */
  trim: string;
  /** GPU die colour: the generation's identity colour. */
  blade: string;
  /** Secondary accent: cooling loops and supply headers. */
  glow: string;
  /** Die-to-die seam (Blackwell NV-HBI) and HBM cap tiles. */
  seam: string;
  cap: string;
  /** Grace / Vera CPU tiles on rack compute trays. */
  cpu: string;
  /** Pale fin-stack heatsink plates (air-cooled parts), faintly tinted with the die colour. */
  fin: string;
  /** Cold plates (liquid-cooled parts): pale metal tinted with the coolant colour. */
  plate: string;
  cooling: boolean;
}

/** HBM stacks are unpainted grey clay on every family (as on the H100 package mock). */
export const HBM_CLAY = '#c9cdd6';
/** Dark recessed pad left where a device slot is unpopulated. */
export const EMPTY_SOCKET = '#151a33';
/** NVLink copper cable cartridges (the Oberon rack spine of GB300 and Vera Rubin NVL72). */
export const COPPER = '#c98a5a';
/** On-board ConnectX-8 SuperNIC cages (HGX B300). */
export const NIC_CAGE = '#7d8597';
const FIN_CLAY = '#e6e8ee';
const PLATE_CLAY = '#b4bcc9';
const tint = (base: string, toward: string, k: number) => '#' + new Color(base).lerp(new Color(toward), k).getHexString();

const NVIDIA_TRAY = CLAY.navy;
const NVIDIA_TRAY_DEEP = '#232a52';
const AMD_TRAY = '#4a2c2a';
const TPU_TRAY = '#1d4a3c';

/**
 * Clay identity per accelerator. The node form (HGX tray, NVL72 rack, OAM tray, TPU tray) separates
 * vendors and scale-up domains, the cooling class (pale fin-stack towers ∝ TDP vs flat cold plates on
 * manifold rails) separates siblings, and the die colour and the node recipe (see nodeRecipes) separate
 * every part: H100 emerald, H800 sage-lime with thinner NVLink traces, H200 deep emerald with taller
 * HBM3e, B200 cobalt twin reticles, B300 periwinkle twin reticles on liquid with on-board NICs,
 * GB300 / Rubin racks, MI300X coral / MI325X crimson / MI355X amber chiplets, TPU v5p teal / v6e cyan /
 * v7 ultraviolet.
 */
export function familyStyle(
  spec: Pick<RecipeSpec, 'family' | 'devicesPerNode'> & Partial<RecipeSpec>,
  theme: Theme,
): FamilyStyle {
  const variant = hwVariant(spec);
  const a = theme.accent;
  const base = { variant, form: formOf(variant), coolingClass: coolingOf(variant), fin: FIN_CLAY, plate: PLATE_CLAY, chassis: NVIDIA_TRAY, trim: a.gold, blade: a.emerald, glow: a.ice, seam: a.ice, cap: a.ice, cpu: CLAY.cream, cooling: false };
  const blackwellRack = spec.family === 'blackwell';
  const s = pick(variant, spec, theme, base, blackwellRack);
  return { ...s, fin: tint(FIN_CLAY, s.blade, 0.16), plate: tint(PLATE_CLAY, s.glow, 0.3) };
}

function pick(
  variant: HwVariant,
  spec: Pick<RecipeSpec, 'family'>,
  theme: Theme,
  base: FamilyStyle,
  blackwellRack: boolean,
): FamilyStyle {
  const a = theme.accent;
  switch (variant) {
    case 'h100':
      return base;
    case 'h800':
      return { ...base, blade: '#84b84c' };
    case 'h200':
      return { ...base, blade: '#3fa46a' };
    case 'b200':
      return { ...base, trim: a.ice, blade: a.cobalt };
    case 'b300':
      return spec.family === 'rubin'
        ? { ...base, chassis: NVIDIA_TRAY_DEEP, trim: a.amber, blade: a.gold, glow: a.cyan, seam: a.ice, cooling: true }
        : { ...base, chassis: NVIDIA_TRAY_DEEP, trim: a.cyan, blade: a.violet, glow: a.cyan, seam: a.cyan, cooling: true };
    case 'gb300':
      return blackwellRack
        ? { ...base, trim: a.ice, blade: a.cobalt, glow: a.ice, seam: a.ice, cooling: true }
        : { ...base, chassis: NVIDIA_TRAY_DEEP, trim: a.cyan, blade: a.violet, glow: a.cyan, seam: a.cyan, cooling: true };
    case 'rubin':
      return { ...base, chassis: NVIDIA_TRAY_DEEP, trim: a.amber, blade: a.gold, glow: a.cyan, seam: a.ice, cap: a.ice, cpu: '#e9dcae', cooling: true };
    case 'mi300x':
      return { ...base, chassis: AMD_TRAY, trim: a.rose, blade: a.coral, glow: CLAY.cream, seam: CLAY.cream, cap: CLAY.cream };
    case 'mi325x':
      return { ...base, chassis: AMD_TRAY, trim: a.rose, blade: '#e04868', glow: CLAY.cream, seam: CLAY.cream, cap: CLAY.cream };
    case 'mi355x':
      return { ...base, chassis: AMD_TRAY, trim: a.gold, blade: a.amber, glow: a.cyan, seam: CLAY.cream, cap: CLAY.cream, cooling: true };
    case 'v5p':
      return { ...base, chassis: TPU_TRAY, trim: a.ice, blade: a.teal, glow: a.ice, cooling: true };
    case 'v6e':
      return { ...base, chassis: TPU_TRAY, trim: a.ice, blade: a.cyan, glow: a.ice, cooling: false };
    case 'v7':
      return { ...base, chassis: TPU_TRAY, trim: a.ice, blade: a.ultraviolet, glow: a.cyan, cooling: true };
  }
}

const topCache = new Map<string, number>();

/**
 * Height of the top of a node above its base in the cluster view (fabric leaf ports and traffic
 * pipes attach here): the measured top of the node recipe the cluster builder draws, so the pads
 * land flush on every accelerator. Add `clusterStages().nodeLift` for the node's pipeline-stage platform.
 */
export function nodeTopFor(spec: (Pick<RecipeSpec, 'family' | 'devicesPerNode'> & Partial<RecipeSpec>) | null | undefined): number {
  if (!spec) return 1.6;
  const key = `${spec.id ?? ''}|${spec.family}|${spec.devicesPerNode}|${spec.hbmGB ?? ''}|${spec.scaleUpBandwidthGBs ?? ''}|${spec.tdpWatts ?? ''}`;
  let top = topCache.get(key);
  if (top === undefined) {
    top = nodeRecipe(spec).top;
    topCache.set(key, top);
  }
  return top;
}

/* ───────────────────────── Pipeline stages in the cluster diorama ───────────────────────── */

/** Pipeline-stage colours, shared by the cluster platforms, the stack tower and their labels. */
export function stagePalette(theme: Theme): string[] {
  const a = theme.accent;
  return [a.violet, a.cyan, a.magenta, a.gold, a.emerald, a.rose, a.cobalt, a.amber];
}

/** Platform heights: every stage stands one step higher than the one before it. */
export const STAGE_BASE = 0.35;
export const STAGE_STEP = 0.4;

export interface StagePlatform {
  stage: number;
  /** Footprint on the XZ plane and the platform's top (its base is the ground plinth at y = 0). */
  x0: number;
  x1: number;
  z0: number;
  z1: number;
  top: number;
}

export interface ClusterStages {
  /** Stages drawn (pp, capped by the visible columns: one column holds at least one stage). */
  count: number;
  /** Stage of each visible node, and the y its base sits at (the top of its platform). */
  nodeStage: number[];
  nodeLift: number[];
  platforms: StagePlatform[];
}

/**
 * Splits the visible node grid into pipeline stages by column (TP inside a node, PP up the steps
 * from left to right, DP down the rows), one stepped platform per stage. The cluster, fabric and
 * traffic visuals all call this with the same layout and pp, so ports and pipes meet the nodes.
 */
export function clusterStages(layout: Pick<ClusterLayout, 'cols' | 'rows' | 'spacing' | 'nodePositions'>, pp: number): ClusterStages {
  const cols = Math.max(1, layout.cols);
  const rows = Math.max(1, layout.rows);
  const sp = layout.spacing;
  const p = Number.isFinite(pp) ? Math.max(1, Math.round(pp)) : 1;
  const count = Math.min(p, cols);
  const stageOfCol = (c: number) => (count > 1 ? Math.min(count - 1, Math.floor((c * count) / cols)) : 0);
  const top = (s: number) => STAGE_BASE + s * STAGE_STEP;
  const colX = (c: number) => (c - (cols - 1) / 2) * sp;
  const gap = 0.2;
  const zHalf = ((rows - 1) * sp) / 2 + sp / 2 - gap * 2;
  const platforms: StagePlatform[] = [];
  for (let s = 0; s < count; s++) {
    let c0 = -1;
    let c1 = -1;
    for (let c = 0; c < cols; c++)
      if (stageOfCol(c) === s) {
        if (c0 < 0) c0 = c;
        c1 = c;
      }
    if (c0 < 0) continue;
    platforms.push({ stage: s, x0: colX(c0) - sp / 2 + gap, x1: colX(c1) + sp / 2 - gap, z0: -zHalf, z1: zHalf, top: top(s) });
  }
  const nodeStage = layout.nodePositions.map((_, i) => stageOfCol(i % cols));
  return { count, nodeStage, nodeLift: nodeStage.map(top), platforms };
}

/** Pipeline-parallel degree a cluster-view builder should stage the nodes by. */
export function clusterPP(ctx: Pick<VisualBuildContext, 'sim' | 'config'>): number {
  const p = ctx.sim?.context.parallel?.pp ?? ctx.config?.slots?.parallelism?.params?.pp;
  return typeof p === 'number' && Number.isFinite(p) && p >= 1 ? Math.round(p) : 1;
}

/* ───────────────────────── Simulation drive for the cluster-view visuals ───────────────────────── */

/** One value per training phase. */
export type PhaseLoad = Record<TrainingPhase, number>;
export type CommKind = 'tp' | 'cp' | 'pp' | 'dp' | 'ep';
export type CommLink = 'scale-up' | 'scale-out';
export const COMM_KINDS: readonly CommKind[] = ['tp', 'cp', 'pp', 'dp', 'ep'];

const clamp01 = (x: number) => (Number.isFinite(x) ? Math.min(1, Math.max(0, x)) : 0);
const fin = (x: unknown) => (typeof x === 'number' && Number.isFinite(x) ? x : 0);
const zeroLoad = (): PhaseLoad => ({ forward: 0, loss: 0, backward: 0, sync: 0 });

/**
 * Seconds a collective spends on the wire in each phase of the step (null without a full sim).
 * TP / CP / EP / PP run per layer or per micro-batch inside forward and backward, so their wire
 * time is spread over those two phases in proportion to their length. DP: the overlapped part
 * (timeS − exposedS) hides behind backward (DDP buckets, ZeRO-1/2 grad reduce-scatter) or, under
 * ZeRO-3, behind forward and backward (per-layer weight all-gathers); the exposed part is the sync
 * phase (simulate.ts folds exposed DP comm + the optimizer step into `timing.phases.sync`).
 */
export function commPhaseSeconds(sim: SimulationResult | null | undefined, kind: CommKind): PhaseLoad | null {
  const c = sim?.comm?.[kind];
  const ph = sim?.timing?.phases;
  if (!c || !ph) return null;
  const F = Math.max(0, fin(ph.forward));
  const B = Math.max(0, fin(ph.backward));
  const fb = F + B;
  const t = Math.max(0, fin(c.timeS));
  const out = zeroLoad();
  if (t <= 0) return out;
  if (kind === 'dp') {
    const exposed = Math.min(t, Math.max(0, fin(c.exposedS)));
    const over = t - exposed;
    if ((sim?.context?.parallel?.zeroStage ?? 0) >= 3 && fb > 0) {
      out.forward = (over * F) / fb;
      out.backward = (over * B) / fb;
    } else out.backward = over;
    out.sync = exposed;
  } else if (fb > 0) {
    out.forward = (t * F) / fb;
    out.backward = (t * B) / fb;
  }
  return out;
}

export interface CommDrive {
  /** Share (0..1) of each phase a collective keeps its link busy. */
  busy: Record<CommKind, PhaseLoad>;
  /** Achieved GB/s per GPU while it runs (bytesPerStep / timeS; 0 when it does not run). */
  gbs: Record<CommKind, number>;
  link: Record<CommKind, CommLink | 'none'>;
}

/** Per-collective, per-phase busy shares and achieved bandwidth from `sim.comm` (null without a full sim). */
export function commDrive(sim: SimulationResult | null | undefined): CommDrive | null {
  const ph = sim?.timing?.phases;
  if (!sim?.comm || !ph) return null;
  const busy = {} as Record<CommKind, PhaseLoad>;
  const gbs = {} as Record<CommKind, number>;
  const link = {} as Record<CommKind, CommLink | 'none'>;
  for (const k of COMM_KINDS) {
    const sec = commPhaseSeconds(sim, k) ?? zeroLoad();
    const b = zeroLoad();
    for (const p of ['forward', 'loss', 'backward', 'sync'] as const) {
      const d = fin(ph[p]);
      b[p] = d > 1e-15 ? clamp01(sec[p] / d) : 0;
    }
    busy[k] = b;
    const c = sim.comm[k];
    gbs[k] = c && fin(c.timeS) > 0 ? fin(c.bytesPerStep) / fin(c.timeS) / 1e9 : 0;
    link[k] = c?.link ?? 'none';
  }
  return { busy, gbs, link };
}

/** How busy one link class (NVLink / IF / ICI vs the scale-out fabric or DCN) is in each phase: Σ busy of the collectives on it. */
export function linkPhaseLoad(d: CommDrive, link: CommLink): PhaseLoad {
  const out = zeroLoad();
  for (const k of COMM_KINDS) {
    if (d.link[k] !== link) continue;
    for (const p of ['forward', 'loss', 'backward', 'sync'] as const) out[p] += d.busy[k][p];
  }
  for (const p of ['forward', 'loss', 'backward', 'sync'] as const) out[p] = clamp01(out[p]);
  return out;
}

export interface DeviceDrive {
  /** Share of forward / loss / backward the tensor cores are busy: HFU × step ÷ (F + loss + B). */
  dutyCompute: number;
  /** Share of the sync phase spent in the (memory-bound) optimizer step; the rest waits on DP comm. */
  dutySync: number;
  /** HBM held all step (weights, grads, optimizer, master copy, workspace) ÷ capacity. */
  memStatic: number;
  /** Peak activations ÷ capacity: stored through forward, freed through backward. */
  memAct: number;
  oom: boolean;
  /** Average electrical draw per device (W), from sim.run.powerMW without node overhead and PUE. */
  watts: number;
  /** Scale-up (NVLink / IF / ICI) busy share per phase. */
  scaleUp: PhaseLoad;
  /** True when every number came from a full simulation (false: library fallback). */
  fromSim: boolean;
}

/**
 * Everything the accelerator sculpture needs from the simulation, with a representative fallback
 * when `sim` is null or partial (module library, first frame): ~50% busy dies, HBM ~45% + 30%
 * activations, 80% TDP, scale-up busy while forward / backward run.
 */
export function deviceDrive(sim: SimulationResult | null | undefined, tdpWatts: number, tp = 1): DeviceDrive {
  const ph = sim?.timing?.phases;
  const mem = sim?.memory;
  const thr = sim?.throughput;
  const d = commDrive(sim);
  const full = !!(ph && mem && thr && d && fin(mem.capacity) > 0);
  if (!full) {
    const su = tp > 1 ? 0.55 : 0.2;
    return {
      dutyCompute: 0.5,
      dutySync: 0.3,
      memStatic: 0.45,
      memAct: 0.3,
      oom: false,
      watts: tdpWatts * 0.8,
      scaleUp: { forward: su, loss: su * 0.3, backward: su, sync: 0.25 },
      fromSim: false,
    };
  }
  const work = fin(ph.forward) + fin(ph.loss) + fin(ph.backward);
  const step = fin(sim.timing.stepTimeS);
  const cap = fin(mem.capacity);
  const act = Math.max(0, fin(mem.activations));
  const N = Math.max(1, fin(sim.context?.cluster?.gpuCount) || 1);
  const watts = fin(sim.run?.powerMW) > 0 ? (fin(sim.run.powerMW) * 1e6) / (N * NODE_POWER_OVERHEAD * PUE) : tdpWatts * 0.8;
  return {
    dutyCompute: work > 0 ? Math.min(1, Math.max(0.03, (fin(thr.hfu) * step) / work)) : 0.5,
    dutySync: fin(ph.sync) > 0 ? clamp01(fin(sim.timing.optimizerS) / fin(ph.sync)) : 0,
    memStatic: Math.max(0, fin(mem.total) - act) / cap,
    memAct: act / cap,
    oom: !!mem.oom,
    watts,
    scaleUp: linkPhaseLoad(d!, 'scale-up'),
    fromSim: true,
  };
}

/**
 * HBM fill level (used ÷ capacity) at a point of the step: the static share all step, plus
 * activations stored layer by layer through forward (peak at the loss) and freed through backward.
 */
export function hbmFillAt(dr: Pick<DeviceDrive, 'memStatic' | 'memAct'>, phase: TrainingPhase, phaseT: number): number {
  const t = clamp01(phaseT);
  const a = phase === 'forward' ? t : phase === 'loss' ? 1 : phase === 'backward' ? 1 - t : 0;
  return dr.memStatic + dr.memAct * a;
}

/**
 * Coarse digest of the simulation numbers the cluster visuals bake in at build time (HBM fill,
 * utilisation, power, link loads), quantised so a slider drag does not rebuild every frame. Meant
 * for the cluster view's rebuild key (ArchScene `clusterKey`).
 */
export function clusterSimKey(sim: SimulationResult | null | undefined): string {
  if (!sim?.memory || !sim.comm || !sim.timing) return 'nosim';
  const q = (x: number, n = 20) => Math.round(clamp01(x) * n);
  const d = commDrive(sim);
  const up = d ? linkPhaseLoad(d, 'scale-up') : zeroLoad();
  const out = d ? linkPhaseLoad(d, 'scale-out') : zeroLoad();
  return [
    q(fin(sim.memory.utilization) / 1.5),
    sim.memory.oom ? 1 : 0,
    q(fin(sim.throughput?.hfu)),
    Math.round(fin(sim.run?.powerMW) * 10),
    q(up.forward), q(up.backward), q(up.sync),
    q(out.forward), q(out.backward), q(out.sync),
  ].join('.');
}

/* ───────────────────────── Cluster traffic (scene/ClusterTraffic) ───────────────────────── */

export interface TrafficRates {
  /** Share of each phase a collective is on the wire (ball count per lane, and when DP runs). */
  busy: Record<CommKind, PhaseLoad>;
  /** Ball speed multiplier ∝ achieved GB/s^0.4: NVLink lanes run fast, IB / RoCE slower, DCN slowest. */
  speed: Record<CommKind, number>;
}

/** Per-kind traffic rates from sim.comm (null without a full sim: ClusterTraffic keeps its fixed rates). */
export function trafficRates(sim: SimulationResult | null | undefined): TrafficRates | null {
  const d = commDrive(sim);
  if (!d) return null;
  const speed = {} as Record<CommKind, number>;
  for (const k of COMM_KINDS) speed[k] = d.gbs[k] > 0 ? Math.min(2.5, Math.max(0.35, Math.pow(d.gbs[k] / 100, 0.4))) : 1;
  return { busy: d.busy, speed };
}

/** Balls shown on one lane for a busy share: at least one while the collective runs, all `perLane` when saturated. */
export function laneBalls(busy: number, perLane: number): number {
  return busy > 0 ? Math.min(perLane, Math.max(1, Math.ceil(perLane * Math.sqrt(Math.min(1, busy))))) : 0;
}

/**
 * Direction / on-off of a DP lane per phase (overrides trafficLanes' ZeRO-only rule): DDP buckets
 * and ZeRO-1/2 gradient reduce-scatters overlap the backward pass, ZeRO-3 weight all-gathers also run
 * in forward, and whatever is left exposed runs in sync. With a sim, a phase is active only if
 * sim.comm.dp puts wire time in it.
 */
export function dpLaneActivity(phase: TrainingPhase, zeroStage: number, rates: TrafficRates | null): number {
  if (rates) return rates.busy.dp[phase] > 0 ? 1 : 0;
  if (phase === 'sync' || phase === 'backward') return 1;
  return phase === 'forward' && zeroStage >= 3 ? 1 : 0;
}
