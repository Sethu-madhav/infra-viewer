import type { Theme, VisualBuildContext } from '@/core/types';
import type { ClusterLayout } from '@/core/layout';
import { CLAY } from '../theme';
import { formOf, hwVariant, nodeRecipe, type HwVariant, type NodeForm, type RecipeSpec } from './nodeRecipes';

export type { HwVariant, NodeForm } from './nodeRecipes';

export interface FamilyStyle {
  variant: HwVariant;
  form: NodeForm;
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
  cooling: boolean;
}

/** HBM stacks are unpainted grey clay on every family (as on the H100 package mock). */
export const HBM_CLAY = '#c9cdd6';
/** Dark recessed pad left where a device slot is unpopulated. */
export const EMPTY_SOCKET = '#151a33';
/** NVLink copper cable cartridges (GB300 rack spine) and the Rubin midplane PCB. */
export const COPPER = '#c98a5a';
export const MIDPLANE = '#2f4d48';

const NVIDIA_TRAY = CLAY.navy;
const NVIDIA_TRAY_DEEP = '#232a52';
const AMD_TRAY = '#4a2c2a';
const TPU_TRAY = '#1d4a3c';

/**
 * Clay identity per accelerator. The node form (HGX tray, NVL72 rack, OAM tray, TPU tray) separates
 * vendors and scale-up domains; the die colour and the node recipe (see nodeRecipes) separate every
 * part: H100 emerald, H800 sage-lime with a throttled NVLink spine, H200 deep emerald with ice-capped
 * HBM3e, B200 cobalt twin reticles, B300 periwinkle twin reticles on liquid, GB300 / Rubin racks,
 * MI300X coral / MI325X crimson / MI355X amber chiplets, TPU v5p teal / v6e cyan / v7 ultraviolet.
 */
export function familyStyle(
  spec: Pick<RecipeSpec, 'family' | 'devicesPerNode'> & Partial<RecipeSpec>,
  theme: Theme,
): FamilyStyle {
  const variant = hwVariant(spec);
  const a = theme.accent;
  const base = { variant, form: formOf(variant), chassis: NVIDIA_TRAY, trim: a.gold, blade: a.emerald, glow: a.ice, seam: a.ice, cap: a.ice, cpu: CLAY.cream, cooling: false };
  const blackwellRack = spec.family === 'blackwell';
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
