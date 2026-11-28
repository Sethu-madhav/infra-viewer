import type { AcceleratorFamily, AcceleratorSpec, Theme, VisualBuildContext } from '@/core/types';
import type { ClusterLayout } from '@/core/layout';
import { CLAY } from '../theme';

export type NodeForm = 'hgx' | 'rack' | 'oam' | 'tpu';

export interface FamilyStyle {
  form: NodeForm;
  /** Tray / rack-frame clay the GPUs sit in (dark, so the candy dies read against the bone stage). */
  chassis: string;
  /** Scale-up accent: NVSwitch chips, rack switch trays, Infinity Fabric rails, ICI bridges and torus. */
  trim: string;
  /** GPU die colour: the family's identity colour. */
  blade: string;
  /** Secondary accent: cooling loops, OAM chiplets. */
  glow: string;
  cooling: boolean;
}

/** HBM stacks are unpainted grey clay on every family (as on the H100 package mock). */
export const HBM_CLAY = '#c9cdd6';

const NVIDIA_TRAY = CLAY.navy;
const NVIDIA_TRAY_DEEP = '#232a52';
const AMD_TRAY = '#4a2c2a';
const TPU_TRAY = '#1d4a3c';

/**
 * Clay identity per accelerator family. The node form (HGX tray, NVL72 rack, OAM tray, TPU tray)
 * separates vendors and scale-up domains; the die colour separates generations within a form:
 * Hopper emerald on navy, Blackwell cobalt, Blackwell Ultra periwinkle + cooling loops, Rubin gold
 * rack, CDNA 3 coral / CDNA 4 amber modules on a warm tray, TPU v5p teal / v6e cyan / v7 blue cubes
 * on a sage tray. Liquid-cooled families carry clay cooling pipes.
 */
export function familyStyle(spec: Pick<AcceleratorSpec, 'family' | 'devicesPerNode'>, theme: Theme): FamilyStyle {
  const fam: AcceleratorFamily = spec.family;
  const rack = spec.devicesPerNode >= 36;
  const a = theme.accent;
  switch (fam) {
    case 'hopper':
      return { form: 'hgx', chassis: NVIDIA_TRAY, trim: a.gold, blade: a.emerald, glow: a.ice, cooling: false };
    case 'blackwell':
      return { form: rack ? 'rack' : 'hgx', chassis: NVIDIA_TRAY, trim: a.ice, blade: a.cobalt, glow: a.ice, cooling: rack };
    case 'blackwell-ultra':
      return { form: rack ? 'rack' : 'hgx', chassis: NVIDIA_TRAY_DEEP, trim: a.cyan, blade: a.violet, glow: a.cyan, cooling: true };
    case 'rubin':
      return { form: 'rack', chassis: NVIDIA_TRAY_DEEP, trim: a.amber, blade: a.gold, glow: a.cyan, cooling: true };
    case 'cdna3':
      return { form: 'oam', chassis: AMD_TRAY, trim: a.rose, blade: a.coral, glow: CLAY.cream, cooling: false };
    case 'cdna4':
      return { form: 'oam', chassis: AMD_TRAY, trim: a.gold, blade: a.amber, glow: CLAY.cream, cooling: true };
    case 'tpu-v5':
      return { form: 'tpu', chassis: TPU_TRAY, trim: a.ice, blade: a.teal, glow: a.ice, cooling: true };
    case 'tpu-v6':
      return { form: 'tpu', chassis: TPU_TRAY, trim: a.ice, blade: a.cyan, glow: a.ice, cooling: false };
    case 'tpu-v7':
      return { form: 'tpu', chassis: TPU_TRAY, trim: a.ice, blade: a.ultraviolet, glow: a.cyan, cooling: true };
    default:
      return { form: 'hgx', chassis: NVIDIA_TRAY, trim: a.ice, blade: a.cyan, glow: a.ice, cooling: false };
  }
}

/**
 * Height of the top of a node above its base in the cluster view (fabric leaf ports and traffic
 * pipes attach here). Add `clusterStages().nodeLift` for the node's pipeline-stage platform.
 */
export function nodeTopFor(spec: Pick<AcceleratorSpec, 'family' | 'devicesPerNode' | 'hbmGB'> | null | undefined): number {
  if (!spec) return 1.6;
  const form = familyStyle(spec, FALLBACK_THEME).form;
  if (form === 'rack') return 7.0;
  if (form === 'tpu') return 2.0;
  if (form === 'oam') return 1.3;
  return 1.6;
}

const FALLBACK_THEME = { accent: { gold: '', ice: '', coral: '', teal: '', emerald: '', cobalt: '', cyan: '', amber: '', ultraviolet: '', violet: '', rose: '' } } as unknown as Theme;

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
