import type { ArchConfig, SimulationResult, SlotId, Vec3, ZoomLevel } from '@/core/types';
import { LAYER_ANCHORS } from '@/core/slots';
import { clusterLayout } from '@/core/layout';

/** World-space origin of each zoom level's content (floor is y = 0). */
export const VIEW_ORIGIN: Record<ZoomLevel, Vec3> = {
  cluster: [0, 1.2, 0],
  stack: [0, 0.4, 0],
  layer: [0, -LAYER_ANCHORS.layerBottomY + 1, 0],
  micro: [0, 5, 0],
};

/** Ghost (config B in 'ghost' mode) offset so the overlay reads as "behind". */
export const GHOST_OFFSET: Vec3 = [0, 0, -1.5];

/** Residual-stream spine x position in the layer view. */
export const SPINE_X = -5.5;

/** Layer view: orbit target (layer-local) and camera offset from it. */
export const LAYER_VIEW_TARGET: Vec3 = [0.5, 1.7, 1.5];
export const LAYER_VIEW_OFFSET: Vec3 = [11, 13, 46];
/**
 * Layer-view distance multiplier per A/B mode: split canvases are half-width (portrait-ish), so pull
 * back until the bench and its outer callouts still fit; ghost frames A and its offset ghost (B sits
 * at GHOST_OFFSET z) together.
 */
export const LAYER_VIEW_DISTANCE = { off: 1, split: 1.32, ghost: 1.04 } as const;
export type LayerViewMode = keyof typeof LAYER_VIEW_DISTANCE;

export const MAX_VISIBLE_SLABS = 128;

export interface TowerMetrics {
  slabs: number;
  layersPerSlab: number;
  spacing: number;
  thickness: number;
  stageGap: number;
  height: number;
  width: number;
  depth: number;
}

export function towerMetrics(nLayers: number, pp: number): TowerMetrics {
  const layersPerSlab = Math.max(1, Math.ceil(nLayers / MAX_VISIBLE_SLABS));
  const slabs = Math.max(1, Math.ceil(nLayers / layersPerSlab));
  const spacing = slabs > 96 ? 0.26 : slabs > 48 ? 0.34 : 0.5;
  const stageGap = pp > 1 ? Math.min(0.9, 6 / pp) : 0;
  const thickness = spacing * 0.62;
  const height = slabs * spacing + Math.max(0, Math.min(pp, slabs) - 1) * stageGap;
  return { slabs, layersPerSlab, spacing, thickness, stageGap, height, width: 9, depth: 6 };
}

export function ppOf(config: ArchConfig, sim: SimulationResult | null): number {
  const p = sim?.context.parallel.pp ?? config.slots.parallelism?.params.pp;
  return typeof p === 'number' && p >= 1 ? Math.round(p) : 1;
}

export function clusterInfo(config: ArchConfig, sim: SimulationResult | null) {
  const hw = config.slots.hardware?.params ?? {};
  const gpuCount = sim?.context.cluster.gpuCount ?? (typeof hw.gpuCount === 'number' ? hw.gpuCount : 8);
  const dpn = sim?.context.cluster.accelerator.devicesPerNode ?? 8;
  return { gpuCount, devicesPerNode: dpn, layout: clusterLayout(gpuCount, dpn) };
}

export interface CameraPose {
  pos: Vec3;
  target: Vec3;
}

/** Default camera pose for a zoom level (world space). */
export function viewPose(zoom: ZoomLevel, config: ArchConfig, sim: SimulationResult | null, abMode: LayerViewMode = 'off'): CameraPose {
  const o = VIEW_ORIGIN[zoom];
  switch (zoom) {
    case 'layer': {
      // Frame the whole column (runtime bench at the stage floor → LM head) from a front-right 3/4
      // view, high enough that the low bench instruments sit under the embedding, never across it.
      const t = LAYER_VIEW_TARGET;
      const k = LAYER_VIEW_DISTANCE[abMode] ?? 1;
      const dz = abMode === 'ghost' ? GHOST_OFFSET[2] / 2 : 0;
      const target: Vec3 = [o[0] + t[0], o[1] + t[1], o[2] + t[2] + dz];
      const v = LAYER_VIEW_OFFSET;
      return { pos: [target[0] + v[0] * k, target[1] + v[1] * k, target[2] + v[2] * k], target };
    }
    case 'stack': {
      const t = towerMetrics(config.model.nLayers, ppOf(config, sim));
      const h = t.height;
      const cy = o[1] + h / 2;
      const d = Math.max(22, h * 1.45 + 10);
      return { pos: [d * 0.55, cy + d * 0.22, d * 0.85], target: [0, cy, 0] };
    }
    case 'cluster': {
      const { layout } = clusterInfo(config, sim);
      const span = Math.max(layout.cols, layout.rows) * layout.spacing;
      const d = span * 1.15 + 16;
      return { pos: [d * 0.25, d * 0.62, d * 0.9], target: [0, o[1] + 1, 0] };
    }
    case 'micro':
      return { pos: [2, o[1] + 2.5, 13], target: [0, o[1], 0] };
  }
}

/**
 * Structural rebuild key per slot: only the parts of the config a slot's visual actually reads,
 * so e.g. a model-size change doesn't rebuild the optimizer glyph, and a seqLen or GPU-count change
 * does rebuild the visuals that depend on it.
 */
export function slotDepsKey(slot: SlotId, config: ArchConfig): string {
  const { model, training, slots } = config;
  switch (slot) {
    case 'embedding':
    case 'norm':
      return JSON.stringify(model);
    case 'posenc':
    case 'attention':
      return JSON.stringify([model, training.seqLen]);
    case 'ffn':
      return JSON.stringify([model, slots.parallelism]);
    case 'kernel':
      return JSON.stringify([model, training.seqLen, slots.hardware, slots.precision]);
    case 'precision':
      return JSON.stringify([slots.hardware]);
    case 'optimizer':
      // Master-weight ring (FP32 vs mixed precision), d_model and the ZeRO stage.
      return JSON.stringify([model, slots.precision, slots.parallelism]);
    case 'recompute':
      return JSON.stringify([slots.kernel]);
    case 'parallelism':
      // GPU count sets the DP depth; SwiGLU ↔ MoE toggles the EP all-to-all rods.
      return JSON.stringify([slots.hardware, slots.ffn?.moduleId]);
    default:
      return JSON.stringify(model);
  }
}
