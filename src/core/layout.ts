import type { Vec3 } from './types';

export interface ClusterLayout {
  /** Real node count. */
  nodeCount: number;
  /** Nodes actually drawn (capped for performance; the rest is implied by a count label). */
  visibleNodes: number;
  /** Devices drawn per visible node. */
  devicesPerNode: number;
  /** Centre position of each visible node. */
  nodePositions: Vec3[];
  /** Rows / columns of the node grid. */
  rows: number;
  cols: number;
  /** Spacing between node centres. */
  spacing: number;
  /** Nodes grouped into scale-up domains (e.g. NVL72 rack = 1 node of 72). */
  scaleUpGroups: number[][];
}

/**
 * Deterministic cluster layout shared by accelerator & fabric visuals so that
 * fibers connect exactly to node positions. Grid on the XZ plane, centred at origin.
 */
export function clusterLayout(gpuCount: number, devicesPerNode: number, maxVisibleNodes = 32, spacing = 7): ClusterLayout {
  const dpn = Math.max(1, Math.min(devicesPerNode, gpuCount));
  const nodeCount = Math.max(1, Math.ceil(gpuCount / dpn));
  const visibleNodes = Math.min(nodeCount, maxVisibleNodes);
  const cols = Math.ceil(Math.sqrt(visibleNodes));
  const rows = Math.ceil(visibleNodes / cols);
  const nodePositions: Vec3[] = [];
  for (let i = 0; i < visibleNodes; i++) {
    const r = Math.floor(i / cols);
    const c = i % cols;
    nodePositions.push([(c - (cols - 1) / 2) * spacing, 0, (r - (rows - 1) / 2) * spacing]);
  }
  const scaleUpGroups = nodePositions.map((_, i) => [i]);
  return { nodeCount, visibleNodes, devicesPerNode: dpn, nodePositions, rows, cols, spacing, scaleUpGroups };
}
