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
  /**
   * Visible node indices grouped into scale-up domains (an HGX tray or NVL72 rack is one node per
   * group; a TPU pod slice spans many trays). One group per node when no domain is given.
   */
  scaleUpGroups: number[][];
}

/**
 * Deterministic cluster layout shared by accelerator & fabric visuals so that
 * fibers connect exactly to node positions. Grid on the XZ plane, centred at origin.
 * `scaleUpDomain` (devices per scale-up domain) only changes `scaleUpGroups`, never the positions.
 */
export function clusterLayout(gpuCount: number, devicesPerNode: number, maxVisibleNodes = 32, spacing = 7, scaleUpDomain?: number): ClusterLayout {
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
  const scaleUpGroups = scaleUpGroupsFor(gpuCount, dpn, nodeCount, visibleNodes, scaleUpDomain);
  return { nodeCount, visibleNodes, devicesPerNode: dpn, nodePositions, rows, cols, spacing, scaleUpGroups };
}

/** Consecutive runs of `[0, n)` of `size` indices each (the last may be shorter). */
function chunk(n: number, size: number): number[][] {
  const out: number[][] = [];
  for (let i = 0; i < n; i += size) out.push(Array.from({ length: Math.min(size, n - i) }, (_, k) => i + k));
  return out;
}

function scaleUpGroupsFor(gpuCount: number, dpn: number, nodeCount: number, visibleNodes: number, domain: number | undefined): number[][] {
  if (domain === undefined || !Number.isFinite(domain) || domain <= 0) return chunk(visibleNodes, 1);
  const nodesPerDomain = Math.max(1, Math.ceil(domain / dpn));
  // Every node is drawn: domains are consecutive runs of nodesPerDomain nodes.
  if (nodeCount <= visibleNodes) return chunk(visibleNodes, nodesPerDomain);
  // Capped grid (e.g. a multi-pod TPU cluster): split the visible nodes evenly between a few
  // stand-in pods so the pod boundaries still show.
  const podCount = Math.max(1, Math.ceil(gpuCount / Math.max(dpn, domain)));
  if (podCount <= 1) return chunk(visibleNodes, visibleNodes);
  const groups = Math.min(podCount, Math.max(2, Math.min(4, visibleNodes)));
  const out: number[][] = [];
  for (let g = 0; g < groups; g++) {
    const a = Math.round((g * visibleNodes) / groups);
    const b = Math.round(((g + 1) * visibleNodes) / groups);
    if (b > a) out.push(Array.from({ length: b - a }, (_, k) => a + k));
  }
  return out;
}
