/**
 * Collective cost models (bandwidth-optimal ring algorithms), per the scaling-book
 * "How to Scale Your Model" §Collectives and the Ultra-Scale Playbook:
 *   all-reduce      T = 2(n−1)/n · B / bw + 2(n−1)·α
 *   all-gather      T =  (n−1)/n · B / bw +  (n−1)·α     (B = full gathered size)
 *   reduce-scatter  T =  (n−1)/n · B / bw +  (n−1)·α     (B = full input size)
 *   all-to-all      T =  (n−1)/n · B / bw +  (n−1)·α     (B = bytes a rank holds before exchange)
 *   p2p send        T =  B / bw + α
 * `bw` is the achieved unidirectional per-device bandwidth in bytes/s, α the per-hop latency.
 * Latency steps are capped at 2·log2(n)+8 to mimic NCCL's switch to tree / hierarchical algorithms.
 */
export interface Link {
  kind: 'scale-up' | 'scale-out';
  /** Achieved bytes/s, one direction, per device. */
  bw: number;
  /** Seconds per hop. */
  latency: number;
}

function hops(n: number): number {
  return Math.min(n - 1, 2 * Math.log2(n) + 8);
}

/** Bytes each rank sends for an all-reduce of `bytes`. */
export function allReduceBytes(n: number, bytes: number): number {
  return n <= 1 ? 0 : (2 * (n - 1) * bytes) / n;
}
export function allReduceTime(n: number, bytes: number, link: Link): number {
  return n <= 1 ? 0 : allReduceBytes(n, bytes) / link.bw + 2 * hops(n) * link.latency;
}

/** Bytes each rank sends for an all-gather / reduce-scatter / all-to-all over `bytes`. */
export function shardedCollectiveBytes(n: number, bytes: number): number {
  return n <= 1 ? 0 : ((n - 1) * bytes) / n;
}
export function shardedCollectiveTime(n: number, bytes: number, link: Link): number {
  return n <= 1 ? 0 : shardedCollectiveBytes(n, bytes) / link.bw + hops(n) * link.latency;
}

export function p2pTime(bytes: number, link: Link): number {
  return bytes <= 0 ? 0 : bytes / link.bw + link.latency;
}
