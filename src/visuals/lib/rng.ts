/** Deterministic pseudo-random helpers (stable A/B comparisons). */

/** Mulberry32 PRNG → () => [0,1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a 32-bit hash of a string. */
export function hashString(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Seeded RNG from a string or number. */
export function seeded(seed: string | number): () => number {
  return mulberry32(typeof seed === 'string' ? hashString(seed) : seed);
}

/** Integer hash of (a, b) → [0,1) without allocation (for per-step re-picks). */
export function hash01(a: number, b: number): number {
  let h = Math.imul((a | 0) ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul((b | 0) + 0x632be5ab, 0xc2b2ae35);
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

/**
 * Pick `k` distinct indices out of `n` into `out` (first k entries), deterministic in `seed`.
 * `scratch` must have length ≥ n. No allocation.
 */
export function pickK(n: number, k: number, seed: number, scratch: Int32Array, out: Int32Array): number {
  const kk = Math.max(0, Math.min(k, n, out.length));
  for (let i = 0; i < n; i++) scratch[i] = i;
  for (let i = 0; i < kk; i++) {
    const j = i + Math.floor(hash01(seed, i) * (n - i));
    const t = scratch[i];
    scratch[i] = scratch[j];
    scratch[j] = t;
    out[i] = scratch[i];
  }
  return kk;
}
