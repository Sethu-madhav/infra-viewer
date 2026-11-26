import type { ArchConfig, SimulationResult } from '@/core/types';
import { simulate } from './simulate';

const MAX_ENTRIES = 64;
const cache = new Map<string, SimulationResult>();

/**
 * Memoised `simulate()` for the default registry, keyed by the config's JSON (LRU, 64 entries).
 * Cheap enough to call on every slider tick; repeated configs (A/B toggles, undo) hit the cache.
 */
export function simulateCached(config: ArchConfig): SimulationResult {
  const key = JSON.stringify(config);
  const hit = cache.get(key);
  if (hit) {
    cache.delete(key);
    cache.set(key, hit);
    return hit;
  }
  const result = simulate(config);
  cache.set(key, result);
  if (cache.size > MAX_ENTRIES) cache.delete(cache.keys().next().value as string);
  return result;
}

export function clearSimulationCache(): void {
  cache.clear();
}
