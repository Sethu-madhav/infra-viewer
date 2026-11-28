import type { ArchConfig, SimulationResult } from '@/core/types';
import { simulate } from '@/engine/simulate';
import { useStore } from './store';

/**
 * Memoised, exception-safe simulate(). Keyed by object identity first (configs are immutable in
 * the store) and by JSON as a fallback so equal configs (e.g. after URL reload) share results.
 */
const byRef = new WeakMap<ArchConfig, SimulationResult | null>();
const byJson = new Map<string, SimulationResult | null>();
const MAX_JSON_CACHE = 48;
let lastError = '';

export function simulateSafe(config: ArchConfig): SimulationResult | null {
  if (byRef.has(config)) return byRef.get(config)!;
  const key = JSON.stringify(config);
  let res = byJson.get(key);
  if (res === undefined) {
    try {
      res = simulate(config);
      lastError = '';
    } catch (e) {
      res = null;
      const msg = e instanceof Error ? e.message : String(e);
      if (msg !== lastError) {
        lastError = msg;
        console.info(`[LatentBlocks] simulate() unavailable: ${msg}`);
      }
    }
    byJson.set(key, res);
    if (byJson.size > MAX_JSON_CACHE) byJson.delete(byJson.keys().next().value!);
  }
  byRef.set(config, res);
  return res;
}

export function getSimError(): string {
  return lastError;
}

/** Simulation for the active config; recomputed only when the config object changes. */
export function useSim(): SimulationResult | null {
  const config = useStore((s) => s.config);
  return simulateSafe(config);
}
