import type { ArchConfig, SimulationResult } from '@/core/types';
import { simulate } from '@/engine/simulate';
import { useStore, type Side } from './store';

/**
 * Memoised, exception-safe simulate(). Keyed by object identity first (configs are immutable in
 * the store) and by JSON as a fallback so equal configs (e.g. after swap / URL reload) share results.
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

/** Simulation for one side; recomputed only when that side's config object changes. */
export function useSim(side: Side): SimulationResult | null {
  const config = useStore((s) => s.configs[side]);
  return simulateSafe(config);
}

/** The sim of the side currently being edited. */
export function useActiveSim(): SimulationResult | null {
  const config = useStore((s) => s.configs[s.activeSide]);
  return simulateSafe(config);
}
