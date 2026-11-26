import { createContext, useContext, useEffect, useRef } from 'react';
import type { ArchConfig, FrameState, SimulationResult } from '@/core/types';
import type { Side } from '@/state/store';
import type { MountedEntry } from './mounted';

export interface RuntimeEntry extends MountedEntry {
  broken?: boolean;
}

/** Per-scene (per side) runtime shared by the slot visuals and scene-built extras. */
export interface SceneRuntime {
  side: Side;
  ghost: boolean;
  quality: 'high' | 'low';
  /** Slot visuals currently mounted in this scene (updated in the scene's single useFrame). */
  entries: Set<RuntimeEntry>;
  /** Scene-built extras' per-frame callbacks (called after the slot visuals). */
  updaters: Set<(frame: FrameState) => void>;
  sim: { current: SimulationResult | null };
  config: { current: ArchConfig };
}

export const SceneContext = createContext<SceneRuntime | null>(null);

export function useScene(): SceneRuntime {
  const s = useContext(SceneContext);
  if (!s) throw new Error('useScene() outside <ArchScene>');
  return s;
}

/**
 * Register a per-frame callback with the owning scene's single useFrame. The latest `fn`
 * is always called (stored in a ref), so closures may capture fresh props.
 */
export function useSceneUpdater(fn: (frame: FrameState) => void): void {
  const scene = useScene();
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    const cb = (f: FrameState) => ref.current(f);
    scene.updaters.add(cb);
    return () => {
      scene.updaters.delete(cb);
    };
  }, [scene]);
}
