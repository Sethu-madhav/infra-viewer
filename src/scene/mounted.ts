import type { SlotId, VisualHandle } from '@/core/types';
import type { Side } from '@/state/store';

/**
 * Global registry of currently mounted slot visuals per side — used by camera focus,
 * the inspect popover and fit-to-view. Not React state; subscribers are notified on change.
 */
export interface MountedEntry {
  side: Side;
  slot: SlotId;
  handle: VisualHandle;
  ghost: boolean;
}

const maps: Record<Side, Map<SlotId, MountedEntry>> = { a: new Map(), b: new Map() };
const listeners = new Set<() => void>();
let version = 0;

function emit() {
  version++;
  listeners.forEach((l) => l());
}

export function registerMounted(e: MountedEntry): void {
  maps[e.side].set(e.slot, e);
  emit();
}

export function unregisterMounted(e: MountedEntry): void {
  if (maps[e.side].get(e.slot) === e) {
    maps[e.side].delete(e.slot);
    emit();
  }
}

export function getMounted(side: Side, slot: SlotId): MountedEntry | undefined {
  return maps[side].get(slot);
}

export function allMounted(side: Side): MountedEntry[] {
  return [...maps[side].values()];
}

export function subscribeMounted(cb: () => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function mountedVersion(): number {
  return version;
}
