import type { SlotId, VisualHandle } from '@/core/types';

/**
 * Global registry of currently mounted slot visuals — used by camera focus,
 * the inspect popover and fit-to-view. Not React state; subscribers are notified on change.
 */
export interface MountedEntry {
  slot: SlotId;
  handle: VisualHandle;
}

const map = new Map<SlotId, MountedEntry>();
const listeners = new Set<() => void>();
let version = 0;

function emit() {
  version++;
  listeners.forEach((l) => l());
}

export function registerMounted(e: MountedEntry): void {
  map.set(e.slot, e);
  emit();
}

export function unregisterMounted(e: MountedEntry): void {
  if (map.get(e.slot) === e) {
    map.delete(e.slot);
    emit();
  }
}

export function getMounted(slot: SlotId): MountedEntry | undefined {
  return map.get(slot);
}

export function allMounted(): MountedEntry[] {
  return [...map.values()];
}

export function subscribeMounted(cb: () => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function mountedVersion(): number {
  return version;
}
