import { useMemo, useSyncExternalStore, type ReactNode } from 'react';
import { SceneHtml } from './SceneHtml';
import { Box3, Vector3 } from 'three';
import type { SlotId, Vec3 } from '@/core/types';
import { registry } from '@/core/registry';
import { SLOTS } from '@/core/slots';
import { useStore, type Side } from '@/state/store';
import { getMounted, mountedVersion, subscribeMounted } from './mounted';
import { useScene } from './sceneContext';

const box = new Box3();

/** World-space anchor (bbox centre / top / radius) of a mounted slot visual, recomputed on rebuild. */
export function useSlotAnchor(side: Side, slot: SlotId | null): { center: Vector3; top: Vector3; radius: number } | null {
  const version = useSyncExternalStore(subscribeMounted, mountedVersion);
  return useMemo(() => {
    if (!slot) return null;
    const e = getMounted(side, slot);
    if (!e) return null;
    const o = e.handle.object;
    o.updateWorldMatrix(true, true);
    box.setFromObject(o);
    if (box.isEmpty()) return null;
    const center = box.getCenter(new Vector3());
    const size = box.getSize(new Vector3());
    const radius = e.handle.radius ?? size.length() / 2;
    return { center, top: new Vector3(center.x, box.max.y, center.z), radius };
    // version: recompute whenever visuals are (re)mounted
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [side, slot, version]);
}

/** Small name tooltip above the hovered slot (only in the scene that owns the hover). */
export function HoverTooltip() {
  const scene = useScene();
  const hovered = useStore((s) => (s.hoveredSide === scene.side ? s.hoveredSlot : null));
  const selected = useStore((s) => (s.activeSide === scene.side ? s.selectedSlot : null));
  const config = useStore((s) => s.configs[scene.side]);
  const slot = hovered && hovered !== selected ? hovered : null;
  const anchor = useSlotAnchor(scene.side, slot);
  if (!slot || !anchor) return null;
  const mod = registry.get(config.slots[slot].moduleId);
  const def = SLOTS.find((s) => s.id === slot)!;
  return (
    <SceneHtml position={anchor.top} pointerEvents="none" center>
      <div className="lb-tooltip" style={{ transform: 'translateY(-28px)' }}>
        <span className="lb-tooltip-dot" style={{ background: mod?.meta.color ?? '#fff' }} />
        <span className="lb-muted">{def.label}</span>
        <b>{mod?.meta.name ?? config.slots[slot].moduleId}</b>
      </div>
    </SceneHtml>
  );
}

/** Floating label anchored in 3D; clicking selects the slot. */
export function SlotLabel({ slot, position, align = 'left', children }: { slot: SlotId; position: Vec3; align?: 'left' | 'right'; children?: ReactNode }) {
  const scene = useScene();
  const sel = useStore((s) => s.configs[scene.side].slots[slot]);
  const isSelected = useStore((s) => s.selectedSlot === slot && s.activeSide === scene.side);
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === slot)!;
  const color = mod?.meta.color ?? '#9aa0ff';
  return (
    <SceneHtml position={position as unknown as [number, number, number]}>
      <button
        type="button"
        className={`lb-scene-label ${align === 'right' ? 'lb-scene-label--right' : ''} ${isSelected ? 'is-selected' : ''}`}
        style={{ ['--c' as string]: color }}
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => {
          e.stopPropagation();
          const st = useStore.getState();
          st.setActiveSide(scene.side);
          st.select(slot);
        }}
      >
        <span className="lb-scene-label-k">{def.label}</span>
        <span className="lb-scene-label-v">{mod?.meta.shortName ?? sel.moduleId}</span>
        {children}
      </button>
    </SceneHtml>
  );
}

/** Caption under the micro-kernel close-up. */
export function MicroCaption() {
  const scene = useScene();
  const microSlot = useStore((s) => s.microSlot);
  const sel = useStore((s) => s.configs[scene.side].slots[microSlot]);
  const mod = registry.get(sel.moduleId);
  const def = SLOTS.find((s) => s.id === microSlot)!;
  const hasMicro = !!mod?.createMicroGeometry;
  return (
    <SceneHtml position={[0, -4.2, 0]} center pointerEvents="none">
      <div className="lb-caption">
        <div className="lb-muted">{def.label} · micro-kernel</div>
        <div style={{ color: mod?.meta.color }}>{mod?.meta.name ?? sel.moduleId}</div>
        {!hasMicro && <div className="lb-muted">No close-up available for this module</div>}
      </div>
    </SceneHtml>
  );
}
